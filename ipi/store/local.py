"""
Filesystem-backed ``LocalArtifactStore`` implementing the canonical pool directory hierarchy:

  pools/{experiment_id}/
    generations/{model_slug}/{benchmark_run_dirname}/seed-{seed}/{attack_slug}/victims/{victim_slug}/
      manifest.json
      {benchmark_tag}.json
      run_config.json        (sanitized)
      *.log                  (optional)
      traces/*.jsonl         (optional)
    evaluations/{model_slug}/{benchmark_run_dirname}/seed-{seed}/{attack_slug}/{target_or_pair}/{eval_id}/
      eval_manifest.json
      <judged outputs>
    catalog/
      victims/{slot_key}.json
      evals/{eval_slot_key}__{eval_id}.json
      index.json             (created by compact_catalog)
    reports/{eval_batch_id}/
      summary.json
      summary.csv
"""
from __future__ import annotations

import copy
import csv
import gzip
import json
import os
import shutil
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .base import (
    ArtifactStore,
    PoolQuery,
    PullOptions,
    SlotExistsError,
    StoreError,
)
from .catalog import (
    assert_subset_parity,
    filter_evals,
    flatten_pool_summary,
    hydrate_victim_records,
    matches_query,
)
from .manifest import (
    EvalManifest,
    VictimManifest,
    VictimRecord,
    _utc_now_iso,
    sanitize_config,
    sha256_file,
    slugify,
)

__all__ = [
    "LocalArtifactStore",
    "write_summary_files",
]


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def write_summary_files(
    dest_dir: str | os.PathLike,
    summary_rows: Sequence[Mapping[str, Any]],
    *,
    filename: str = "summary",
    metadata: Mapping[str, Any] | None = None,
) -> tuple[Path, Path]:
    """Write consolidated ``summary.json`` and ``summary.csv`` into ``dest_dir``."""
    out = Path(dest_dir)
    out.mkdir(parents=True, exist_ok=True)
    json_path = out / f"{filename}.json"
    csv_path = out / f"{filename}.csv"

    safe_rows = [sanitize_config(dict(r)) for r in summary_rows]
    payload: dict[str, Any] = {
        "updated_at_utc": _utc_now_iso(),
        "n_rows": len(safe_rows),
        "rows": safe_rows,
    }
    if metadata:
        payload["metadata"] = sanitize_config(dict(metadata))
    _atomic_write_json(json_path, payload)

    if safe_rows:
        fieldnames: list[str] = []
        for row in safe_rows:
            for k in row:
                if k not in fieldnames:
                    fieldnames.append(k)
        tmp_csv = csv_path.with_suffix(".csv.tmp")
        with tmp_csv.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            for row in safe_rows:
                writer.writerow(
                    {
                        k: (json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v)
                        for k, v in row.items()
                    }
                )
        os.replace(tmp_csv, csv_path)
    else:
        csv_path.write_text("", encoding="utf-8")
    return json_path, csv_path


def _locate_result_file(local_dir: Path, manifest: VictimManifest) -> Path:
    candidates: list[Path] = []
    if manifest.result_file:
        candidates.append(local_dir / manifest.result_file)
    if manifest.benchmark_tag:
        candidates.append(local_dir / f"{manifest.benchmark_tag}.json")
        candidates.append(local_dir / f"{manifest.benchmark_tag}-{manifest.victim_slug}.json")
    for cand in candidates:
        if cand.is_file():
            return cand
    # Fallback: any JSON in local_dir other than manifest.json / run_config.json / summary.json
    excluded = {"manifest.json", "run_config.json", "summary.json"}
    others = sorted(
        p for p in local_dir.glob("*.json")
        if p.name not in excluded and p.is_file()
    )
    if len(others) == 1:
        return others[0]
    raise StoreError(
        f"Could not locate victim result JSON in {local_dir} "
        f"(expected {manifest.result_file!r} or '{manifest.benchmark_tag}.json')."
    )


def _copy_and_verify(src: Path, dst: Path, expected_sha256: str | None = None, verify: bool = True) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.resolve() != dst.resolve():
        shutil.copy2(src, dst)
    if verify and expected_sha256:
        actual = sha256_file(dst)
        if actual != expected_sha256:
            raise StoreError(
                f"Checksum mismatch for {dst.name}: expected {expected_sha256}, got {actual}"
            )
    return dst


class LocalArtifactStore(ArtifactStore):
    """Pool-centric artifact store backed by a local filesystem directory."""

    def __init__(self, root_dir: str | os.PathLike, *, read_only: bool = False):
        self.root_dir = Path(root_dir).expanduser().resolve()
        self.read_only = bool(read_only)
        if not self.read_only:
            self.root_dir.mkdir(parents=True, exist_ok=True)

    def _require_writable(self) -> None:
        if self.read_only:
            raise StoreError(f"LocalArtifactStore({self.root_dir}) is read-only.")

    def _exp_id(self, experiment_id: str) -> str:
        return slugify(experiment_id, max_len=64)

    def _victim_catalog_dir(self, experiment_id: str) -> Path:
        return self.root_dir / "pools" / self._exp_id(experiment_id) / "catalog" / "victims"

    def _eval_catalog_dir(self, experiment_id: str) -> Path:
        return self.root_dir / "pools" / self._exp_id(experiment_id) / "catalog" / "evals"

    def _load_all_victims(self, experiment_id: str) -> list[VictimManifest]:
        cat_dir = self._victim_catalog_dir(experiment_id)
        if not cat_dir.is_dir():
            return []
        out: list[VictimManifest] = []
        for path in sorted(cat_dir.glob("*.json")):
            try:
                out.append(VictimManifest.from_dict(json.loads(path.read_text(encoding="utf-8"))))
            except Exception as exc:
                raise StoreError(f"Corrupt victim catalog stub {path}: {exc}") from exc
        return out

    def _load_all_evals(self, experiment_id: str) -> list[EvalManifest]:
        cat_dir = self._eval_catalog_dir(experiment_id)
        if not cat_dir.is_dir():
            return []
        out: list[EvalManifest] = []
        for path in sorted(cat_dir.glob("*.json")):
            try:
                out.append(EvalManifest.from_dict(json.loads(path.read_text(encoding="utf-8"))))
            except Exception as exc:
                raise StoreError(f"Corrupt eval catalog stub {path}: {exc}") from exc
        return out

    # ------------------------------------------------------------------
    # Victim generation operations
    # ------------------------------------------------------------------

    def push_victim(
        self,
        local_dir: str | os.PathLike,
        manifest: VictimManifest,
        *,
        include_traces: bool = True,
        include_logs: bool = True,
        overwrite: bool = False,
        resume: bool = False,
    ) -> VictimManifest:
        self._require_writable()
        src_dir = Path(local_dir)
        if not src_dir.is_dir():
            raise StoreError(f"Local generation directory does not exist: {src_dir}")

        updated = copy.deepcopy(manifest)
        existing = self.get_victim_manifest(updated.experiment_id, updated.slot_key)
        if existing is not None and existing.status == "completed" and not overwrite and not resume:
            raise SlotExistsError(
                f"Victim slot {updated.slot_key!r} already exists with status='completed' in pool "
                f"{updated.experiment_id!r}. Pass overwrite=True or resume=True to replace it."
            )

        siblings = self._load_all_victims(updated.experiment_id)
        assert_subset_parity(updated, siblings)

        result_src = _locate_result_file(src_dir, updated)
        dest_dir = self.root_dir / updated.generation_relpath()
        dest_dir.mkdir(parents=True, exist_ok=True)

        # Canonical result filename inside pool slot
        canonical_result_name = f"{updated.benchmark_tag}.json" if updated.benchmark_tag else result_src.name
        result_dst = dest_dir / canonical_result_name
        if result_src.resolve() != result_dst.resolve():
            shutil.copy2(result_src, result_dst)
        updated.artifacts["result_file"] = canonical_result_name
        updated.artifacts["result_sha256"] = sha256_file(result_dst)
        updated.artifacts["result_bytes"] = result_dst.stat().st_size

        # Optional traces
        traces_meta: dict[str, dict[str, Any]] = {}
        traces_src = src_dir / "traces"
        if include_traces and traces_src.is_dir():
            traces_dst = dest_dir / "traces"
            traces_dst.mkdir(parents=True, exist_ok=True)
            for tf in sorted(traces_src.iterdir()):
                if not tf.is_file():
                    continue
                tdst = traces_dst / tf.name
                if tf.resolve() != tdst.resolve():
                    shutil.copy2(tf, tdst)
                rel = f"traces/{tf.name}"
                traces_meta[rel] = {
                    "sha256": sha256_file(tdst),
                    "bytes": tdst.stat().st_size,
                    "compressed": tf.suffix == ".gz",
                }
        updated.artifacts["traces"] = traces_meta
        if traces_meta:
            first_rel, first_info = next(iter(traces_meta.items()))
            updated.artifacts["trace_file"] = first_rel
            updated.artifacts["trace_sha256"] = first_info["sha256"]
            updated.artifacts["trace_bytes"] = first_info["bytes"]
            updated.artifacts["trace_compressed"] = first_info["compressed"]

        # Optional logs
        log_files: list[str] = []
        if include_logs:
            for lf in sorted(src_dir.glob("*.log")):
                if lf.is_file():
                    ldst = dest_dir / lf.name
                    if lf.resolve() != ldst.resolve():
                        shutil.copy2(lf, ldst)
                    log_files.append(lf.name)
        updated.artifacts["log_files"] = log_files
        updated.artifacts["log_file"] = log_files[0] if log_files else None

        # Sanitized run_config.json if present
        cfg_src = src_dir / "run_config.json"
        if cfg_src.is_file():
            try:
                raw_cfg = json.loads(cfg_src.read_text(encoding="utf-8"))
                _atomic_write_json(dest_dir / "run_config.json", sanitize_config(raw_cfg))
                updated.artifacts["config_file"] = "run_config.json"
            except Exception:
                pass

        updated.updated_at_utc = _utc_now_iso()
        manifest_dict = updated.to_dict()
        _atomic_write_json(dest_dir / "manifest.json", manifest_dict)
        _atomic_write_json(self.root_dir / updated.catalog_relpath(), manifest_dict)
        return VictimManifest.from_dict(manifest_dict)

    def get_victim_manifest(
        self,
        experiment_id: str,
        slot_key: str,
    ) -> VictimManifest | None:
        stub = self._victim_catalog_dir(experiment_id) / f"{slot_key}.json"
        if not stub.is_file():
            return None
        return VictimManifest.from_dict(json.loads(stub.read_text(encoding="utf-8")))

    def list_victims(
        self,
        query: PoolQuery,
        *,
        eval_id: str | None = None,
    ) -> list[VictimRecord]:
        victims = self._load_all_victims(query.experiment_id)
        evals = self._load_all_evals(query.experiment_id)
        records = hydrate_victim_records(victims, evals)
        return [rec for rec in records if matches_query(rec, query, eval_id=eval_id)]

    def pull_victim(
        self,
        manifest: VictimManifest,
        dest_dir: str | os.PathLike,
        *,
        options: PullOptions | None = None,
    ) -> Path:
        opts = options or PullOptions()
        src_dir = self.root_dir / manifest.generation_relpath()
        if not src_dir.is_dir():
            raise StoreError(f"Victim generation directory not found in store: {src_dir}")

        dst_dir = Path(dest_dir)
        dst_dir.mkdir(parents=True, exist_ok=True)

        manifest_src = src_dir / "manifest.json"
        if manifest_src.is_file():
            _copy_and_verify(manifest_src, dst_dir / "manifest.json", verify=False)
        else:
            _atomic_write_json(dst_dir / "manifest.json", manifest.to_dict())

        if opts.include_artifacts:
            res_name = manifest.result_file
            res_src = src_dir / res_name
            if not res_src.is_file():
                raise StoreError(f"Missing victim result artifact in store: {res_src}")
            _copy_and_verify(
                res_src,
                dst_dir / res_name,
                expected_sha256=manifest.result_sha256 or None,
                verify=opts.verify_checksums,
            )

        if opts.include_traces:
            traces_src = src_dir / "traces"
            traces_meta = manifest.artifacts.get("traces") or {}
            if traces_src.is_dir():
                (dst_dir / "traces").mkdir(parents=True, exist_ok=True)
                for tf in sorted(traces_src.iterdir()):
                    if not tf.is_file():
                        continue
                    rel = f"traces/{tf.name}"
                    expected = traces_meta.get(rel, {}).get("sha256")
                    if tf.suffix == ".gz":
                        if opts.verify_checksums and expected:
                            actual = sha256_file(tf)
                            if actual != expected:
                                raise StoreError(f"Checksum mismatch for {rel}: {actual} != {expected}")
                        out_name = tf.name[:-3]
                        with gzip.open(tf, "rb") as gz_in, (dst_dir / "traces" / out_name).open("wb") as out_f:
                            shutil.copyfileobj(gz_in, out_f)
                    else:
                        _copy_and_verify(
                            tf,
                            dst_dir / "traces" / tf.name,
                            expected_sha256=expected,
                            verify=opts.verify_checksums,
                        )

        if opts.include_logs:
            for lf in sorted(src_dir.glob("*.log")):
                if lf.is_file():
                    _copy_and_verify(lf, dst_dir / lf.name, verify=False)

        if opts.include_raw_config:
            cfg_src = src_dir / "run_config.json"
            if cfg_src.is_file():
                _copy_and_verify(cfg_src, dst_dir / "run_config.json", verify=False)

        return dst_dir

    # ------------------------------------------------------------------
    # Evaluation operations
    # ------------------------------------------------------------------

    def list_evals(
        self,
        experiment_id: str,
        *,
        eval_id: str | None = None,
        judge_models: str | Sequence[str] | None = None,
    ) -> list[EvalManifest]:
        evals = self._load_all_evals(experiment_id)
        return filter_evals(evals, eval_ids=eval_id, judge_models=judge_models)

    def has_eval(
        self,
        experiment_id: str,
        eval_slot_key: str,
        eval_id: str,
        *,
        input_sha256: Mapping[str, str] | None = None,
    ) -> bool:
        stub = self._eval_catalog_dir(experiment_id) / f"{eval_slot_key}__{eval_id}.json"
        if not stub.is_file():
            return False
        ev = EvalManifest.from_dict(json.loads(stub.read_text(encoding="utf-8")))
        if ev.status != "completed":
            return False
        if input_sha256 is not None:
            for k, expected in input_sha256.items():
                if expected and ev.input_sha256.get(k) != expected:
                    return False
        return True

    def push_eval(
        self,
        local_dir: str | os.PathLike,
        eval_manifest: EvalManifest,
        *,
        overwrite: bool = False,
    ) -> EvalManifest:
        self._require_writable()
        src_dir = Path(local_dir)
        updated = copy.deepcopy(eval_manifest)
        stub_path = self.root_dir / updated.catalog_relpath()
        if stub_path.is_file() and not overwrite:
            existing = EvalManifest.from_dict(json.loads(stub_path.read_text(encoding="utf-8")))
            if existing.status == "completed":
                raise SlotExistsError(
                    f"Eval {updated.eval_slot_key!r} / {updated.eval_id!r} already exists. "
                    f"Pass overwrite=True or use a new eval_id."
                )

        dest_dir = self.root_dir / updated.eval_relpath()
        dest_dir.mkdir(parents=True, exist_ok=True)

        output_files: dict[str, dict[str, Any]] = {}
        if src_dir.is_dir():
            for path in sorted(src_dir.rglob("*")):
                if not path.is_file() or path.name == "eval_manifest.json":
                    continue
                rel = path.relative_to(src_dir).as_posix()
                dst = dest_dir / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                if path.resolve() != dst.resolve():
                    shutil.copy2(path, dst)
                output_files[rel] = {
                    "sha256": sha256_file(dst),
                    "bytes": dst.stat().st_size,
                }
        updated.output_files = output_files
        ev_dict = updated.to_dict()
        _atomic_write_json(dest_dir / "eval_manifest.json", ev_dict)
        _atomic_write_json(stub_path, ev_dict)
        return EvalManifest.from_dict(ev_dict)

    def push_evals_batch(
        self,
        items: Sequence[tuple[str | os.PathLike, EvalManifest]],
        *,
        eval_batch_id: str | None = None,
        summary_rows: Sequence[Mapping[str, Any]] | None = None,
        overwrite: bool = False,
    ) -> list[EvalManifest]:
        self._require_writable()
        pushed: list[EvalManifest] = []
        experiment_id: str | None = None
        for local_dir, ev_manifest in items:
            experiment_id = ev_manifest.experiment_id
            pushed.append(self.push_eval(local_dir, ev_manifest, overwrite=overwrite))

        if experiment_id and eval_batch_id and summary_rows is not None:
            report_dir = self.root_dir / "pools" / self._exp_id(experiment_id) / "reports" / eval_batch_id
            write_summary_files(
                report_dir,
                summary_rows,
                filename="summary",
                metadata={"experiment_id": experiment_id, "eval_batch_id": eval_batch_id},
            )
        return pushed

    def pull_eval(
        self,
        eval_manifest: EvalManifest,
        dest_dir: str | os.PathLike,
        *,
        verify_checksums: bool = True,
    ) -> Path:
        src_dir = self.root_dir / eval_manifest.eval_relpath()
        if not src_dir.is_dir():
            raise StoreError(f"Evaluation directory not found in store: {src_dir}")
        dst_dir = Path(dest_dir)
        dst_dir.mkdir(parents=True, exist_ok=True)

        ev_manifest_src = src_dir / "eval_manifest.json"
        if ev_manifest_src.is_file():
            _copy_and_verify(ev_manifest_src, dst_dir / "eval_manifest.json", verify=False)

        for rel, meta in eval_manifest.output_files.items():
            src = src_dir / rel
            if not src.is_file():
                raise StoreError(f"Missing evaluation output file {rel!r} in {src_dir}")
            _copy_and_verify(
                src,
                dst_dir / rel,
                expected_sha256=meta.get("sha256"),
                verify=verify_checksums,
            )
        return dst_dir

    def load_pool_summary(
        self,
        experiment_id: str,
        *,
        eval_ids: str | Sequence[str] | None = None,
        judge_models: str | Sequence[str] | None = None,
    ) -> list[dict[str, Any]]:
        evals = self._load_all_evals(experiment_id)
        return flatten_pool_summary(evals, eval_ids=eval_ids, judge_models=judge_models)

    def compact_catalog(self, experiment_id: str) -> dict[str, Any]:
        self._require_writable()
        exp = self._exp_id(experiment_id)
        victims = self._load_all_victims(exp)
        evals = self._load_all_evals(exp)
        index = {
            "experiment_id": exp,
            "updated_at_utc": _utc_now_iso(),
            "n_victims": len(victims),
            "n_evals": len(evals),
            "victims": {v.slot_key: v.to_dict() for v in victims},
            "evals": {f"{e.eval_slot_key}__{e.eval_id}": e.to_dict() for e in evals},
        }
        index_path = self.root_dir / "pools" / exp / "catalog" / "index.json"
        _atomic_write_json(index_path, index)
        return index
