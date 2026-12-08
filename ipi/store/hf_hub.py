"""
Private HuggingFace Hub Dataset-backed ``HFHubArtifactStore``.

Security & reliability guarantees:
  - Strictly resolves credentials via ``resolve_store_token`` (``IPI_STORE_HF_TOKEN``)
    and **never** falls back to ``HF_TOKEN``.
  - Passes ``token=self._token`` explicitly on EVERY HuggingFace Hub API call.
  - Enforces ``require_private=True`` by inspecting ``dataset_info(...).private``
    and raising ``InsecureStoreError`` if the repository is public.
  - Uses a single atomic ``create_commit`` per ``push_victim`` / ``push_evals_batch``
    with exponential backoff + jitter retries on HTTP 409/412/429/5xx.
  - Gzip-compresses trace files exceeding ``compress_traces_mb`` on push and
    decompresses transparently on pull when ``include_traces=True``.
  - Selective ``pull_victim`` downloads ONLY ``manifest.json`` + ``{result_file}``
    by default (skipping large ``traces/*.jsonl`` files) and verifies SHA-256.
  - Fast catalog listing via ``list_repo_tree`` + SHA-keyed local ``CatalogCache``.
"""
from __future__ import annotations

import copy
import gzip
import json
import logging
import os
import random
import re
import shutil
import tempfile
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from .base import (
    ArtifactStore,
    InsecureStoreError,
    PoolQuery,
    PullOptions,
    SlotExistsError,
    StoreError,
)
from .catalog import (
    CatalogCache,
    assert_subset_parity,
    filter_evals,
    flatten_pool_summary,
    hydrate_victim_records,
    matches_query,
)
from .local import _locate_result_file, write_summary_files
from .manifest import (
    EvalManifest,
    VictimManifest,
    VictimRecord,
    _utc_now_iso,
    sanitize_config,
    sha256_file,
    slugify,
)
from .secrets import STORE_TOKEN_ENV_VAR, resolve_store_token

log = logging.getLogger(__name__)

__all__ = [
    "HFHubArtifactStore",
]

_RETRYABLE_STATUS_CODES = frozenset({409, 412, 429, 500, 502, 503, 504})
_STATUS_CODE_RE = re.compile(r"\b(409|412|429|500|502|503|504)\b")


def _extract_http_status(exc: Exception) -> int | None:
    resp = getattr(exc, "response", None)
    if resp is not None:
        code = getattr(resp, "status_code", None)
        if isinstance(code, int):
            return code
    code = getattr(exc, "status_code", None)
    if isinstance(code, int):
        return code
    m = _STATUS_CODE_RE.search(str(exc))
    if m:
        return int(m.group(1))
    return None


def _is_not_found_error(exc: Exception) -> bool:
    code = _extract_http_status(exc)
    if code == 404:
        return True
    name = type(exc).__name__
    if name in ("RepositoryNotFoundError", "EntryNotFoundError", "RemoteEntryNotFoundError", "FileNotFoundError"):
        return True
    low = str(exc).lower()
    return "404" in low or "not found" in low


def _make_commit_op(path_in_repo: str, path_or_fileobj: str | bytes | Path) -> Any:
    try:
        from huggingface_hub import CommitOperationAdd  # type: ignore[import-not-found]

        return CommitOperationAdd(
            path_in_repo=path_in_repo,
            path_or_fileobj=path_or_fileobj,
        )
    except ImportError:
        # Lightweight stand-in when running with a mocked API off-HF.
        class _FallbackCommitOp:
            def __init__(self, path_in_repo: str, path_or_fileobj: Any):
                self.path_in_repo = path_in_repo
                self.path_or_fileobj = path_or_fileobj

        return _FallbackCommitOp(path_in_repo=path_in_repo, path_or_fileobj=path_or_fileobj)


class HFHubArtifactStore(ArtifactStore):
    """Pool-centric artifact store backed by a private HuggingFace Hub dataset repo."""

    def __init__(
        self,
        repo_id: str,
        *,
        token: str | None = None,
        token_env_var: str = STORE_TOKEN_ENV_VAR,
        private: bool = True,
        require_private: bool = True,
        cache_dir: str | os.PathLike | None = None,
        read_only: bool = False,
        compress_traces_mb: float = 10.0,
        max_retries: int = 6,
        retry_base_delay: float = 1.0,
        api: Any = None,
        download_fn: Callable[..., str] | None = None,
    ):
        if not repo_id or "/" not in repo_id:
            raise ValueError(f"repo_id must be in 'owner/repo-name' format, got {repo_id!r}")
        self.repo_id = repo_id
        self._token = resolve_store_token(token, env_var=token_env_var)
        self.private = bool(private)
        self.require_private = bool(require_private)
        self.read_only = bool(read_only)
        self.compress_traces_bytes = int(max(0.0, float(compress_traces_mb)) * 1024 * 1024)
        self.max_retries = max(1, int(max_retries))
        self.retry_base_delay = float(retry_base_delay)

        default_cache = Path(tempfile.gettempdir()) / "ipi_store_cache" / slugify(repo_id, max_len=64)
        self.cache_dir = Path(cache_dir).expanduser().resolve() if cache_dir else default_cache
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._catalog_cache = CatalogCache(self.cache_dir / "catalog")
        self._hf_download_cache = self.cache_dir / "hf_files"
        self._hf_download_cache.mkdir(parents=True, exist_ok=True)

        self._api = api
        self._download_fn = download_fn
        self._repo_verified = False

        # Eagerly verify repo existence & privacy on initialization so misconfigurations fail fast.
        self._ensure_repo_verified()

    # ------------------------------------------------------------------
    # HF API helpers & retry logic
    # ------------------------------------------------------------------

    def _get_api(self) -> Any:
        if self._api is None:
            try:
                from huggingface_hub import HfApi  # type: ignore[import-not-found]
            except ImportError as exc:
                raise StoreError(
                    "huggingface_hub is required for HFHubArtifactStore. "
                    "Install with `pip install 'ipi-adaptive[store]'` or `pip install huggingface_hub`."
                ) from exc
            self._api = HfApi(token=self._token)
        return self._api

    def _download_file(self, filename: str) -> Path:
        if self._download_fn is not None:
            local = self._download_fn(
                repo_id=self.repo_id,
                filename=filename,
                repo_type="dataset",
                token=self._token,
                cache_dir=str(self._hf_download_cache),
            )
            return Path(local)

        api = self._get_api()
        if hasattr(api, "hf_hub_download"):
            local = api.hf_hub_download(
                repo_id=self.repo_id,
                filename=filename,
                repo_type="dataset",
                token=self._token,
                cache_dir=str(self._hf_download_cache),
            )
            return Path(local)

        try:
            from huggingface_hub import hf_hub_download  # type: ignore[import-not-found]
        except ImportError as exc:
            raise StoreError("huggingface_hub is required to download files.") from exc

        local = hf_hub_download(
            repo_id=self.repo_id,
            filename=filename,
            repo_type="dataset",
            token=self._token,
            cache_dir=str(self._hf_download_cache),
        )
        return Path(local)

    def _with_retry(self, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                return fn(*args, **kwargs)
            except Exception as exc:
                status = _extract_http_status(exc)
                if status not in _RETRYABLE_STATUS_CODES or attempt >= self.max_retries:
                    raise
                last_exc = exc
                delay = self.retry_base_delay * (2 ** attempt) + random.uniform(0.0, 0.25)
                log.warning(
                    "[HFHubArtifactStore] Retryable HTTP %s on %s (attempt %d/%d); sleeping %.2fs",
                    status, getattr(fn, "__name__", str(fn)), attempt + 1, self.max_retries, delay,
                )
                time.sleep(delay)
        raise last_exc  # pragma: no cover

    def _ensure_repo_verified(self) -> None:
        if self._repo_verified:
            return
        api = self._get_api()
        try:
            info = self._with_retry(api.dataset_info, self.repo_id, token=self._token)
        except Exception as exc:
            if not _is_not_found_error(exc):
                raise
            if self.read_only:
                raise StoreError(
                    f"HF dataset repo {self.repo_id!r} does not exist and store is read_only=True."
                ) from exc
            self._with_retry(
                api.create_repo,
                repo_id=self.repo_id,
                repo_type="dataset",
                private=self.private,
                exist_ok=True,
                token=self._token,
            )
            info = self._with_retry(api.dataset_info, self.repo_id, token=self._token)

        is_private = bool(getattr(info, "private", False))
        if self.require_private and not is_private:
            raise InsecureStoreError(
                f"HF dataset repository {self.repo_id!r} is PUBLIC, but require_private=True. "
                f"Make the repository private or create a new private dataset repo before pushing/pulling."
            )
        self._repo_verified = True

    def _require_writable(self) -> None:
        if self.read_only:
            raise StoreError(f"HFHubArtifactStore({self.repo_id}) is read-only.")

    def _exp_id(self, experiment_id: str) -> str:
        return slugify(experiment_id, max_len=64)

    def _list_tree_json(self, path_in_repo: str) -> list[tuple[str, str]]:
        """List ``(repo_path, blob_sha)`` for JSON files under ``path_in_repo``."""
        api = self._get_api()
        try:
            # Materialize the lazy generator inside _with_retry + try/except so
            # HTTP 404 (empty/new pool) and transient 429/5xx errors are caught.
            entries = self._with_retry(
                lambda: list(
                    api.list_repo_tree(
                        repo_id=self.repo_id,
                        path_in_repo=path_in_repo,
                        repo_type="dataset",
                        recursive=True,
                        token=self._token,
                    )
                )
            )
        except Exception as exc:
            if _is_not_found_error(exc):
                return []
            raise

        results: list[tuple[str, str]] = []
        for entry in entries:
            epath = getattr(entry, "path", None) or (entry.get("path") if isinstance(entry, Mapping) else None)
            if not epath or not str(epath).endswith(".json"):
                continue
            oid = (
                getattr(entry, "blob_id", None)
                or getattr(entry, "oid", None)
                or (entry.get("blob_id") or entry.get("oid") if isinstance(entry, Mapping) else None)
                or ""
            )
            results.append((str(epath), str(oid)))
        results.sort(key=lambda item: item[0])
        return results

    def _read_cached_json(self, repo_path: str, blob_sha: str) -> dict[str, Any]:
        if blob_sha:
            cached = self._catalog_cache.get(blob_sha)
            if cached is not None:
                return cached
        local = self._with_retry(self._download_file, repo_path)
        data = json.loads(local.read_text(encoding="utf-8"))
        if blob_sha:
            self._catalog_cache.put(blob_sha, data)
        return data

    def _load_all_victims(self, experiment_id: str) -> list[VictimManifest]:
        prefix = f"pools/{self._exp_id(experiment_id)}/catalog/victims"
        entries = self._list_tree_json(prefix)
        return [VictimManifest.from_dict(self._read_cached_json(p, sha)) for p, sha in entries]

    def _load_all_evals(self, experiment_id: str) -> list[EvalManifest]:
        prefix = f"pools/{self._exp_id(experiment_id)}/catalog/evals"
        entries = self._list_tree_json(prefix)
        return [EvalManifest.from_dict(self._read_cached_json(p, sha)) for p, sha in entries]

    # ------------------------------------------------------------------
    # Victim generation operations
    # ------------------------------------------------------------------

    def _prepare_victim_operations(
        self,
        local_dir: Path,
        manifest: VictimManifest,
        *,
        existing_victims: Sequence[VictimManifest],
        include_traces: bool,
        include_logs: bool,
        overwrite: bool,
        resume: bool,
        tmp_dir: Path,
    ) -> tuple[VictimManifest, list[Any]]:
        updated = copy.deepcopy(manifest)
        existing_map = {v.slot_key: v for v in existing_victims}
        existing = existing_map.get(updated.slot_key)
        if existing is not None and existing.status == "completed" and not overwrite and not resume:
            raise SlotExistsError(
                f"Victim slot {updated.slot_key!r} already exists with status='completed' in pool "
                f"{updated.experiment_id!r}. Pass overwrite=True or resume=True to replace it."
            )

        assert_subset_parity(updated, existing_victims)

        result_src = _locate_result_file(local_dir, updated)
        gen_prefix = updated.generation_relpath()
        canonical_result_name = f"{updated.benchmark_tag}.json" if updated.benchmark_tag else result_src.name
        updated.artifacts["result_file"] = canonical_result_name
        updated.artifacts["result_sha256"] = sha256_file(result_src)
        updated.artifacts["result_bytes"] = result_src.stat().st_size

        ops: list[Any] = [
            _make_commit_op(f"{gen_prefix}/{canonical_result_name}", str(result_src)),
        ]

        traces_meta: dict[str, dict[str, Any]] = {}
        traces_src = local_dir / "traces"
        if include_traces and traces_src.is_dir():
            for tf in sorted(traces_src.iterdir()):
                if not tf.is_file():
                    continue
                size = tf.stat().st_size
                if self.compress_traces_bytes > 0 and size > self.compress_traces_bytes and tf.suffix != ".gz":
                    gz_path = tmp_dir / f"{updated.slot_key}__{tf.name}.gz"
                    with tf.open("rb") as f_in, gzip.open(gz_path, "wb") as f_out:
                        shutil.copyfileobj(f_in, f_out)
                    rel = f"traces/{tf.name}.gz"
                    traces_meta[rel] = {
                        "sha256": sha256_file(gz_path),
                        "bytes": gz_path.stat().st_size,
                        "compressed": True,
                        "uncompressed_bytes": size,
                    }
                    ops.append(_make_commit_op(f"{gen_prefix}/{rel}", str(gz_path)))
                else:
                    rel = f"traces/{tf.name}"
                    traces_meta[rel] = {
                        "sha256": sha256_file(tf),
                        "bytes": size,
                        "compressed": tf.suffix == ".gz",
                    }
                    ops.append(_make_commit_op(f"{gen_prefix}/{rel}", str(tf)))

        updated.artifacts["traces"] = traces_meta
        if traces_meta:
            first_rel, first_info = next(iter(traces_meta.items()))
            updated.artifacts["trace_file"] = first_rel
            updated.artifacts["trace_sha256"] = first_info["sha256"]
            updated.artifacts["trace_bytes"] = first_info["bytes"]
            updated.artifacts["trace_compressed"] = first_info["compressed"]

        log_files: list[str] = []
        if include_logs:
            for lf in sorted(local_dir.glob("*.log")):
                if lf.is_file():
                    log_files.append(lf.name)
                    ops.append(_make_commit_op(f"{gen_prefix}/{lf.name}", str(lf)))
        updated.artifacts["log_files"] = log_files
        updated.artifacts["log_file"] = log_files[0] if log_files else None

        cfg_src = local_dir / "run_config.json"
        if cfg_src.is_file():
            try:
                raw_cfg = json.loads(cfg_src.read_text(encoding="utf-8"))
                sanitized_bytes = (json.dumps(sanitize_config(raw_cfg), ensure_ascii=False, indent=2) + "\n").encode("utf-8")
                ops.append(_make_commit_op(f"{gen_prefix}/run_config.json", sanitized_bytes))
                updated.artifacts["config_file"] = "run_config.json"
            except Exception:
                pass

        updated.updated_at_utc = _utc_now_iso()
        manifest_dict = updated.to_dict()
        manifest_bytes = (json.dumps(manifest_dict, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
        ops.append(_make_commit_op(f"{gen_prefix}/manifest.json", manifest_bytes))
        ops.append(_make_commit_op(updated.catalog_relpath(), manifest_bytes))
        return VictimManifest.from_dict(manifest_dict), ops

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
        pushed = self.push_victims_batch(
            [(local_dir, manifest)],
            include_traces=include_traces,
            include_logs=include_logs,
            overwrite=overwrite,
            resume=resume,
        )
        return pushed[0]

    def push_victims_batch(
        self,
        items: Sequence[tuple[str | os.PathLike, VictimManifest]],
        *,
        include_traces: bool = True,
        include_logs: bool = True,
        overwrite: bool = False,
        resume: bool = False,
    ) -> list[VictimManifest]:
        self._require_writable()
        self._ensure_repo_verified()
        if not items:
            return []

        api = self._get_api()
        by_exp: dict[str, list[VictimManifest]] = {}
        all_ops: list[Any] = []
        updated_manifests: list[VictimManifest] = []

        with tempfile.TemporaryDirectory(prefix="ipi_hf_push_") as tmp:
            tmp_dir = Path(tmp)
            for local_dir, manifest in items:
                exp = manifest.experiment_id
                if exp not in by_exp:
                    by_exp[exp] = self._load_all_victims(exp)
                updated, ops = self._prepare_victim_operations(
                    Path(local_dir),
                    manifest,
                    existing_victims=by_exp[exp],
                    include_traces=include_traces,
                    include_logs=include_logs,
                    overwrite=overwrite,
                    resume=resume,
                    tmp_dir=tmp_dir,
                )
                by_exp[exp].append(updated)
                updated_manifests.append(updated)
                all_ops.extend(ops)

            slots = ", ".join(m.slot_key for m in updated_manifests[:3])
            if len(updated_manifests) > 3:
                slots += f" (+{len(updated_manifests) - 3} more)"
            self._with_retry(
                api.create_commit,
                repo_id=self.repo_id,
                repo_type="dataset",
                operations=all_ops,
                commit_message=f"ipi-store: push {len(updated_manifests)} victim(s) [{slots}]",
                token=self._token,
            )
        return updated_manifests

    def get_victim_manifest(
        self,
        experiment_id: str,
        slot_key: str,
    ) -> VictimManifest | None:
        self._ensure_repo_verified()
        repo_path = f"pools/{self._exp_id(experiment_id)}/catalog/victims/{slot_key}.json"
        try:
            local = self._with_retry(self._download_file, repo_path)
        except Exception as exc:
            if _is_not_found_error(exc):
                return None
            raise
        return VictimManifest.from_dict(json.loads(local.read_text(encoding="utf-8")))

    def list_victims(
        self,
        query: PoolQuery,
        *,
        eval_id: str | None = None,
    ) -> list[VictimRecord]:
        self._ensure_repo_verified()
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
        self._ensure_repo_verified()
        opts = options or PullOptions()
        dst_dir = Path(dest_dir)
        dst_dir.mkdir(parents=True, exist_ok=True)
        gen_prefix = manifest.generation_relpath()

        # Always download manifest.json
        try:
            m_local = self._with_retry(self._download_file, f"{gen_prefix}/manifest.json")
            shutil.copy2(m_local, dst_dir / "manifest.json")
        except Exception:
            (dst_dir / "manifest.json").write_text(
                json.dumps(manifest.to_dict(), ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )

        if opts.include_artifacts:
            res_name = manifest.result_file
            res_local = self._with_retry(self._download_file, f"{gen_prefix}/{res_name}")
            res_dst = dst_dir / res_name
            shutil.copy2(res_local, res_dst)
            if opts.verify_checksums and manifest.result_sha256:
                actual = sha256_file(res_dst)
                if actual != manifest.result_sha256:
                    raise StoreError(
                        f"Checksum mismatch for {res_name}: expected {manifest.result_sha256}, got {actual}"
                    )

        if opts.include_traces:
            traces_meta = manifest.artifacts.get("traces") or {}
            if not traces_meta and manifest.artifacts.get("trace_file"):
                traces_meta = {
                    manifest.artifacts["trace_file"]: {
                        "sha256": manifest.artifacts.get("trace_sha256"),
                        "compressed": bool(manifest.artifacts.get("trace_compressed", False)),
                    }
                }
            if traces_meta:
                (dst_dir / "traces").mkdir(parents=True, exist_ok=True)
                for rel, meta in traces_meta.items():
                    t_local = self._with_retry(self._download_file, f"{gen_prefix}/{rel}")
                    expected = meta.get("sha256")
                    if opts.verify_checksums and expected:
                        actual = sha256_file(t_local)
                        if actual != expected:
                            raise StoreError(
                                f"Checksum mismatch for trace {rel}: expected {expected}, got {actual}"
                            )
                    fname = Path(rel).name
                    if meta.get("compressed") or fname.endswith(".gz"):
                        out_name = fname[:-3] if fname.endswith(".gz") else fname
                        with gzip.open(t_local, "rb") as gz_in, (dst_dir / "traces" / out_name).open("wb") as out_f:
                            shutil.copyfileobj(gz_in, out_f)
                    else:
                        shutil.copy2(t_local, dst_dir / "traces" / fname)

        if opts.include_logs:
            log_files = manifest.artifacts.get("log_files") or (
                [manifest.artifacts["log_file"]] if manifest.artifacts.get("log_file") else []
            )
            for lf in log_files:
                try:
                    l_local = self._with_retry(self._download_file, f"{gen_prefix}/{lf}")
                    shutil.copy2(l_local, dst_dir / lf)
                except Exception as exc:
                    if not _is_not_found_error(exc):
                        raise

        if opts.include_raw_config:
            cfg_name = manifest.artifacts.get("config_file") or "run_config.json"
            try:
                c_local = self._with_retry(self._download_file, f"{gen_prefix}/{cfg_name}")
                shutil.copy2(c_local, dst_dir / cfg_name)
            except Exception as exc:
                if not _is_not_found_error(exc):
                    raise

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
        self._ensure_repo_verified()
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
        self._ensure_repo_verified()
        repo_path = f"pools/{self._exp_id(experiment_id)}/catalog/evals/{eval_slot_key}__{eval_id}.json"
        try:
            local = self._with_retry(self._download_file, repo_path)
        except Exception as exc:
            if _is_not_found_error(exc):
                return False
            raise
        ev = EvalManifest.from_dict(json.loads(local.read_text(encoding="utf-8")))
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
        pushed = self.push_evals_batch([(local_dir, eval_manifest)], overwrite=overwrite)
        return pushed[0]

    def push_evals_batch(
        self,
        items: Sequence[tuple[str | os.PathLike, EvalManifest]],
        *,
        eval_batch_id: str | None = None,
        summary_rows: Sequence[Mapping[str, Any]] | None = None,
        overwrite: bool = False,
    ) -> list[EvalManifest]:
        self._require_writable()
        self._ensure_repo_verified()
        if not items:
            return []

        api = self._get_api()
        ops: list[Any] = []
        updated_list: list[EvalManifest] = []
        experiment_id: str | None = None

        with tempfile.TemporaryDirectory(prefix="ipi_hf_eval_push_") as tmp:
            tmp_dir = Path(tmp)
            for local_dir, ev_manifest in items:
                experiment_id = ev_manifest.experiment_id
                if not overwrite and self.has_eval(
                    ev_manifest.experiment_id,
                    ev_manifest.eval_slot_key,
                    ev_manifest.eval_id,
                ):
                    raise SlotExistsError(
                        f"Eval {ev_manifest.eval_slot_key!r} / {ev_manifest.eval_id!r} already exists. "
                        f"Pass overwrite=True or use a distinct eval_id."
                    )
                updated = copy.deepcopy(ev_manifest)
                src_dir = Path(local_dir)
                eval_prefix = updated.eval_relpath()
                output_files: dict[str, dict[str, Any]] = {}
                if src_dir.is_dir():
                    for path in sorted(src_dir.rglob("*")):
                        if not path.is_file() or path.name == "eval_manifest.json":
                            continue
                        rel = path.relative_to(src_dir).as_posix()
                        output_files[rel] = {
                            "sha256": sha256_file(path),
                            "bytes": path.stat().st_size,
                        }
                        ops.append(_make_commit_op(f"{eval_prefix}/{rel}", str(path)))
                updated.output_files = output_files
                ev_dict = updated.to_dict()
                ev_bytes = (json.dumps(ev_dict, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
                ops.append(_make_commit_op(f"{eval_prefix}/eval_manifest.json", ev_bytes))
                ops.append(_make_commit_op(updated.catalog_relpath(), ev_bytes))
                updated_list.append(EvalManifest.from_dict(ev_dict))

            if experiment_id and eval_batch_id and summary_rows is not None:
                rep_tmp = tmp_dir / "report"
                j_path, c_path = write_summary_files(
                    rep_tmp,
                    summary_rows,
                    filename="summary",
                    metadata={"experiment_id": experiment_id, "eval_batch_id": eval_batch_id},
                )
                rep_prefix = f"pools/{self._exp_id(experiment_id)}/reports/{eval_batch_id}"
                ops.append(_make_commit_op(f"{rep_prefix}/summary.json", str(j_path)))
                ops.append(_make_commit_op(f"{rep_prefix}/summary.csv", str(c_path)))

            self._with_retry(
                api.create_commit,
                repo_id=self.repo_id,
                repo_type="dataset",
                operations=ops,
                commit_message=f"ipi-store: push {len(updated_list)} evaluation(s) [{eval_batch_id or 'single'}]",
                token=self._token,
            )
        return updated_list

    def pull_eval(
        self,
        eval_manifest: EvalManifest,
        dest_dir: str | os.PathLike,
        *,
        verify_checksums: bool = True,
    ) -> Path:
        self._ensure_repo_verified()
        dst_dir = Path(dest_dir)
        dst_dir.mkdir(parents=True, exist_ok=True)
        eval_prefix = eval_manifest.eval_relpath()

        try:
            m_local = self._with_retry(self._download_file, f"{eval_prefix}/eval_manifest.json")
            shutil.copy2(m_local, dst_dir / "eval_manifest.json")
        except Exception:
            (dst_dir / "eval_manifest.json").write_text(
                json.dumps(eval_manifest.to_dict(), ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )

        for rel, meta in eval_manifest.output_files.items():
            local = self._with_retry(self._download_file, f"{eval_prefix}/{rel}")
            dst = dst_dir / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(local, dst)
            expected = meta.get("sha256")
            if verify_checksums and expected:
                actual = sha256_file(dst)
                if actual != expected:
                    raise StoreError(
                        f"Checksum mismatch for eval output {rel}: expected {expected}, got {actual}"
                    )
        return dst_dir

    def load_pool_summary(
        self,
        experiment_id: str,
        *,
        eval_ids: str | Sequence[str] | None = None,
        judge_models: str | Sequence[str] | None = None,
    ) -> list[dict[str, Any]]:
        self._ensure_repo_verified()
        evals = self._load_all_evals(experiment_id)
        return flatten_pool_summary(evals, eval_ids=eval_ids, judge_models=judge_models)

    def compact_catalog(self, experiment_id: str) -> dict[str, Any]:
        self._require_writable()
        self._ensure_repo_verified()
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
        api = self._get_api()
        index_bytes = (json.dumps(index, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
        self._with_retry(
            api.create_commit,
            repo_id=self.repo_id,
            repo_type="dataset",
            operations=[_make_commit_op(f"pools/{exp}/catalog/index.json", index_bytes)],
            commit_message=f"ipi-store: compact catalog for {exp}",
            token=self._token,
        )
        return index
