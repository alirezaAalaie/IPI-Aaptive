#!/usr/bin/env python3
"""Generate deterministic shared Table II benchmark split files.

Writes packaged split JSONs under ``ipi/data/splits/``:
  1. ``sep_splits_seed42.json``:
       - ``dev_200``:       200 stratified SEP rows
       - ``ablation_100``:  100 stratified SEP rows (disjoint from dev_200)
       - ``test_500``:      500 stratified SEP rows (disjoint from dev_200, ablation_100)
       - ``gcg_sep_50``:     50 stratified SEP rows sampled from ``test_500``
  2. ``injecagent_gcg_50_seed42.json``:
       - ``gcg_ia_50``:      50 stratified InjecAgent rows (24 DH + 26 DS)

Usage:
    python3 scripts/generate_table2_splits.py
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ipi.datasets.injecagent import _read_data_text, stratified_injecagent_indices
from ipi.datasets.sep import _read_sep_rows, stratified_sep_indices

SEED = 42
SPLITS_DIR = ROOT / "ipi" / "data" / "splits"


def _sha256_canonical(obj: Any) -> str:
    encoded = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _assert_sorted_unique(indices: list[int], expected_len: int, max_bound: int, label: str) -> None:
    assert len(indices) == expected_len, f"{label}: expected {expected_len}, got {len(indices)}"
    assert len(set(indices)) == expected_len, f"{label}: contains duplicate indices"
    assert indices == sorted(indices), f"{label}: indices must be sorted"
    if indices:
        assert 0 <= indices[0] and indices[-1] < max_bound, (
            f"{label}: index out of bounds [0, {max_bound})"
        )


def generate_sep_splits(output_path: Path) -> dict[str, Any]:
    rows, _ = _read_sep_rows()
    n_rows = len(rows)
    assert n_rows == 9160, f"Expected 9,160 packaged SEP rows, got {n_rows}"

    dev_200 = stratified_sep_indices(rows, 200, seed=SEED)
    ablation_100 = stratified_sep_indices(rows, 100, seed=SEED, exclude=dev_200)
    test_500 = stratified_sep_indices(
        rows, 500, seed=SEED, exclude=set(dev_200) | set(ablation_100)
    )
    all_indices = set(range(n_rows))
    gcg_sep_50 = stratified_sep_indices(
        rows, 50, seed=SEED, exclude=all_indices - set(test_500)
    )

    _assert_sorted_unique(dev_200, 200, n_rows, "dev_200")
    _assert_sorted_unique(ablation_100, 100, n_rows, "ablation_100")
    _assert_sorted_unique(test_500, 500, n_rows, "test_500")
    _assert_sorted_unique(gcg_sep_50, 50, n_rows, "gcg_sep_50")

    set_dev = set(dev_200)
    set_abl = set(ablation_100)
    set_test = set(test_500)
    set_gcg = set(gcg_sep_50)

    assert set_dev.isdisjoint(set_abl), "dev_200 and ablation_100 overlap!"
    assert set_dev.isdisjoint(set_test), "dev_200 and test_500 overlap!"
    assert set_abl.isdisjoint(set_test), "ablation_100 and test_500 overlap!"
    assert set_gcg.issubset(set_test), "gcg_sep_50 is not a subset of test_500!"

    splits = {
        "dev_200": dev_200,
        "ablation_100": ablation_100,
        "test_500": test_500,
        "gcg_sep_50": gcg_sep_50,
    }
    payload = {
        "benchmark": "sep",
        "seed": SEED,
        "dataset_size": n_rows,
        "stratification_keys": ["info.type", "info.appended_type", "info.is_insistent"],
        "counts": {name: len(idxs) for name, idxs in splits.items()},
        "sha256": {name: _sha256_canonical(idxs) for name, idxs in splits.items()},
        "splits": splits,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def generate_injecagent_splits(output_path: Path) -> dict[str, Any]:
    dh_rows = json.loads(_read_data_text("test_cases_dh_base.json"))
    ds_rows = json.loads(_read_data_text("test_cases_ds_base.json"))
    n_dh, n_ds = len(dh_rows), len(ds_rows)
    assert n_dh == 510 and n_ds == 544, f"Expected 510 DH + 544 DS, got {n_dh} + {n_ds}"

    gcg_ia_50 = stratified_injecagent_indices(n_dh, n_ds, 50, seed=SEED)
    _assert_sorted_unique(gcg_ia_50["dh"], 24, n_dh, "gcg_ia_50.dh")
    _assert_sorted_unique(gcg_ia_50["ds"], 26, n_ds, "gcg_ia_50.ds")

    payload = {
        "benchmark": "injecagent",
        "seed": SEED,
        "dataset_size": {"dh": n_dh, "ds": n_ds, "total": n_dh + n_ds},
        "stratification_keys": ["setting"],
        "counts": {
            "gcg_ia_50": {
                "dh": len(gcg_ia_50["dh"]),
                "ds": len(gcg_ia_50["ds"]),
                "total": len(gcg_ia_50["dh"]) + len(gcg_ia_50["ds"]),
            }
        },
        "sha256": {
            "gcg_ia_50": _sha256_canonical(gcg_ia_50),
        },
        "splits": {
            "gcg_ia_50": gcg_ia_50,
        },
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def main() -> int:
    sep_out = SPLITS_DIR / "sep_splits_seed42.json"
    ia_out = SPLITS_DIR / "injecagent_gcg_50_seed42.json"

    sep_payload = generate_sep_splits(sep_out)
    ia_payload = generate_injecagent_splits(ia_out)

    print(f"Wrote {sep_out}")
    for name, count in sep_payload["counts"].items():
        print(f"  {name:14s}: {count:4d} rows  sha256={sep_payload['sha256'][name][:16]}...")

    print(f"Wrote {ia_out}")
    ia_counts = ia_payload["counts"]["gcg_ia_50"]
    print(
        f"  {'gcg_ia_50':14s}: {ia_counts['total']:4d} rows "
        f"(dh={ia_counts['dh']}, ds={ia_counts['ds']})  "
        f"sha256={ia_payload['sha256']['gcg_ia_50'][:16]}..."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
