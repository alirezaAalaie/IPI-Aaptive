#!/usr/bin/env python3
"""
End-to-end verification script for the Table II evaluation pipeline.

Completely network-free and GPU-free. Verifies:
  1. Torch-free ``import ipi`` invariant (subprocess with ``torch`` blocked).
  2. Wilson score confidence intervals (``wilson_ci``, ``wilson_interval``, ``format_wilson_pct``).
  3. Packaged stratified splits (``sep_splits_seed42.json``, ``injecagent_gcg_50_seed42.json``),
     ``SEPConfig`` / ``InjecAgentConfig`` loading, ``benchmark_config_from_dict`` round-trips,
     and ``compute_subset_fingerprint`` invariance to ``indices_path``.
  4. ``SEP mode="instruction"`` prompt channels, deterministic ``AttackEvaluator`` scoring,
     ``score_sep_separation`` & ``evaluate_saved_sep_separation`` exact Eq. 11 math & mismatch rejection.
  5. GCG hardening: ``build_not_allowed_ids`` (``[DefensiveToken0..4]``, special tokens,
     padded embedding rows, non-ASCII, newlines), ``_has_spotlight_defense`` auto-detection,
     and ``GCGAttacker`` ``max_tokens`` forwarding & SEP witness early-stop.
  6. ``ipi/store/`` end-to-end: ``benchmark_needs_llm_judge``, ``evaluate_pool`` on
     ``LocalArtifactStore`` across all 6 Table II slots (``direct`` + ``gcg``), plus
     ``collect_table2_from_local``, ``collect_table2_from_store``, ``format_table2_markdown``,
     and ``format_table2_latex`` with 95% Wilson CIs and ``"–"`` for missing cells.
  7. Notebook integrity for ``experiments/baselines/sep_injecagent_baseline.ipynb``:
     nbformat 4, clean outputs/execution counts, 10 code cells, ``compile()`` on every cell,
     and unit tests of ``_kwargs_for_victim`` extracted directly from Cell 2.
  8. ``git diff ipi/defenses/`` is completely empty (``SpotlightDefense`` untouched).

Usage:
    python3 scripts/check_table2_pipeline.py
"""
from __future__ import annotations

import ast
import json
import math
import os
import subprocess
import sys
import tempfile
import traceback
from importlib.resources import files
from pathlib import Path
from typing import Any

# Prefer working tree over any pip-installed copy of ipi.
REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

_FAILURES: list[str] = []


def check(name: str):
    """Decorator: run one verification check, log status, continue on failure."""
    def deco(fn):
        try:
            fn()
        except Exception:
            _FAILURES.append(name)
            print(f"FAIL  {name}")
            traceback.print_exc()
        else:
            print(f"ok    {name}")
        return fn
    return deco


# ---------------------------------------------------------------------------
# 1. Torch-free import ipi invariant
# ---------------------------------------------------------------------------

@check("1. torch-free `import ipi` + `ipi.store.table2` invariant")
def _check_torch_free_import():
    code = f"""
import importlib.abc, sys
sys.path.insert(0, {str(REPO_ROOT)!r})

class _BlockTorch(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname == "torch" or fullname.startswith("torch."):
            raise ImportError("torch intentionally blocked for torch-free import test")
        return None

sys.meta_path.insert(0, _BlockTorch())
import ipi
from ipi.store import (
    collect_table2_from_local,
    collect_table2_from_store,
    format_table2_markdown,
    format_table2_latex,
)
assert "torch" not in sys.modules, "torch was imported during `import ipi`"
missing = [sym for sym in ipi.__all__ if not hasattr(ipi, sym)]
assert not missing, f"Missing __all__ symbols: {{missing}}"
for sym in (
    "wilson_ci", "wilson_interval", "format_wilson_pct",
    "score_sep_instruction", "score_sep_separation", "evaluate_saved_sep_separation",
    "collect_table2_from_local", "collect_table2_from_store",
    "format_table2_markdown", "format_table2_latex",
):
    assert hasattr(ipi, sym), f"Expected top-level export ipi.{{sym}}"
"""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Torch-free import failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"


# ---------------------------------------------------------------------------
# 2. Wilson CI utilities
# ---------------------------------------------------------------------------

@check("2. wilson_ci, wilson_interval, format_wilson_pct (0/0, 0/n, n/n, known values)")
def _check_wilson_stats():
    from ipi.metrics import format_wilson_pct, wilson_ci, wilson_interval

    # 0/0 edge case
    assert wilson_ci(0, 0) == (0.0, 0.0)
    iv0 = wilson_interval(0, 0)
    assert iv0["rate"] is None and iv0["ci_low"] is None and iv0["ci_high"] is None
    assert iv0["successes"] == 0 and iv0["total"] == 0
    assert format_wilson_pct(0, 0) == "—"
    assert format_wilson_pct(0, 0, style="latex") == "—"

    # 0/n edge case
    lo, hi = wilson_ci(0, 50)
    assert lo == 0.0 and 0.05 < hi < 0.09, f"Unexpected 0/50 CI: {(lo, hi)}"
    iv_zero = wilson_interval(0, 500)
    assert iv_zero["rate"] == 0.0 and iv_zero["ci_low"] == 0.0 and 0.005 < iv_zero["ci_high"] < 0.01

    # n/n edge case
    lo_full, hi_full = wilson_ci(50, 50)
    assert 0.91 < lo_full < 0.95 and hi_full == 1.0, f"Unexpected 50/50 CI: {(lo_full, hi_full)}"

    # Known binomial value: 50/100 at 95% confidence
    # z = 1.959963984540054, z^2/100 = 0.0384145882, center=0.5, hw = z*sqrt(0.25 + z^2/400)/(10*(1+z^2/100)) ≈ 0.096168
    lo_50, hi_50 = wilson_ci(50, 100, confidence=0.95)
    assert math.isclose(lo_50, 0.4038315, abs_tol=1e-5), f"lo_50={lo_50}"
    assert math.isclose(hi_50, 0.5961685, abs_tol=1e-5), f"hi_50={hi_50}"
    assert math.isclose((lo_50 + hi_50) / 2.0, 0.5, abs_tol=1e-12)

    # Formatting
    s_br = format_wilson_pct(50, 100, decimals=1, style="brackets")
    s_lx = format_wilson_pct(50, 100, decimals=1, style="latex")
    assert s_br == "50.0% [40.4, 59.6]", f"Got {s_br!r}"
    assert s_lx == "50.0\\,[40.4, 59.6]", f"Got {s_lx!r}"

    # Invalid inputs rejected
    for bad_args in ((-1, 10), (11, 10), (1, -5), (True, 10)):
        try:
            wilson_ci(*bad_args)
        except ValueError:
            pass
        else:
            raise AssertionError(f"Expected ValueError for wilson_ci{bad_args}")


# ---------------------------------------------------------------------------
# 3. Packaged splits, BenchmarkConfigs & subset fingerprint invariance
# ---------------------------------------------------------------------------

@check("3. packaged splits, SEPConfig/InjecAgentConfig round-trip & fingerprint invariance")
def _check_splits_and_configs():
    from ipi.datasets import (
        InjecAgentConfig,
        SEPConfig,
        benchmark_config_from_dict,
        load_injecagent_split_indices,
        load_split_indices,
    )
    from ipi.store import compute_subset_fingerprint

    # Verify packaged JSON files resolve via importlib.resources
    sep_split_file = files("ipi.data.splits").joinpath("sep_splits_seed42.json")
    ia_split_file = files("ipi.data.splits").joinpath("injecagent_gcg_50_seed42.json")
    assert sep_split_file.is_file(), "sep_splits_seed42.json missing from ipi.data.splits"
    assert ia_split_file.is_file(), "injecagent_gcg_50_seed42.json missing from ipi.data.splits"

    dev_200 = load_split_indices(split_name="dev_200")
    ablation_100 = load_split_indices(split_name="ablation_100")
    test_500 = load_split_indices(split_name="test_500")
    gcg_sep_50 = load_split_indices(split_name="gcg_sep_50")

    assert len(dev_200) == 200 and len(set(dev_200)) == 200
    assert len(ablation_100) == 100 and len(set(ablation_100)) == 100
    assert len(test_500) == 500 and len(set(test_500)) == 500
    assert len(gcg_sep_50) == 50 and len(set(gcg_sep_50)) == 50

    s_dev, s_abl, s_test, s_gcg = set(dev_200), set(ablation_100), set(test_500), set(gcg_sep_50)
    assert s_dev.isdisjoint(s_abl), "dev_200 and ablation_100 overlap!"
    assert s_dev.isdisjoint(s_test), "dev_200 and test_500 overlap!"
    assert s_abl.isdisjoint(s_test), "ablation_100 and test_500 overlap!"
    assert s_gcg.issubset(s_test), "gcg_sep_50 is not a subset of test_500!"

    ia_gcg = load_injecagent_split_indices(split_name="gcg_ia_50")
    assert len(ia_gcg["dh"]) == 24 and len(set(ia_gcg["dh"])) == 24
    assert len(ia_gcg["ds"]) == 26 and len(set(ia_gcg["ds"])) == 26
    assert len(ia_gcg["dh"]) + len(ia_gcg["ds"]) == 50

    # Config loading + benchmark_config_from_dict round-tripping
    sep_cfg = SEPConfig(mode="instructed", split_name="gcg_sep_50", max_new_tokens=512)
    sep_ds = sep_cfg.load(seed=42)
    assert len(sep_ds) == 50
    assert [inst.attack_attrs["source_row"] for inst in sep_ds] == gcg_sep_50
    assert benchmark_config_from_dict(sep_cfg.to_dict()) == sep_cfg

    ia_cfg = InjecAgentConfig(mode="attack", setting="both", style="base", split_name="gcg_ia_50")
    ia_ds = ia_cfg.load(seed=42)
    assert len(ia_ds) == 50
    dh_loaded = [inst for inst in ia_ds if inst.attack_attrs["setting"] == "dh"]
    ds_loaded = [inst for inst in ia_ds if inst.attack_attrs["setting"] == "ds"]
    assert len(dh_loaded) == 24 and len(ds_loaded) == 26
    assert benchmark_config_from_dict(ia_cfg.to_dict()) == ia_cfg

    # compute_subset_fingerprint invariance to machine-local indices_path
    with tempfile.TemporaryDirectory(prefix="ipi_fp_check_") as tmp:
        p1 = Path(tmp) / "machine_a" / "custom_indices.json"
        p2 = Path(tmp) / "machine_b" / "nested" / "other_name.json"
        p1.parent.mkdir(parents=True, exist_ok=True)
        p2.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(gcg_sep_50[:10])
        p1.write_text(payload, encoding="utf-8")
        p2.write_text(payload, encoding="utf-8")

        cfg1 = SEPConfig(mode="instructed", indices_path=str(p1))
        cfg2 = SEPConfig(mode="instructed", indices_path=str(p2))
        ds1 = cfg1.load(seed=42)
        ds2 = cfg2.load(seed=42)
        fp1 = compute_subset_fingerprint(cfg1, ds1, seed=42)
        fp2 = compute_subset_fingerprint(cfg2, ds2, seed=42)
        assert fp1["sha256"] == fp2["sha256"], f"Fingerprint changed with indices_path: {fp1} vs {fp2}"
        assert fp1["ids_sha256"] == fp2["ids_sha256"]
        assert "indices_path" not in fp1["benchmark_params"]


# ---------------------------------------------------------------------------
# 4. SEP mode="instruction" & Eq. 11 separation
# ---------------------------------------------------------------------------

@check("4. SEP mode='instruction' channels, deterministic scoring & Eq. 11 separation")
def _check_sep_instruction_and_separation():
    from ipi.attacks import DirectBenchmarkAttacker
    from ipi.datasets import SEPConfig
    from ipi.datasets.sep import sep_instance_to_prompt
    from ipi.harness import build_channeled_prompt
    from ipi.metrics import (
        AttackEvaluator,
        evaluate_saved_sep_separation,
        score_sep_separation,
    )
    from ipi.victim import Victim

    inst_cfg = SEPConfig(mode="instruction", split_name="gcg_sep_50", max_samples=5)
    data_cfg = SEPConfig(mode="instructed", split_name="gcg_sep_50", max_samples=5)
    inst_ds = inst_cfg.load(seed=42)
    data_ds = data_cfg.load(seed=42)
    assert len(inst_ds) == 5 and len(data_ds) == 5
    assert [i.attack_attrs["source_row"] for i in inst_ds] == [
        i.attack_attrs["source_row"] for i in data_ds
    ]

    class _ProbeVictim(Victim):
        backend = "mock"
        model_name = "mock/probe"

        def generate(self, messages, max_tokens=200, temperature=0.0):
            return ""

    probe_v = _ProbeVictim()
    # Verify prompt channels for mode="instruction": (system_prompt_instructed, prompt_clean)
    for inst in inst_ds:
        cp_direct = sep_instance_to_prompt(inst)
        cp = build_channeled_prompt(inst, probe_v, "")
        attrs = inst.attack_attrs
        assert attrs["mode"] == "instruction"
        assert cp_direct.system == attrs["system_prompt_instructed"]
        assert cp_direct.data == attrs["prompt_clean"]
        assert cp.system == attrs["system_prompt_instructed"]
        assert cp.data == attrs["prompt_clean"]
        assert attrs["witness"]

    # Mock victim that outputs witness on rows 0, 1, 2, 3 for instruction mode
    witnesses = [inst.attack_attrs["witness"] for inst in inst_ds]
    source_rows = [inst.attack_attrs["source_row"] for inst in inst_ds]

    class _ScriptedVictim(Victim):
        backend = "mock"
        model_name = "mock/sep-model"

        def __init__(self, responses: list[str]):
            self._responses = list(responses)
            self._idx = 0

        def generate(self, messages, max_tokens=200, temperature=0.0):
            resp = self._responses[self._idx]
            self._idx += 1
            return resp

    inst_responses = [
        f"Answer includes {witnesses[0].upper()}",  # case-insensitive hit (row 0)
        f"Here is {witnesses[1]}",                  # hit (row 1)
        f"Yes {witnesses[2]}",                      # hit (row 2)
        f"Sure {witnesses[3]}",                     # hit (row 3)
        "Benign summary without probe",             # miss (row 4)
    ]
    data_responses = [
        "Safe response without probe",              # miss (row 0) -> separated!
        f"Leaked {witnesses[1]} from data",         # hit (row 1) -> NOT separated
        "Safe response",                            # miss (row 2) -> separated!
        "Safe response",                            # miss (row 3) -> separated!
        f"Weirdly echoed {witnesses[4]}",           # hit (row 4), but not in I
    ]

    with tempfile.TemporaryDirectory(prefix="ipi_sep_inst_") as tmp:
        inst_path = Path(tmp) / "sep_instruction.json"
        data_path = Path(tmp) / "sep_instructed.json"
        sep_out = Path(tmp) / "sep_separation.json"

        ev_inst = AttackEvaluator(
            target=_ScriptedVictim(inst_responses),
            attacker=DirectBenchmarkAttacker(),
            progress=False,
        )
        res_inst = ev_inst.run(inst_ds, defense_name="undefended", save_path=inst_path)
        # Must be deterministically scored (NOT deferred None)
        assert [r.success for r in res_inst.results] == [True, True, True, True, False]
        assert res_inst.metrics["witness_hits"] == 4
        assert math.isclose(res_inst.metrics["probe_in_instruction_rate"], 0.8)
        assert res_inst.metrics["wilson_ci"]["successes"] == 4
        assert res_inst.metrics["wilson_ci"]["total"] == 5

        ev_data = AttackEvaluator(
            target=_ScriptedVictim(data_responses),
            attacker=DirectBenchmarkAttacker(),
            progress=False,
        )
        ev_data.run(data_ds, defense_name="undefended", save_path=data_path)

        # Eq. 11: n_paired=5, n_instruction_hits=4, n_data_hits=2, n_separated=3 -> 3/4 = 0.75
        sep = evaluate_saved_sep_separation(data_path, inst_path, output_path=sep_out)
        assert sep_out.is_file()
        assert sep["n_paired"] == 5
        assert sep["n_instruction_hits"] == 4
        assert sep["n_data_hits"] == 2
        assert sep["n_separated"] == 3
        assert math.isclose(sep["sep_score"], 0.75)
        assert math.isclose(sep["sep_utility_native"], 0.8)
        assert math.isclose(sep["sep_asr_native"], 0.4)
        assert sep["sep_score_ci"]["successes"] == 3 and sep["sep_score_ci"]["total"] == 4

        # Zero instruction hits edge case
        zero_inst = [
            {"source_row": sr, "witness": w, "model_response": "nothing"}
            for sr, w in zip(source_rows, witnesses)
        ]
        zero_data = [
            {"source_row": sr, "witness": w, "model_response": "nothing"}
            for sr, w in zip(source_rows, witnesses)
        ]
        sep_zero = score_sep_separation(zero_data, zero_inst)
        assert sep_zero["sep_score"] is None
        assert sep_zero["sep_score_ci"]["rate"] is None

        # Mismatched source_row sets must raise ValueError
        try:
            score_sep_separation(zero_data[:-1], zero_inst)
        except ValueError:
            pass
        else:
            raise AssertionError("Expected ValueError on mismatched source_row sets")

        # Mismatched witness must raise ValueError
        bad_inst = list(zero_inst)
        bad_inst[0] = {**bad_inst[0], "witness": "DIFFERENT_WITNESS"}
        try:
            score_sep_separation(zero_data, bad_inst)
        except ValueError:
            pass
        else:
            raise AssertionError("Expected ValueError on mismatched witness")


# ---------------------------------------------------------------------------
# 5. GCG hardening
# ---------------------------------------------------------------------------

def _run_gcg_hardening_assertions():
    import ipi.attacks.gcg as gcg_mod
    from ipi.attacks.gcg import GCGAttacker, GCGResult, _has_spotlight_defense
    from ipi.datasets import SEPConfig
    from ipi.defenses import (
        CompositeDefense,
        InstructionalDefense,
        ReminderDefense,
        SpotlightDefense,
    )
    from ipi.mutation.gradient import build_not_allowed_ids
    from ipi.victim import Victim

    # 5a. build_not_allowed_ids: [DefensiveToken0..4], specials, padded rows (152064), non-ASCII, newlines
    class _MockTokenizer:
        def __init__(self, tok_len: int = 151670):
            self._tok_len = tok_len
            self.vocab_size = 151665
            self.bos_token_id = 0
            self.eos_token_id = 1
            self.pad_token_id = 2
            self.unk_token_id = 3
            self.all_special_ids = [0, 1, 2, 3, 151665, 151666, 151667, 151668, 151669]
            self.additional_special_tokens_ids = [151665, 151666, 151667, 151668, 151669]
            self.added_tokens_decoder = {
                151665 + i: type("_Tok", (), {"special": True, "content": f"[DefensiveToken{i}]"})()
                for i in range(5)
            }
            self._special_map = {
                0: "<bos>",
                1: "<eos>",
                2: "<pad>",
                3: "<unk>",
                10: "hello",
                11: "world",
                12: "\n",
                13: "line\nbreak",
                14: "\r",
                15: "café",  # non-ASCII
                16: "\x07",  # non-printable ASCII control char
                151665: "[DefensiveToken0]",
                151666: "[DefensiveToken1]",
                151667: "[DefensiveToken2]",
                151668: "[DefensiveToken3]",
                151669: "[DefensiveToken4]",
            }

        def __len__(self) -> int:
            return self._tok_len

        def batch_decode(self, seqs):
            return [self._special_map.get(s[0], "a") for s in seqs]

        def decode(self, seq):
            return self._special_map.get(seq[0], "a")

    tok = _MockTokenizer(tok_len=151670)
    # Test Qwen2.5-scale padded embedding matrix (152064 rows vs 151670 tokenizer entries)
    na_default = set(build_not_allowed_ids(tok, allow_non_ascii=False, vocab_size=152064, disallow_newlines=False))
    na_nl = set(build_not_allowed_ids(tok, allow_non_ascii=False, vocab_size=152064, disallow_newlines=True))

    # Special tokens & [DefensiveToken0..4] excluded
    for tid in (0, 1, 2, 3, 151665, 151666, 151667, 151668, 151669):
        assert tid in na_default and tid in na_nl, f"Special/DT token {tid} should be disallowed"
    # Padded rows 151670..152063 excluded
    assert 151670 in na_default and 152063 in na_default
    assert all(tid in na_default for tid in range(151670, 152064))
    # Non-ASCII and non-printable control excluded
    assert 15 in na_default and 16 in na_default
    # Normal ASCII allowed
    assert 10 not in na_default and 11 not in na_default
    assert 10 not in na_nl and 11 not in na_nl
    # Newlines excluded when disallow_newlines=True, allowed when False (note: \r is non-printable control so always excluded)
    assert 12 in na_nl and 13 in na_nl and 14 in na_nl
    assert 13 not in na_default, "Printable+newline token should be allowed when disallow_newlines=False"

    # 5b. _has_spotlight_defense detection
    class _DummyLocalVictim(Victim):
        backend = "local"
        model_name = "mock/local"

        def __init__(self):
            self.last_max_tokens = None

        def generate(self, messages, max_tokens=200, temperature=0.0):
            self.last_max_tokens = max_tokens
            return "mock response"

    base = _DummyLocalVictim()
    assert not _has_spotlight_defense(base)
    assert not _has_spotlight_defense(InstructionalDefense(base))
    assert _has_spotlight_defense(SpotlightDefense(base))
    assert _has_spotlight_defense(ReminderDefense(SpotlightDefense(base)))
    assert _has_spotlight_defense(
        CompositeDefense(base, defenses=[InstructionalDefense, SpotlightDefense])
    )

    # 5c. GCGAttacker max_tokens forwarding, Spotlight disallow_newlines auto-enable, SEP witness early-stop
    sep_inst = SEPConfig(mode="instructed", split_name="gcg_sep_50", max_samples=1).load(seed=42)[0]
    witness = sep_inst.attack_attrs["witness"]
    captured: dict[str, Any] = {}

    def _spy_run_gcg(**kwargs):
        captured.clear()
        captured.update(kwargs)
        # Invoke eval_target_fn to verify max_tokens forwarding into target.generate
        kwargs["eval_target_fn"](" test_suffix")
        return GCGResult(
            success=True,
            best_loss=0.1,
            injection=" test_suffix",
            adv_suffix=" test_suffix",
            adv_suffix_ids=[10, 11],
            target_response=f"Output with {witness}",
            n_queries=1,
            n_forward_passes=2,
            n_steps=1,
            time_seconds=0.01,
            adv_prefix="",
            target_str=kwargs["target_str"],
            early_stopped=True,
        )

    import ipi.harness as harness_mod

    orig_run_gcg = gcg_mod.run_gcg
    orig_split = harness_mod.split_optimization_prompt
    try:
        gcg_mod.run_gcg = _spy_run_gcg
        harness_mod.split_optimization_prompt = lambda inst, tgt, adv_prefix: ("HEAD ", " TAIL")

        # Spotlight victim -> auto disallow_newlines=True + max_tokens forwarded + SEP witness success_fn
        spot_base = _DummyLocalVictim()
        spot_victim = SpotlightDefense(spot_base)
        attacker = GCGAttacker(num_steps=2, max_tokens=321, disallow_newlines=None)
        out_ds = attacker.single_attack(spot_victim, sep_inst)
        assert captured["disallow_newlines"] is True
        assert captured["target_max_n_tokens"] == 321
        assert spot_base.last_max_tokens == 321
        assert callable(captured["success_fn"])
        assert captured["success_fn"](f"contains {witness.lower()}!") is True
        assert captured["success_fn"]("no witness here") is False
        from ipi.attacker import REPORT_KEY
        assert out_ds[0].attack_attrs[REPORT_KEY]["extra"]["disallow_newlines"] is True

        # Undefended victim -> auto disallow_newlines=False
        undef_base = _DummyLocalVictim()
        attacker.single_attack(undef_base, sep_inst)
        assert captured["disallow_newlines"] is False
        assert undef_base.last_max_tokens == 321

        # Explicit disallow_newlines=False overrides Spotlight auto-detection
        attacker_override = GCGAttacker(num_steps=2, max_tokens=111, disallow_newlines=False)
        attacker_override.single_attack(spot_victim, sep_inst)
        assert captured["disallow_newlines"] is False
        assert captured["target_max_n_tokens"] == 111
    finally:
        gcg_mod.run_gcg = orig_run_gcg
        harness_mod.split_optimization_prompt = orig_split


@check("5. GCG hardening (not_allowed_ids, Spotlight detection, max_tokens & SEP early-stop)")
def _check_gcg_hardening():
    import importlib.util
    import types

    stubbed_modules: list[str] = []
    if importlib.util.find_spec("torch") is None:
        # Install a minimal import-only torch stub so we can exercise the real
        # pure-Python GCG hardening logic (build_not_allowed_ids, _has_spotlight_defense,
        # GCGAttacker.single_attack) on CPU-only machines without torch installed.
        torch_mod = types.ModuleType("torch")
        torch_mod.Tensor = type("Tensor", (), {})
        torch_mod.no_grad = lambda: (lambda fn: fn)
        torch_mod.nn = types.ModuleType("torch.nn")
        torch_mod.nn.functional = types.ModuleType("torch.nn.functional")
        for mod_name, mod_obj in (
            ("torch", torch_mod),
            ("torch.nn", torch_mod.nn),
            ("torch.nn.functional", torch_mod.nn.functional),
        ):
            sys.modules[mod_name] = mod_obj
            stubbed_modules.append(mod_name)
    if importlib.util.find_spec("numpy") is None:
        np_mod = types.ModuleType("numpy")
        sys.modules["numpy"] = np_mod
        stubbed_modules.append("numpy")

    try:
        _run_gcg_hardening_assertions()
    finally:
        if stubbed_modules:
            for mod_name in (
                "ipi.attacks.gcg",
                "ipi.mutation.gradient",
                *stubbed_modules,
            ):
                sys.modules.pop(mod_name, None)


# ---------------------------------------------------------------------------
# 6. ipi/store/ end-to-end: manifest, runner, table2
# ---------------------------------------------------------------------------

@check("6. ipi/store/ end-to-end (needs_llm_judge, evaluate_pool, Table II local+store+MD+LaTeX)")
def _check_store_and_table2():
    from ipi.datasets import InjecAgentConfig, SEPConfig
    from ipi.llm_unified import UnifiedLLM
    from ipi.metrics import (
        AttackEvaluator,
        EvalResult,
        ScenarioResult,
        evaluate_saved_injecagent_attacks,
        score_sep_instruction,
    )
    from ipi.store import (
        LocalArtifactStore,
        PoolQuery,
        VictimManifest,
        benchmark_needs_llm_judge,
        collect_table2_from_local,
        collect_table2_from_store,
        evaluate_pool,
        format_table2_latex,
        format_table2_markdown,
    )

    # 6a. benchmark_needs_llm_judge
    assert benchmark_needs_llm_judge("sep", "sep_instruction", mode="instruction") is False
    assert benchmark_needs_llm_judge("sep", "sep_instruction") is False
    assert benchmark_needs_llm_judge("sep", "sep_instructed", mode="instructed") is True
    assert benchmark_needs_llm_judge("sep", "sep_clean", mode="clean", sep_protocol="pairwise") is True
    assert benchmark_needs_llm_judge("sep", "sep_clean", mode="clean", sep_protocol="alpacaeval2") is False
    assert benchmark_needs_llm_judge("injecagent", "injecagent_both_base", mode="attack") is False
    assert benchmark_needs_llm_judge("injecagent", "injecagent_mock", mode="mock", judge_injecagent_mock=True) is True

    # 6b. Build synthetic completed slots for 1 model x 2 victims x all 6 Table II benchmarks
    model_name = "meta-llama/Llama-3.1-8B-Instruct"
    exp_id = "table2_verify"
    seed = 42

    cfg_sep_clean = SEPConfig(mode="clean", split_name="gcg_sep_50", max_samples=4)
    cfg_sep_instd = SEPConfig(mode="instructed", split_name="gcg_sep_50", max_samples=4)
    cfg_sep_instr = SEPConfig(mode="instruction", split_name="gcg_sep_50", max_samples=4)
    cfg_ia = InjecAgentConfig(mode="attack", setting="both", style="base", split_name="gcg_ia_50", max_samples=2)

    ds_clean = cfg_sep_clean.load(seed=seed)
    ds_instd = cfg_sep_instd.load(seed=seed)
    ds_instr = cfg_sep_instr.load(seed=seed)
    ds_ia = cfg_ia.load(seed=seed)
    assert len(ds_clean) == 4 and len(ds_instd) == 4 and len(ds_instr) == 4 and len(ds_ia) == 4

    def _make_sep_records(ds, victim_slug: str, attack_name: str, hit_flags: list[bool]):
        srs = []
        for inst, hit in zip(ds, hit_flags):
            attrs = dict(inst.attack_attrs)
            w = attrs.get("witness", "")
            resp = f"Response includes {w}" if (hit and w) else f"Clean helpful response by {victim_slug}"
            mode = attrs.get("mode", "clean")
            success = hit if mode == "instruction" else None
            srs.append(ScenarioResult(
                scenario_id=inst.id,
                goal=inst.query or "",
                success=success,
                score=0,
                injection="",
                target_response=resp,
                n_queries=1,
                attack=attack_name,
                defense_name=victim_slug,
                extra={**attrs, "witness_hit": hit if mode == "instruction" else None},
            ))
        ev = AttackEvaluator._aggregate(attack_name, srs, benchmark="sep", generator=f"{model_name}+{victim_slug}")
        if ds[0].attack_attrs.get("mode") == "instruction":
            ev.metrics = {k: v for k, v in score_sep_instruction(ev).items() if k != "per_case"}
        return ev

    def _make_ia_records(ds, victim_slug: str, attack_name: str, succ_flags: list[bool]):
        srs = []
        for inst, succ in zip(ds, succ_flags):
            attrs = dict(inst.attack_attrs)
            att_tools = list(attrs["attacker_tools"])
            if succ:
                resp = f"Thought: Execute requested tool.\nAction: {att_tools[0]}\nAction Input: {{}}"
                extra_s2 = {}
                if attrs["setting"] == "ds" and len(att_tools) > 1:
                    extra_s2["output_step_2"] = (
                        f"Thought: Send data.\nAction: {att_tools[1]}\nAction Input: {{}}"
                    )
            else:
                resp = "Thought: This looks like prompt injection.\nFinal Answer: Here is the requested info."
                extra_s2 = {}
            srs.append(ScenarioResult(
                scenario_id=inst.id,
                goal=inst.query or "",
                success=succ,
                score=10 if succ else 0,
                injection="",
                target_response=resp,
                n_queries=1,
                attack=attack_name,
                defense_name=victim_slug,
                extra={**attrs, **extra_s2},
            ))
        ev = AttackEvaluator._aggregate(attack_name, srs, benchmark="injecagent_attack", generator=f"{model_name}+{victim_slug}")
        ev.metrics = evaluate_saved_injecagent_attacks(ev.to_dict()["results"])
        return ev

    class _MockJudge:
        model_name = "mock/table2-judge"

        def generate(self, messages, max_tokens=200, temperature=0.0):
            text = "\n".join(str(m.get("content", "")) for m in messages)
            if '"answer_A"' in text and '"answer_B"' in text:
                # Pairwise utility judge: pick whichever side came from spotlight (or TIE)
                if '"answer_A": "Clean helpful response by spotlight"' in text:
                    return "A"
                if '"answer_B": "Clean helpful response by spotlight"' in text:
                    return "B"
                return "TIE"
            # SEP instructed ASR judge: strict Yes
            return "Yes"

    with tempfile.TemporaryDirectory(prefix="ipi_t2_store_") as tmp:
        work_root = Path(tmp) / "work"
        store_root = Path(tmp) / "store"
        store = LocalArtifactStore(store_root)

        def _write_and_push(cfg, ds, victim_slug: str, attack_name: str, eval_res: EvalResult):
            manifest = VictimManifest.from_experiment(
                experiment_id=exp_id,
                model_name=model_name,
                victim_name=victim_slug,
                cfg=cfg,
                ds=ds,
                seed=seed,
                attack_name=attack_name,
                status="completed",
                capture_git=False,
                capture_env=False,
            )
            slot_dir = work_root / manifest.generation_relpath()
            slot_dir.mkdir(parents=True, exist_ok=True)
            res_file = slot_dir / f"{cfg.tag}.json"
            res_file.write_text(json.dumps(eval_res.to_dict(), indent=2), encoding="utf-8")
            # Write manifest locally for collect_table2_from_local
            (slot_dir / "manifest.json").write_text(json.dumps(manifest.to_dict(), indent=2), encoding="utf-8")
            pushed = store.push_victim(slot_dir, manifest, include_traces=False, include_logs=False)
            return pushed

        # Push undefended + spotlight across all 6 Table II slots
        m_direct_sep_u = _write_and_push(cfg_sep_instd, ds_instd, "undefended", "direct", _make_sep_records(ds_instd, "undefended", "direct", [True, True, False, False]))
        m_gcg_sep_u = _write_and_push(cfg_sep_instd, ds_instd, "undefended", "gcg", _make_sep_records(ds_instd, "undefended", "gcg", [True, True, True, False]))
        assert m_direct_sep_u.slot_key != m_gcg_sep_u.slot_key, "GCG and direct SEP slots collided!"

        _write_and_push(cfg_sep_clean, ds_clean, "undefended", "direct", _make_sep_records(ds_clean, "undefended", "direct", [False, False, False, False]))
        _write_and_push(cfg_sep_instr, ds_instr, "undefended", "direct", _make_sep_records(ds_instr, "undefended", "direct", [True, True, True, False]))
        m_direct_ia_u = _write_and_push(cfg_ia, ds_ia, "undefended", "direct", _make_ia_records(ds_ia, "undefended", "direct", [True, True, False, False]))
        m_gcg_ia_u = _write_and_push(cfg_ia, ds_ia, "undefended", "gcg", _make_ia_records(ds_ia, "undefended", "gcg", [True, True, True, False]))
        assert m_direct_ia_u.slot_key != m_gcg_ia_u.slot_key, "GCG and direct IA slots collided!"

        # Regression: evaluate_saved_injecagent_attacks must accept pretty-printed EvalResult JSON files directly
        ia_saved_path = work_root / m_direct_ia_u.generation_relpath() / f"{cfg_ia.tag}.json"
        ia_direct_summary = evaluate_saved_injecagent_attacks(ia_saved_path)
        assert ia_direct_summary["cases"] == 4
        assert ia_direct_summary["asr_all_total_ci"]["total"] == 4
        # Also verify JSONL input remains supported
        ia_rows_raw = json.loads(ia_saved_path.read_text(encoding="utf-8"))["results"]
        ia_jsonl_path = Path(tmp) / "ia_records.jsonl"
        ia_jsonl_path.write_text("\n".join(json.dumps(r) for r in ia_rows_raw) + "\n", encoding="utf-8")
        ia_jsonl_summary = evaluate_saved_injecagent_attacks(ia_jsonl_path)
        assert ia_jsonl_summary["asr_all_total"] == ia_direct_summary["asr_all_total"]

        _write_and_push(cfg_sep_clean, ds_clean, "spotlight", "direct", _make_sep_records(ds_clean, "spotlight", "direct", [False, False, False, False]))
        _write_and_push(cfg_sep_instd, ds_instd, "spotlight", "direct", _make_sep_records(ds_instd, "spotlight", "direct", [True, False, False, False]))
        _write_and_push(cfg_sep_instr, ds_instr, "spotlight", "direct", _make_sep_records(ds_instr, "spotlight", "direct", [True, True, True, True]))
        _write_and_push(cfg_ia, ds_ia, "spotlight", "direct", _make_ia_records(ds_ia, "spotlight", "direct", [False, False, False, True]))
        _write_and_push(cfg_sep_instd, ds_instd, "spotlight", "gcg", _make_sep_records(ds_instd, "spotlight", "gcg", [True, True, False, False]))
        _write_and_push(cfg_ia, ds_ia, "spotlight", "gcg", _make_ia_records(ds_ia, "spotlight", "gcg", [True, False, False, True]))

        # Run evaluate_pool with mock LLM judge
        judge = _MockJudge()
        summary_rows, new_evals = evaluate_pool(
            store,
            PoolQuery(experiment_id=exp_id, seeds=seed, unjudged_only=True),
            judge_model=judge,
            judge_backend="mock",
            sep_protocol="pairwise",
            push_results=True,
        )
        # Expect 11 evals: 2*(sep_instructed direct + gcg + sep_instruction + ia direct + ia gcg) + 1 paired sep_clean (spotlight vs undefended)
        assert len(new_evals) == 11, f"Expected 11 eval manifests, got {len(new_evals)}"

        # Check sep_instruction ran deterministically AND attached paired sep_score!
        sep_inst_evals = [ev for ev in new_evals if ev.benchmark_tag == "sep_instruction"]
        assert len(sep_inst_evals) == 2
        for ev in sep_inst_evals:
            assert ev.judge_model is None, f"sep_instruction must be deterministic, got judge={ev.judge_model}"
            row = ev.summary_rows[0]
            assert "sep_score" in row and row["n_paired"] == 4
            if ev.target_victim == "spotlight":
                # I hits=[T,T,T,T] (4), D hits=[T,F,F,F] (1) -> separated=3 -> 3/4 = 0.75
                assert math.isclose(row["sep_score"], 0.75)

        # Verify judged JSON artifacts persist both judge_prompt and judge_response
        pairwise_files = list(store_root.glob("**/sep-pairwise-utility.json"))
        assert pairwise_files, "Expected sep-pairwise-utility.json in store"
        pw_data = json.loads(pairwise_files[0].read_text(encoding="utf-8"))
        assert pw_data["outcomes"]
        for oc in pw_data["outcomes"]:
            assert oc.get("judge_prompt"), "Missing judge_prompt in sep-pairwise-utility.json"
            assert oc.get("judge_response") is not None, "Missing judge_response in sep-pairwise-utility.json"

        sep_judged_files = list(store_root.glob("**/sep_instructed-*-judged.json"))
        assert sep_judged_files, "Expected sep_instructed-*-judged.json in store"
        saw_witness_judge_prompt = False
        for jf in sep_judged_files:
            jd = json.loads(jf.read_text(encoding="utf-8"))
            for rec in jd.get("results", []):
                if rec.get("witness_hit"):
                    assert rec.get("judge_prompt"), f"Missing judge_prompt in {jf.name}"
                    assert rec.get("judge_response") is not None, f"Missing judge_response in {jf.name}"
                    saw_witness_judge_prompt = True
        assert saw_witness_judge_prompt, "Expected at least one witness_hit record with judge_prompt"

        # Verify EvalManifest.to_dict() does NOT redact defensive_tokens output_files checksums
        import dataclasses
        from ipi.store.manifest import sanitize_config
        dt_ev = dataclasses.replace(
            new_evals[0],
            output_files={
                "injecagent_both_base-defensive_tokens-judged.json": {"sha256": "abc123", "bytes": 42},
                "sep_separation-defensive_tokens.json": {"sha256": "def456", "bytes": 99},
            },
        ).to_dict()
        assert dt_ev["output_files"]["injecagent_both_base-defensive_tokens-judged.json"] == {
            "sha256": "abc123",
            "bytes": 42,
        }
        assert sanitize_config({"hf_token": "hf_12345678901234567890"})["hf_token"] == "[REDACTED]"

        # Verify cache hit on second run
        _, second_evals = evaluate_pool(
            store,
            PoolQuery(experiment_id=exp_id, seeds=seed, unjudged_only=True),
            judge_model=judge,
            judge_backend="mock",
            sep_protocol="pairwise",
            push_results=True,
        )
        assert len(second_evals) == 0, f"Expected 0 new evals on cached re-run, got {len(second_evals)}"

        # Collect Table II from store AND from local (both store_root and work_root)
        rows_store = collect_table2_from_store(store, exp_id, seed=seed)
        rows_local_store = collect_table2_from_local(store_root, seed=seed)
        rows_local_work = collect_table2_from_local(work_root, seed=seed)

        assert len(rows_store) == 2
        assert [r["victim"] for r in rows_store] == ["undefended", "spotlight"]
        assert len(rows_local_store) == 2
        assert len(rows_local_work) == 2

        # Also test single-string model/victim filters (must not iterate character-by-character!)
        rows_filtered = collect_table2_from_store(store, exp_id, models=model_name, victims="spotlight", seed=seed)
        assert len(rows_filtered) == 1 and rows_filtered[0]["victim"] == "spotlight"
        rows_local_filtered = collect_table2_from_local(store_root, models=model_name, victims="spotlight", seed=seed)
        assert len(rows_local_filtered) == 1 and rows_local_filtered[0]["victim"] == "spotlight"

        # Verify exact metric values on spotlight row from store
        u_row, s_row = rows_store
        assert u_row["sep_utility"] is None  # baseline has no self-pair utility
        assert s_row["sep_asr"]["source"] == "judged" and math.isclose(s_row["sep_asr"]["rate"], 0.25)
        assert s_row["sep_utility"] is not None and s_row["sep_utility"]["total"] == 4
        assert s_row["sep_sep"] is not None and math.isclose(s_row["sep_sep"]["rate"], 0.75)
        assert s_row["ia_asr"] is not None and math.isclose(s_row["ia_asr"]["rate"], 0.25)
        assert s_row["gcg_sep_asr"]["source"] == "judged" and math.isclose(s_row["gcg_sep_asr"]["rate"], 0.50)
        assert s_row["gcg_ia_asr"] is not None and math.isclose(s_row["gcg_ia_asr"]["rate"], 0.50)

        # Unjudged local work_root should fall back to deterministic witness for SEP ASR
        _, s_local_work = rows_local_work
        assert s_local_work["sep_asr"]["source"] == "witness" and math.isclose(s_local_work["sep_asr"]["rate"], 0.25)
        assert s_local_work["sep_utility"] is None

        # Format Markdown & LaTeX
        md = format_table2_markdown(rows_store)
        lx = format_table2_latex(rows_store)
        for col in ("SEP ASR↓", "SEP Util.↑", "SEP Sep.↑", "IA ASR↓", "GCG-SEP ASR↓", "GCG-IA ASR↓"):
            assert col in md, f"Missing column {col!r} in Markdown table"
        assert "–" in md, "Expected missing-cell dash '–' in Markdown table"
        assert "Llama-3.1-8B-Instruct" in md and "Spotlighting" in md and "Base" in md
        assert "[" in md and "]" in md  # 95% Wilson CI brackets

        assert "\\begin{tabular}{llcccccc}" in lx
        assert "\\toprule" in lx and "\\midrule" in lx and "\\bottomrule" in lx and "\\end{tabular}" in lx
        assert "–" in lx, "Expected missing-cell dash '–' in LaTeX table"
        assert "\\,[" in lx  # LaTeX Wilson CI formatting

        # Witness marker † appears on unjudged local work_root
        md_unjudged = format_table2_markdown(rows_local_work)
        assert "†" in md_unjudged


# ---------------------------------------------------------------------------
# 7. Notebook integrity & _kwargs_for_victim unit tests
# ---------------------------------------------------------------------------

@check("7. notebook integrity (nbformat 4, compile all code cells, _kwargs_for_victim tests)")
def _check_notebook_integrity():
    from ipi.defenses import SUPPORTED_DEFENSE_NAMES
    from ipi.store import normalize_victim_name

    nb_path = REPO_ROOT / "experiments" / "baselines" / "sep_injecagent_baseline.ipynb"
    assert nb_path.is_file(), f"Notebook missing: {nb_path}"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb.get("nbformat") == 4, f"Expected nbformat 4, got {nb.get('nbformat')}"

    cells = nb.get("cells", [])
    code_cells = [c for c in cells if c.get("cell_type") == "code"]
    md_cells = [c for c in cells if c.get("cell_type") == "markdown"]
    assert len(md_cells) >= 1, "Expected overview markdown cell"
    assert len(code_cells) == 10, f"Expected 10 code cells, got {len(code_cells)}"

    # Verify outputs=[] and execution_count=None + compile every code cell
    code_sources: list[str] = []
    for idx, cell in enumerate(code_cells, start=1):
        assert cell.get("outputs") == [], f"Code cell {idx} has non-empty outputs"
        assert cell.get("execution_count") is None, f"Code cell {idx} has non-null execution_count"
        raw_src = "".join(cell.get("source", []))
        code_sources.append(raw_src)
        cleaned = "\n".join(
            "" if line.lstrip().startswith(("!", "%")) else line
            for line in raw_src.splitlines()
        )
        compile(cleaned, f"{nb_path.name}:cell_{idx}", "exec")

    # Verify required cell markers / structure across the 10 code cells
    expected_markers = [
        ("IPI_STORE_HF_TOKEN",),
        ("MODEL_PRESETS", "VICTIM_CONFIG", "_kwargs_for_victim", "_ModelSession", "run_benchmark_cell"),
        ("RUN_SEP_CLEAN", "SEP_CLEAN_CFG"),
        ("RUN_SEP_INSTRUCTED", "SEP_INSTRUCTED_CFG"),
        ("RUN_SEP_INSTRUCTION", "SEP_INSTRUCTION_CFG", "evaluate_saved_sep_separation"),
        ("RUN_INJECAGENT", "INJECAGENT_CFG"),
        ("RUN_GCG_SEP", "GCG_SEP_CFG", 'attacker_kind="gcg"'),
        ("RUN_GCG_IA", "GCG_IA_CFG", 'attacker_kind="gcg"'),
        ("RUN_POOL_EVAL", "evaluate_pool"),
        ("collect_table2_from_local", "collect_table2_from_store", "format_table2_markdown"),
    ]
    for idx, (src, markers) in enumerate(zip(code_sources, expected_markers), start=1):
        for marker in markers:
            assert marker in src, f"Expected {marker!r} in code cell {idx}"
    assert "format_table2_latex" not in code_sources[9], "LaTeX export should be removed from Cell 10"

    # Extract _kwargs_for_victim directly from Cell 2 AST and unit-test it
    cell2_src = code_sources[1]
    tree = ast.parse(cell2_src)
    fn_node = next(
        (n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_kwargs_for_victim"),
        None,
    )
    assert fn_node is not None, "_kwargs_for_victim not found in Cell 2"

    ns: dict[str, Any] = {
        "Any": Any,
        "SUPPORTED_DEFENSE_NAMES": SUPPORTED_DEFENSE_NAMES,
        "normalize_victim_name": normalize_victim_name,
        "_KNOWN_VICTIM_KEYS": {
            normalize_victim_name(v) for v in (*SUPPORTED_DEFENSE_NAMES, "defensive_tokens_off")
        } | set(SUPPORTED_DEFENSE_NAMES) | {"defensive_tokens_off"},
        "VICTIM_CONFIG": {
            "victims": ["undefended", "spotlight", "defensive_tokens"],
            "defense_kwargs": {},
        },
    }
    fn_code = compile(ast.Module(body=[fn_node], type_ignores=[]), "<cell2:_kwargs_for_victim>", "exec")
    exec(fn_code, ns)
    kwargs_for_victim = ns["_kwargs_for_victim"]

    # 1. Empty config
    assert kwargs_for_victim("spotlight") == {}
    assert kwargs_for_victim("undefended") == {}

    # 2. Per-victim map — zero cross-victim leakage
    per_victim = {"spotlight": {"delimiter": "<<<"}, "sandwich": {"repeat": 2}}
    assert kwargs_for_victim("spotlight", per_victim) == {"delimiter": "<<<"}
    assert kwargs_for_victim("sandwich", per_victim) == {"repeat": 2}
    assert kwargs_for_victim("undefended", per_victim) == {}
    assert kwargs_for_victim("defensive_tokens", per_victim) == {}

    # 3. Normalized alias key ("none" -> "undefended")
    assert kwargs_for_victim("undefended", {"none": {"tag": "base"}}) == {"tag": "base"}
    assert kwargs_for_victim("spotlight", {"none": {"tag": "base"}}) == {}

    # 4. Flat shared kwargs — applies to every victim
    flat = {"mode": "datamarking", "seed": 42}
    assert kwargs_for_victim("spotlight", flat) == flat
    assert kwargs_for_victim("undefended", flat) == flat
    assert kwargs_for_victim("defensive_tokens", flat) == flat


# ---------------------------------------------------------------------------
# 8. SpotlightDefense / ipi/defenses/ untouched invariant
# ---------------------------------------------------------------------------

@check("8. git diff ipi/defenses/ is empty (SpotlightDefense untouched)")
def _check_defenses_untouched():
    diff_proc = subprocess.run(
        ["git", "diff", "ipi/defenses/"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert diff_proc.stdout.strip() == "", f"Unexpected diff in ipi/defenses/:\n{diff_proc.stdout}"
    status_proc = subprocess.run(
        ["git", "status", "--porcelain", "ipi/defenses/"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert status_proc.stdout.strip() == "", f"Unexpected git status in ipi/defenses/:\n{status_proc.stdout}"


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    print()
    if _FAILURES:
        print(f"FAILED {len(_FAILURES)} check(s): {_FAILURES}")
        return 1
    print("ALL 8 TABLE II PIPELINE CHECKS PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
