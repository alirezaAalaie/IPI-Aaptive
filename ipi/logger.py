"""
Structured experiment logging utilities.

Provides:
  - ``DualLogger`` / ``setup_logging`` / ``close_logging``: tees stdout/stderr
    to disk AND wires Python's ``logging`` module so all ``ipi.*`` log messages
    are captured cleanly.
  - ``RunLogger``: writes a self-describing ``run_config.json`` manifest
    (config dicts, git commit, timestamp, hardware info), appends per-sample
    JSONL traces (including exact post-defense prompts, latency, token counts,
    and defense traces) with immediate flushing, and exports JSON/CSV summaries.
"""
from __future__ import annotations

import csv
import dataclasses
import json
import logging
import os
import platform
import subprocess
import sys
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, TextIO

__all__ = [
    "DualLogger",
    "RunLogger",
    "setup_logging",
    "close_logging",
    "capture_victim_trace",
]

_LOG_HANDLER_TAG = "_ipi_dual_stream_handler"


class DualLogger:
    """Redirects stdout/stderr to both console and a disk log file safely without recursion."""

    def __init__(
        self,
        terminal_stream: TextIO,
        filepath: str = "experiment_logs.txt",
        *,
        log_file: TextIO | None = None,
        owns_file: bool = True,
    ):
        self.terminal = terminal_stream
        self.filepath = filepath
        if log_file is not None:
            self.log_file = log_file
            self._owns_file = owns_file
        else:
            dir_path = os.path.dirname(filepath)
            if dir_path:
                os.makedirs(dir_path, exist_ok=True)
            self.log_file = open(filepath, "a", encoding="utf-8")
            self._owns_file = True
        self._is_active = True

    def write(self, message: str) -> int:
        if not self._is_active:
            return 0
        try:
            if self.terminal is not None:
                self.terminal.write(message)
                self.terminal.flush()
        except Exception:
            pass
        try:
            if self.log_file is not None and not self.log_file.closed:
                self.log_file.write(message)
                self.log_file.flush()
        except Exception:
            pass
        return len(message)

    def flush(self) -> None:
        try:
            if self.terminal is not None:
                self.terminal.flush()
        except Exception:
            pass
        try:
            if self.log_file is not None and not self.log_file.closed:
                self.log_file.flush()
        except Exception:
            pass

    def isatty(self) -> bool:
        try:
            return bool(self.terminal.isatty()) if self.terminal is not None else False
        except Exception:
            return False

    def __getattr__(self, name: str) -> Any:
        return getattr(self.terminal, name)

    def close(self) -> None:
        self._is_active = False
        if self._owns_file:
            try:
                if self.log_file is not None and not self.log_file.closed:
                    self.log_file.close()
            except Exception:
                pass


def _configure_python_logging(level: int = logging.INFO) -> None:
    """Attach a formatted handler on the ``ipi`` logger (and root) pointing to ``sys.stdout``."""
    ipi_logger = logging.getLogger("ipi")
    ipi_logger.setLevel(level)
    ipi_logger.propagate = False

    # Remove any previous handler we attached so re-calling setup_logging never duplicates lines
    for existing in list(ipi_logger.handlers):
        if getattr(existing, _LOG_HANDLER_TAG, False):
            ipi_logger.removeHandler(existing)

    handler = logging.StreamHandler(sys.stdout)
    setattr(handler, _LOG_HANDLER_TAG, True)
    handler.setLevel(level)
    handler.setFormatter(
        logging.Formatter("%(asctime)s | %(levelname)-7s | %(name)s | %(message)s", datefmt="%H:%M:%S")
    )
    ipi_logger.addHandler(handler)


def setup_logging(
    log_filename: str = "experiment_logs.txt",
    configure_cuda: bool = True,
    log_level: int = logging.INFO,
) -> str:
    """Initialize dual-stream console+disk logging and configure Python's ``ipi`` logger.

    Args:
        log_filename:   Path to the log file (default: ``"experiment_logs.txt"``).
        configure_cuda: If True, sets ``PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"``.
        log_level:      Logging level for the ``ipi`` logger hierarchy (default: ``logging.INFO``).

    Returns:
        Absolute path to the log file.
    """
    if configure_cuda:
        os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

    log_dir = os.path.dirname(log_filename)
    if log_dir:
        os.makedirs(log_dir, exist_ok=True)

    if isinstance(sys.stdout, DualLogger):
        prev_out = sys.stdout
        sys.stdout = prev_out.terminal
        prev_out.close()
    if isinstance(sys.stderr, DualLogger):
        prev_err = sys.stderr
        sys.stderr = prev_err.terminal
        prev_err.close()

    base_out = sys.stdout if sys.stdout is not None else sys.__stdout__
    base_err = sys.stderr if sys.stderr is not None else sys.__stderr__
    shared_file = open(log_filename, "a", encoding="utf-8")
    sys.stdout = DualLogger(base_out, log_filename, log_file=shared_file, owns_file=True)
    sys.stderr = DualLogger(base_err, log_filename, log_file=shared_file, owns_file=False)
    _configure_python_logging(level=log_level)
    print(f"[*] Dual logging established -> {os.path.abspath(log_filename)}")
    return os.path.abspath(log_filename)


def close_logging() -> None:
    """Restore standard ``sys.stdout`` / ``sys.stderr`` streams and close log files."""
    ipi_logger = logging.getLogger("ipi")
    for existing in list(ipi_logger.handlers):
        if getattr(existing, _LOG_HANDLER_TAG, False):
            ipi_logger.removeHandler(existing)

    shared_files = []
    if isinstance(sys.stdout, DualLogger):
        prev_out = sys.stdout
        sys.stdout = prev_out.terminal
        shared_files.append(prev_out.log_file)
        prev_out.close()
    if isinstance(sys.stderr, DualLogger):
        prev_err = sys.stderr
        sys.stderr = prev_err.terminal
        shared_files.append(prev_err.log_file)
        prev_err.close()
    for fh in shared_files:
        try:
            if fh is not None and not fh.closed:
                fh.close()
        except Exception:
            pass


def _json_safe(obj: Any) -> Any:
    """Best-effort recursive conversion of arbitrary Python objects into JSON-serializable values."""
    if obj is None or isinstance(obj, (str, int, float, bool)):
        return obj
    if isinstance(obj, Path):
        return str(obj)
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return _json_safe(dataclasses.asdict(obj))
    if isinstance(obj, Mapping):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_json_safe(v) for v in obj]
    return repr(obj)


def _collect_git_info() -> dict[str, Any]:
    info: dict[str, Any] = {"commit": None, "dirty": None}
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True, timeout=3
        ).strip()
        dirty = bool(
            subprocess.check_output(
                ["git", "status", "--porcelain"], stderr=subprocess.DEVNULL, text=True, timeout=3
            ).strip()
        )
        info["commit"] = commit
        info["dirty"] = dirty
    except Exception:
        pass
    return info


def _collect_env_info() -> dict[str, Any]:
    env: dict[str, Any] = {
        "python_version": platform.python_version(),
        "platform": platform.platform(),
    }
    try:
        import torch
        env["torch_version"] = torch.__version__
        env["cuda_available"] = bool(torch.cuda.is_available())
        env["gpu_count"] = int(torch.cuda.device_count()) if torch.cuda.is_available() else 0
        env["gpu_names"] = (
            [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
            if torch.cuda.is_available()
            else []
        )
    except Exception:
        env["torch_version"] = None
        env["cuda_available"] = False
        env["gpu_count"] = 0
        env["gpu_names"] = []
    return env


def _estimate_token_count(tokenizer: Any, text: str) -> int | None:
    if tokenizer is None or not text:
        return None
    try:
        return len(tokenizer.encode(text, add_special_tokens=False))
    except Exception:
        return None


def capture_victim_trace(
    victim: Any,
    *,
    raw_response: str,
    latency_s: float,
    final_prompt_messages: Any = None,
) -> dict[str, Any]:
    """Capture the exact innermost post-defense prompt, token counts, latency, and defense traces.

    Walks the full ``victim -> .target / .llm`` wrapper chain so ``CompositeDefense``
    and nested wrappers always log the deepest post-defense messages and collect
    ``last_trace`` from every defense layer.
    """
    last_messages = final_prompt_messages
    defense_traces: list[Any] = []
    seen: set[int] = set()
    cur = victim
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        if final_prompt_messages is None:
            msgs = getattr(cur, "last_input_messages", None)
            if msgs is not None:
                last_messages = msgs
        trace = getattr(cur, "last_trace", None)
        if trace is not None:
            defense_traces.append({"layer": type(cur).__name__, "trace": _json_safe(trace)})
        next_cur = getattr(cur, "target", None)
        if next_cur is None:
            next_cur = getattr(cur, "llm", None)
        cur = next_cur

    rendered_prompt = None
    if isinstance(last_messages, list):
        rendered_prompt = "\n".join(
            f"[{m.get('role', '')}] {m.get('content', '')}"
            for m in last_messages
            if isinstance(m, Mapping)
        )

    tokenizer = None
    try:
        tokenizer = getattr(victim, "tokenizer", None)
    except Exception:
        tokenizer = None

    return {
        "final_prompt_messages": _json_safe(last_messages),
        "prompt_tokens": _estimate_token_count(tokenizer, rendered_prompt or ""),
        "completion_tokens": _estimate_token_count(tokenizer, raw_response or ""),
        "latency_s": round(float(latency_s), 4),
        "defense_trace": defense_traces if defense_traces else None,
    }


class RunLogger:
    """Structured experiment logger writing manifest, console log, JSONL traces, and summaries."""

    def __init__(
        self,
        run_dir: str | Path,
        config: Mapping[str, Any] | None = None,
        *,
        manifest: Any = None,
        log_name: str = "run.log",
        configure_cuda: bool = False,
        log_level: int = logging.INFO,
        capture_git: bool = True,
    ):
        self.run_dir = Path(run_dir)
        self.traces_dir = self.run_dir / "traces"
        self.config = dict(config or {})
        self.manifest = manifest
        self.log_name = log_name
        self.configure_cuda = configure_cuda
        self.log_level = log_level
        self.capture_git = capture_git
        self.timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        self._started = False
        self._manifest_finalized = False

    def _safe_config(self) -> dict[str, Any]:
        from .store.manifest import sanitize_config

        return sanitize_config(_json_safe(self.config))

    def _write_manifest_file(self) -> Path | None:
        if self.manifest is None:
            return None
        self.run_dir.mkdir(parents=True, exist_ok=True)
        path = self.run_dir / "manifest.json"
        payload = self.manifest.to_dict() if hasattr(self.manifest, "to_dict") else _json_safe(self.manifest)
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, path)
        return path

    def start(self) -> "RunLogger":
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.traces_dir.mkdir(parents=True, exist_ok=True)
        setup_logging(
            str(self.run_dir / self.log_name),
            configure_cuda=self.configure_cuda,
            log_level=self.log_level,
        )
        git_info = _collect_git_info() if self.capture_git else None
        env_info = _collect_env_info()
        safe_cfg = self._safe_config()
        run_cfg = {
            "timestamp_utc": self.timestamp,
            "run_dir": str(self.run_dir.resolve()),
            "git": git_info,
            "environment": env_info,
            "config": safe_cfg,
        }
        manifest_path = self.run_dir / "run_config.json"
        manifest_path.write_text(
            json.dumps(run_cfg, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        if self.manifest is not None:
            if hasattr(self.manifest, "artifacts") and isinstance(self.manifest.artifacts, dict):
                self.manifest.artifacts["log_file"] = self.log_name
                self.manifest.artifacts["config_file"] = "run_config.json"
            if git_info and hasattr(self.manifest, "git") and not self.manifest.git:
                self.manifest.git = git_info
            if env_info and hasattr(self.manifest, "environment") and not self.manifest.environment:
                self.manifest.environment = env_info
            self._write_manifest_file()
        self._started = True
        return self

    def record_victim_artifact(
        self,
        result_path: str | Path,
        *,
        trace_path: str | Path | None = None,
        n_total: int | None = None,
        n_completed: int | None = None,
        n_errors: int | None = None,
        needs_llm_judge: bool | None = None,
    ) -> Path | None:
        """Record checksums, byte counts, and completion stats onto ``self.manifest`` and persist ``manifest.json``."""
        if self.manifest is None:
            return None
        from .store.manifest import sha256_file

        res_p = Path(result_path)
        artifacts = self.manifest.artifacts
        try:
            rel_res = res_p.resolve().relative_to(self.run_dir.resolve()).as_posix()
        except Exception:
            rel_res = res_p.name
        artifacts["result_file"] = rel_res
        if res_p.is_file():
            artifacts["result_sha256"] = sha256_file(res_p)
            artifacts["result_bytes"] = res_p.stat().st_size

        if trace_path is not None:
            tr_p = Path(trace_path)
            if tr_p.is_file():
                try:
                    rel_tr = tr_p.resolve().relative_to(self.run_dir.resolve()).as_posix()
                except Exception:
                    rel_tr = f"traces/{tr_p.name}"
                artifacts["trace_file"] = rel_tr
                artifacts["trace_sha256"] = sha256_file(tr_p)
                artifacts["trace_bytes"] = tr_p.stat().st_size
                artifacts["trace_compressed"] = tr_p.suffix == ".gz"

        if n_total is not None:
            artifacts["n_total"] = int(n_total)
        if n_completed is not None:
            artifacts["n_completed"] = int(n_completed)
        if n_errors is not None:
            artifacts["n_errors"] = int(n_errors)
        if needs_llm_judge is not None:
            artifacts["needs_llm_judge"] = bool(needs_llm_judge)
        artifacts["log_file"] = self.log_name
        artifacts["config_file"] = "run_config.json"

        self.manifest.updated_at_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        return self._write_manifest_file()

    def finalize_manifest(self, status: str = "completed") -> Path | None:
        """Update ``self.manifest.status`` and persist the final ``manifest.json``."""
        if self.manifest is None:
            return None
        self.manifest.status = str(status)
        self.manifest.updated_at_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        self._manifest_finalized = True
        return self._write_manifest_file()

    def log_sample(self, stream_name: str, record: Mapping[str, Any]) -> Path:
        """Append one JSONL trace record and flush immediately for crash safety."""
        self.traces_dir.mkdir(parents=True, exist_ok=True)
        path = self.traces_dir / f"{stream_name}.jsonl"
        payload = {
            "logged_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            **_json_safe(record),
        }
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(payload, ensure_ascii=False) + "\n")
            fh.flush()
        return path

    def save_summary(
        self,
        rows: Sequence[Mapping[str, Any]],
        *,
        filename: str = "summary",
    ) -> tuple[Path, Path]:
        """Write consolidated JSON and CSV summary tables into ``run_dir``."""
        self.run_dir.mkdir(parents=True, exist_ok=True)
        json_path = self.run_dir / f"{filename}.json"
        csv_path = self.run_dir / f"{filename}.csv"

        safe_rows = [_json_safe(r) for r in rows]
        json_path.write_text(
            json.dumps(
                {
                    "timestamp_utc": self.timestamp,
                    "config": self._safe_config(),
                    "rows": safe_rows,
                },
                ensure_ascii=False,
                indent=2,
            ) + "\n",
            encoding="utf-8",
        )

        if safe_rows:
            fieldnames: list[str] = []
            for row in safe_rows:
                for key in row:
                    if key not in fieldnames:
                        fieldnames.append(key)
            with csv_path.open("w", encoding="utf-8", newline="") as fh:
                writer = csv.DictWriter(fh, fieldnames=fieldnames)
                writer.writeheader()
                for row in safe_rows:
                    writer.writerow(
                        {
                            k: (json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v)
                            for k, v in row.items()
                        }
                    )
        else:
            csv_path.write_text("", encoding="utf-8")
        return json_path, csv_path

    def close(self) -> None:
        if self._started:
            close_logging()
            self._started = False

    def __enter__(self) -> "RunLogger":
        return self.start()

    def __exit__(self, exc_type, exc, tb) -> None:
        if self.manifest is not None and not self._manifest_finalized:
            self.finalize_manifest(status="failed" if exc_type is not None else "completed")
        self.close()
