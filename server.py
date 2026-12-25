import asyncio
import ctypes
import gc
import json
import inspect
import math
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import uuid
import webbrowser
from contextlib import asynccontextmanager
from pathlib import Path
from typing import List, Optional

# ---------------------------------------------------------------------------
# 1. Configure portable cache paths & detect offline mode BEFORE importing HF
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
HF_CACHE_DIR = BASE_DIR / "models"
os.environ["HF_HOME"] = str(HF_CACHE_DIR)
os.environ["TORCH_HOME"] = str(HF_CACHE_DIR / "torch")
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = os.environ.get("HF_HUB_DISABLE_PROGRESS_BARS", "0")


_BOOT_T0 = time.perf_counter()


def _log(msg: str):
    """Print startup and runtime logs immediately with elapsed boot time."""
    elapsed = time.perf_counter() - _BOOT_T0
    print(f"[{elapsed:5.1f}s] {msg}", flush=True)


def _can_reach_hf_hub(timeout: float = 1.0) -> bool:
    """Bounded DNS/TCP probe to huggingface.co so Windows DNS never stalls startup."""
    if os.environ.get("HF_HUB_OFFLINE", "").strip().lower() in {"1", "true", "yes"}:
        return False
    if os.environ.get("TRANSFORMERS_OFFLINE", "").strip().lower() in {"1", "true", "yes"}:
        return False

    result = {"ok": False}

    def _probe():
        try:
            with socket.create_connection(("huggingface.co", 443), timeout=timeout):
                result["ok"] = True
        except OSError:
            pass

    probe_thread = threading.Thread(target=_probe, daemon=True)
    probe_thread.start()
    probe_thread.join(timeout=timeout + 0.2)
    return result["ok"]


_log("[1/5] Checking Hugging Face Hub reachability...")
IS_OFFLINE = not _can_reach_hf_hub()
if IS_OFFLINE:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    _log("      -> Offline mode enabled (using local cache only).")
else:
    _log("      -> Online mode (Hub reachable).")

_log("[2/5] Importing NumPy, SoundFile & PyTorch (CUDA/DLL load may take 5-20s on Windows)...")
import numpy as np
import soundfile as sf
import torch
_log(f"      -> PyTorch {torch.__version__} loaded (CUDA available: {torch.cuda.is_available()}).")

_log("[3/5] Importing FastAPI & Transformers...")
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, Response
from pydantic import BaseModel
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor
try:
    from transformers import StoppingCriteria, StoppingCriteriaList
except ImportError:
    class StoppingCriteria:
        pass
    StoppingCriteriaList = None
_log("      -> FastAPI & Transformers loaded.")

try:
    from transformers.utils import ModelOutput
except ImportError:
    class ModelOutput(dict):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.__dict__.update(kwargs)

try:
    import huggingface_hub.constants as hf_constants
    if IS_OFFLINE:
        hf_constants.HF_HUB_OFFLINE = True
except Exception:
    hf_constants = None

NANO_MODEL_ID = "CohereLabs/cohere-transcribe-2.0-nano"
FULL_2B_MODEL_ID = "CohereLabs/cohere-transcribe-2.0"

SUPPORTED_MODELS = {
    "cohere-transcribe-2.0-nano": NANO_MODEL_ID,
    NANO_MODEL_ID: NANO_MODEL_ID,
    "nano": NANO_MODEL_ID,
    "cohere-transcribe-2.0": FULL_2B_MODEL_ID,
    FULL_2B_MODEL_ID: FULL_2B_MODEL_ID,
    "2b": FULL_2B_MODEL_ID,
    "2.0": FULL_2B_MODEL_ID,
}

_env_default_model = os.environ.get("COHERE_DEFAULT_MODEL", "").strip()
DEFAULT_MODEL_ID = (
    SUPPORTED_MODELS.get(_env_default_model)
    or SUPPORTED_MODELS.get(_env_default_model.lower())
    or NANO_MODEL_ID
)

_SKIP_LOAD_PROBE = os.environ.get("COHERE_SKIP_LOAD_PROBE", "").strip().lower() in {"1", "true", "yes"}
_MIN_POST_LOAD_COMMIT_MB = int(os.environ.get("COHERE_MIN_POST_LOAD_COMMIT_MB", "768"))
_MIN_POST_LOAD_VRAM_MB = int(os.environ.get("COHERE_MIN_POST_LOAD_VRAM_MB", "384"))
_PROBE_TIMEOUT_SEC = int(os.environ.get("COHERE_LOAD_PROBE_TIMEOUT_SEC", "180"))

ml_models = {
    "active_model_id": DEFAULT_MODEL_ID,
    "loading": False,
    "last_fallback": None,
    "last_error": None,
}
# Lock ordering invariant: always acquire _inference_lock BEFORE _model_lock.
# _jobs_lock is a leaf lock (never acquire another lock while holding it).
_inference_lock = threading.Lock()
_model_lock = threading.Lock()
_jobs_lock = threading.Lock()
_active_jobs: dict[str, dict] = {}
_pre_aborted_jobs: dict[str, float] = {}
_PRE_ABORT_TTL_SEC = 60.0


class _JobAbortedError(Exception):
    """Raised when an active transcription or alignment job is aborted."""


def _check_abort(abort_event: Optional[threading.Event], stage: str = ""):
    if abort_event is not None and abort_event.is_set():
        detail = f"Job aborted during {stage}." if stage else "Job aborted."
        raise _JobAbortedError(detail)


class _AbortStoppingCriteria(StoppingCriteria):
    """Interrupts model.generate() between token steps once abort_event is set."""

    def __init__(self, abort_event: threading.Event):
        self.abort_event = abort_event

    def __call__(self, input_ids, scores, **kwargs):
        if self.abort_event.is_set():
            raise _JobAbortedError("Transcription aborted during token generation.")
        if hasattr(input_ids, "shape") and hasattr(input_ids, "device"):
            return torch.zeros((input_ids.shape[0],), dtype=torch.bool, device=input_ids.device)
        return False


def _normalize_job_id(raw_job_id: Optional[str]) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]", "", (raw_job_id or "").strip())[:64]
    return cleaned or uuid.uuid4().hex[:12]


def _purge_stale_pre_aborts(now: float):
    expired = [jid for jid, ts in _pre_aborted_jobs.items() if now - ts > _PRE_ABORT_TTL_SEC]
    for jid in expired:
        _pre_aborted_jobs.pop(jid, None)


def _register_job(job_id: str, mode: str, filename: str) -> threading.Event:
    abort_event = threading.Event()
    now = time.monotonic()
    with _jobs_lock:
        _purge_stale_pre_aborts(now)
        if job_id in _pre_aborted_jobs:
            _pre_aborted_jobs.pop(job_id, None)
            abort_event.set()
        _active_jobs[job_id] = {
            "job_id": job_id,
            "mode": mode,
            "filename": filename or "audio",
            "abort_event": abort_event,
            "started_at": now,
        }
    return abort_event


def _unregister_job(job_id: str):
    with _jobs_lock:
        _active_jobs.pop(job_id, None)


def _request_abort(job_id: Optional[str] = None) -> tuple[str, list[str], int]:
    """Signal abort for a specific job_id (or all active jobs when omitted)."""
    now = time.monotonic()
    with _jobs_lock:
        _purge_stale_pre_aborts(now)
        if job_id:
            cleaned = re.sub(r"[^A-Za-z0-9._-]", "", job_id.strip())[:64]
            job = _active_jobs.get(cleaned)
            if job is not None:
                job["abort_event"].set()
                return "aborting", [cleaned], 1
            if cleaned:
                _pre_aborted_jobs[cleaned] = now
                return "pre_aborted", [cleaned], 0
            return "idle", [], 0

        if not _active_jobs:
            return "idle", [], 0
        aborted_ids = []
        for jid, job in _active_jobs.items():
            job["abort_event"].set()
            aborted_ids.append(jid)
        return "aborting", aborted_ids, len(aborted_ids)


def _acquire_inference_lock(abort_event: Optional[threading.Event]):
    while not _inference_lock.acquire(timeout=0.15):
        _check_abort(abort_event, "queue")


def _cleanup_cuda_after_abort():
    try:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _remove_temp_file(path: Optional[str]):
    if path and os.path.exists(path):
        try:
            os.remove(path)
        except OSError:
            pass


async def _await_job_with_disconnect_watch(
    request: Request,
    job_id: str,
    abort_event: threading.Event,
    task: "asyncio.Task",
):
    """Wait for a worker-thread inference task while aborting on client disconnect."""
    while not task.done():
        try:
            if await request.is_disconnected():
                if not abort_event.is_set():
                    _log(f"[ABORT] Client disconnected for job {job_id}; signaling abort.")
                    abort_event.set()
                break
        except Exception:
            pass
        done, _ = await asyncio.wait({task}, timeout=0.2)
        if done:
            break
    return await task


def _resolve_model_id(model_name: Optional[str]) -> str:
    if not model_name:
        return ml_models.get("active_model_id") or DEFAULT_MODEL_ID
    cleaned = model_name.strip()
    if cleaned in SUPPORTED_MODELS:
        return SUPPORTED_MODELS[cleaned]
    lowered = cleaned.lower()
    if lowered in SUPPORTED_MODELS:
        return SUPPORTED_MODELS[lowered]
    raise HTTPException(
        status_code=400,
        detail=f"Unsupported model '{model_name}'. Supported models: {NANO_MODEL_ID}, {FULL_2B_MODEL_ID}",
    )


def _is_model_cached(model_id: str) -> bool:
    hub_dir = HF_CACHE_DIR / "hub" / f"models--{model_id.replace('/', '--')}" / "snapshots"
    if not hub_dir.exists():
        return False
    return any(p.is_dir() and any(p.iterdir()) for p in hub_dir.iterdir())


def _set_runtime_offline(offline: bool):
    os.environ["HF_HUB_OFFLINE"] = "1" if offline else "0"
    os.environ["TRANSFORMERS_OFFLINE"] = "1" if offline else "0"
    if hf_constants is not None:
        hf_constants.HF_HUB_OFFLINE = offline


def _release_exception_refs(exc: BaseException):
    """Clear traceback frame locals so failed GPU allocations are eligible for GC immediately."""
    seen = set()
    cur: Optional[BaseException] = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        tb = getattr(cur, "__traceback__", None)
        if tb is not None:
            try:
                traceback.clear_frames(tb)
            except Exception:
                pass
        cur = getattr(cur, "__cause__", None) or getattr(cur, "__context__", None)


def _release_memory(clear_cuda: bool = True):
    """Collect Python garbage and flush PyTorch's CUDA caching allocator safely."""
    gc.collect()
    if clear_cuda and torch.cuda.is_available():
        try:
            torch.cuda.synchronize()
        except Exception:
            pass
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass


def _unload_active_model():
    """Drop the currently loaded model/processor from memory before loading another."""
    old_model = ml_models.pop("model", None)
    old_proc = ml_models.pop("processor", None)
    ml_models.pop("active_model_id", None)
    del old_model, old_proc
    _release_memory(clear_cuda=True)


def _build_model_load_result(
    active_model_id: str,
    requested_model_id: str,
    fallback_used: bool,
    fallback_type: Optional[str],
    fallback_reason: Optional[str],
) -> dict:
    device = str(ml_models["model"].device) if "model" in ml_models else "none"
    return {
        "model": active_model_id,
        "requested_model": requested_model_id,
        "device": device,
        "cached": _is_model_cached(active_model_id),
        "offline": IS_OFFLINE,
        "fallback_used": fallback_used,
        "fallback_type": fallback_type,
        "fallback_reason": fallback_reason,
    }


def _format_fallback_payload(load_info: Optional[dict]) -> Optional[dict]:
    if not load_info or not load_info.get("fallback_used"):
        return None
    return {
        "requested_model": load_info.get("requested_model"),
        "fallback_model": load_info.get("model"),
        "device": load_info.get("device"),
        "type": load_info.get("fallback_type"),
        "reason": load_info.get("fallback_reason"),
    }


def _build_response_headers(job_id: str, load_info: Optional[dict]) -> dict[str, str]:
    headers = {"X-Job-Id": job_id}
    if load_info:
        if load_info.get("model"):
            headers["X-Model-Used"] = str(load_info["model"])
        if load_info.get("fallback_used"):
            headers["X-Model-Fallback"] = "1"
            if load_info.get("fallback_type"):
                headers["X-Model-Fallback-Type"] = str(load_info["fallback_type"])
    return headers


def _check_model_availability(target_model_id: str) -> tuple[bool, bool, Optional[str]]:
    """Return (cached, online_now, error_message_if_unavailable)."""
    cached = _is_model_cached(target_model_id)
    online_now = False if cached else _can_reach_hf_hub()
    if not cached and not online_now:
        hint = (
            "Connect to the internet or run download_model_2b.bat first."
            if target_model_id == FULL_2B_MODEL_ID
            else "Connect to the internet to download the model weights first."
        )
        return (
            False,
            False,
            f"Model '{target_model_id}' is not cached in '{HF_CACHE_DIR}' and no internet connection was detected. {hint}",
        )
    return cached, online_now, None


def _get_system_memory_info() -> Optional[dict]:
    """Return RAM and commit-limit telemetry (MB) without external dependencies."""
    if os.name == "nt":
        class _MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        try:
            stat = _MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                mb = 1024.0 * 1024.0
                return {
                    "total_phys_mb": round(stat.ullTotalPhys / mb, 1),
                    "avail_phys_mb": round(stat.ullAvailPhys / mb, 1),
                    "total_commit_mb": round(stat.ullTotalPageFile / mb, 1),
                    "avail_commit_mb": round(stat.ullAvailPageFile / mb, 1),
                }
        except Exception:
            return None
        return None

    meminfo = Path("/proc/meminfo")
    if meminfo.exists():
        try:
            vals = {}
            for line in meminfo.read_text(encoding="utf-8", errors="ignore").splitlines():
                parts = line.split(":")
                if len(parts) == 2:
                    num = parts[1].strip().split()[0]
                    vals[parts[0].strip()] = float(num) / 1024.0
            total_phys = vals.get("MemTotal")
            avail_phys = vals.get("MemAvailable", vals.get("MemFree"))
            commit_limit = vals.get("CommitLimit")
            committed_as = vals.get("Committed_AS")
            avail_commit = (
                max(0.0, commit_limit - committed_as)
                if (commit_limit is not None and committed_as is not None)
                else avail_phys
            )
            if total_phys is not None and avail_phys is not None:
                return {
                    "total_phys_mb": round(total_phys, 1),
                    "avail_phys_mb": round(avail_phys, 1),
                    "total_commit_mb": round(commit_limit if commit_limit is not None else total_phys, 1),
                    "avail_commit_mb": round(avail_commit if avail_commit is not None else avail_phys, 1),
                }
        except Exception:
            return None
    return None


def _get_cuda_memory_info() -> Optional[dict]:
    """Return free and total CUDA VRAM (MB) when CUDA is available."""
    try:
        if torch.cuda.is_available():
            free_b, total_b = torch.cuda.mem_get_info()
            mb = 1024.0 * 1024.0
            return {
                "cuda_free_mb": round(free_b / mb, 1),
                "cuda_total_mb": round(total_b / mb, 1),
            }
    except Exception:
        return None
    return None


def _get_memory_snapshot() -> dict:
    snap: dict = {}
    sys_mem = _get_system_memory_info()
    if sys_mem:
        snap.update(sys_mem)
    cuda_mem = _get_cuda_memory_info()
    if cuda_mem:
        snap.update(cuda_mem)
    return snap


def _get_cached_model_weight_mb(model_id: str) -> Optional[float]:
    """Measure cached weight footprint (MB) in the latest HF Hub snapshot."""
    hub_dir = HF_CACHE_DIR / "hub" / f"models--{model_id.replace('/', '--')}" / "snapshots"
    if not hub_dir.exists():
        return None
    snapshots = [p for p in hub_dir.iterdir() if p.is_dir()]
    if not snapshots:
        return None
    latest = max(snapshots, key=lambda p: p.stat().st_mtime)
    total_bytes = 0
    for f in latest.rglob("*"):
        if f.suffix.lower() not in {".safetensors", ".bin", ".pt", ".pth"}:
            continue
        if f.name.lower() == "fp8_scales.safetensors":
            continue
        try:
            target = os.path.realpath(str(f))
            total_bytes += os.path.getsize(target)
        except OSError:
            pass
    if total_bytes <= 0:
        return None
    return round(total_bytes / (1024.0 * 1024.0), 1)


def _estimate_required_memory_mb(model_id: str, device: str, dtype) -> tuple[float, float]:
    """Estimate (required_commit_mb, required_vram_mb) to load model weights safely."""
    disk_mb = _get_cached_model_weight_mb(model_id)
    if disk_mb is None:
        disk_mb = 4100.0 if model_id == FULL_2B_MODEL_ID else 900.0

    # Checkpoint weights on Hugging Face are BF16 (2 bytes/param)
    dtype_mult = 2.0 if dtype == torch.float32 else 1.0
    if device == "cuda":
        req_commit_mb = disk_mb * 1.15 + 1200.0
        req_vram_mb = disk_mb * dtype_mult + 900.0
        return round(req_commit_mb, 1), round(req_vram_mb, 1)

    req_commit_mb = disk_mb * dtype_mult + 1800.0
    return round(req_commit_mb, 1), 0.0


def _check_memory_preflight(
    target_model_id: str,
    device: str,
    dtype,
    reclaim_nano: bool = False,
) -> tuple[bool, Optional[str]]:
    """Fast pre-flight check to avoid exhausting Windows commit charge or VRAM."""
    if target_model_id == NANO_MODEL_ID:
        return True, None

    req_commit_mb, req_vram_mb = _estimate_required_memory_mb(target_model_id, device, dtype)
    reclaim_commit_mb = (1800.0 if device == "cpu" else 1100.0) if reclaim_nano else 0.0
    reclaim_vram_mb = 950.0 if (reclaim_nano and device == "cuda") else 0.0

    sys_mem = _get_system_memory_info()
    if sys_mem is not None:
        avail_commit_mb = sys_mem["avail_commit_mb"]
        effective_commit_mb = avail_commit_mb + reclaim_commit_mb
        if effective_commit_mb < req_commit_mb:
            avail_gb = avail_commit_mb / 1024.0
            req_gb = req_commit_mb / 1024.0
            extra = (
                f" (~{reclaim_commit_mb / 1024.0:.1f} GB reclaimable from Nano)"
                if reclaim_nano
                else ""
            )
            return (
                False,
                (
                    f"Insufficient free RAM/commit memory for {target_model_id} on {device}: "
                    f"~{avail_gb:.1f} GB available{extra}, ~{req_gb:.1f} GB needed. "
                    "Close other apps or increase Windows paging file size."
                ),
            )

    if device == "cuda" and req_vram_mb > 0:
        cuda_mem = _get_cuda_memory_info()
        if cuda_mem is not None:
            free_vram_mb = cuda_mem["cuda_free_mb"]
            if free_vram_mb + reclaim_vram_mb < req_vram_mb:
                return (
                    False,
                    (
                        f"Insufficient free GPU VRAM for {target_model_id} on CUDA: "
                        f"~{free_vram_mb / 1024.0:.1f} GB free, ~{req_vram_mb / 1024.0:.1f} GB needed."
                    ),
                )

    return True, None


def _is_cuda_oom_error(exc: BaseException) -> bool:
    name = type(exc).__name__.lower()
    msg = str(exc).lower()
    return "outofmemory" in name or "out of memory" in msg or "cuda error: out of memory" in msg


def _load_seq2seq_memory_safe(target_model_id: str, device: str, dtype, use_local_only: bool):
    """Load model using low_cpu_mem_usage (and direct CUDA device_map when possible)."""
    if device == "cuda":
        try:
            return AutoModelForSpeechSeq2Seq.from_pretrained(
                target_model_id,
                dtype=dtype,
                low_cpu_mem_usage=True,
                device_map={"": "cuda:0"},
                local_files_only=use_local_only,
            )
        except Exception as exc:
            if _is_cuda_oom_error(exc):
                raise
            _log(
                f"      -> Direct CUDA device_map unavailable ({type(exc).__name__}); "
                "falling back to low_cpu_mem_usage + .to('cuda')."
            )

    try:
        model = AutoModelForSpeechSeq2Seq.from_pretrained(
            target_model_id,
            dtype=dtype,
            low_cpu_mem_usage=True,
            local_files_only=use_local_only,
        )
    except Exception as exc:
        if _is_cuda_oom_error(exc):
            raise
        if "accelerate" in str(exc).lower() or isinstance(exc, (ImportError, TypeError)):
            _log(
                f"      -> low_cpu_mem_usage unavailable ({type(exc).__name__}); "
                "falling back to standard from_pretrained."
            )
            model = AutoModelForSpeechSeq2Seq.from_pretrained(
                target_model_id,
                dtype=dtype,
                local_files_only=use_local_only,
            )
        else:
            raise

    target_dev = torch.device(device)
    if getattr(model, "device", None) != target_dev:
        model = model.to(device)
    return model


def _download_model_files_only(target_model_id: str):
    """Download checkpoint files to disk cache without allocating model tensors in RAM."""
    _set_runtime_offline(False)
    _log(f"[5/5] Downloading {target_model_id} files to cache before isolated load check...")
    from huggingface_hub import snapshot_download

    snapshot_download(repo_id=target_model_id, local_files_only=False)
    _log(f"      -> Cached files ready for {target_model_id}.")


_SUBPROCESS_PROBE_CODE = r"""
import ctypes, json, os, sys

# Suppress Windows crash popups if a native/Rust allocator aborts this probe process
if os.name == "nt":
    try:
        ctypes.windll.kernel32.SetErrorMode(0x0001 | 0x0002)
    except Exception:
        pass

model_id = sys.argv[1]
device = sys.argv[2]
dtype_name = sys.argv[3]
local_only = sys.argv[4] == "1"
hf_home = sys.argv[5]
min_commit_mb = float(sys.argv[6])
min_vram_mb = float(sys.argv[7])

os.environ["HF_HOME"] = hf_home
os.environ["TORCH_HOME"] = os.path.join(hf_home, "torch")
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
if local_only:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

def _avail_commit_mb():
    if os.name == "nt":
        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]
        stat = MEMORYSTATUSEX()
        stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
            return round(stat.ullAvailPageFile / (1024.0 * 1024.0), 1)
        return None
    try:
        vals = {}
        with open("/proc/meminfo", "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                parts = line.split(":")
                if len(parts) == 2:
                    vals[parts[0].strip()] = float(parts[1].strip().split()[0]) / 1024.0
        if "CommitLimit" in vals and "Committed_AS" in vals:
            return round(max(0.0, vals["CommitLimit"] - vals["Committed_AS"]), 1)
        return round(vals.get("MemAvailable", 0.0), 1) if "MemAvailable" in vals else None
    except Exception:
        return None

def _is_oom(exc):
    n = type(exc).__name__.lower()
    m = str(exc).lower()
    return "outofmemory" in n or "out of memory" in m

try:
    import torch
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

    dtype = getattr(torch, dtype_name, torch.float32)
    processor = AutoProcessor.from_pretrained(model_id, local_files_only=local_only)

    model = None
    if device == "cuda":
        try:
            model = AutoModelForSpeechSeq2Seq.from_pretrained(
                model_id,
                dtype=dtype,
                low_cpu_mem_usage=True,
                device_map={"": "cuda:0"},
                local_files_only=local_only,
            )
        except Exception as exc:
            if _is_oom(exc):
                raise
            model = None

    if model is None:
        try:
            model = AutoModelForSpeechSeq2Seq.from_pretrained(
                model_id,
                dtype=dtype,
                low_cpu_mem_usage=True,
                local_files_only=local_only,
            )
        except Exception as exc:
            if _is_oom(exc):
                raise
            if "accelerate" in str(exc).lower() or isinstance(exc, (ImportError, TypeError)):
                model = AutoModelForSpeechSeq2Seq.from_pretrained(
                    model_id,
                    dtype=dtype,
                    local_files_only=local_only,
                )
            else:
                raise
        if getattr(model, "device", None) != torch.device(device):
            model = model.to(device)

    rem_commit = _avail_commit_mb()
    rem_vram = None
    if device == "cuda" and torch.cuda.is_available():
        free_b, _ = torch.cuda.mem_get_info()
        rem_vram = round(free_b / (1024.0 * 1024.0), 1)

    if rem_commit is not None and rem_commit < min_commit_mb:
        print("COHERE_PROBE_RESULT:" + json.dumps({
            "ok": False,
            "reason": (
                f"Low remaining commit memory after loading {model_id} on {device} "
                f"({rem_commit:.0f} MB free < {min_commit_mb:.0f} MB safety reserve)."
            ),
            "rem_commit_mb": rem_commit,
            "rem_vram_mb": rem_vram,
        }), flush=True)
        sys.exit(2)

    if rem_vram is not None and rem_vram < min_vram_mb:
        print("COHERE_PROBE_RESULT:" + json.dumps({
            "ok": False,
            "reason": (
                f"Low remaining GPU VRAM after loading {model_id} on CUDA "
                f"({rem_vram:.0f} MB free < {min_vram_mb:.0f} MB safety reserve)."
            ),
            "rem_commit_mb": rem_commit,
            "rem_vram_mb": rem_vram,
        }), flush=True)
        sys.exit(2)

    del model, processor
    print("COHERE_PROBE_RESULT:" + json.dumps({
        "ok": True,
        "rem_commit_mb": rem_commit,
        "rem_vram_mb": rem_vram,
    }), flush=True)
    sys.exit(0)
except Exception as exc:
    print("COHERE_PROBE_RESULT:" + json.dumps({
        "ok": False,
        "reason": f"{type(exc).__name__}: {exc}",
    }), flush=True)
    sys.exit(1)
"""


def _summarize_probe_failure(returncode: int, stdout: str, stderr: str) -> str:
    """Extract a concise diagnostic string from a failed or Rust-aborted probe subprocess."""
    for line in reversed((stdout or "").splitlines()):
        if line.startswith("COHERE_PROBE_RESULT:"):
            try:
                payload = json.loads(line[len("COHERE_PROBE_RESULT:"):])
                if payload.get("reason"):
                    return str(payload["reason"])
            except Exception:
                pass

    combined_lines = [
        ln.strip()
        for ln in ((stderr or "") + "\n" + (stdout or "")).splitlines()
        if ln.strip()
    ]
    for ln in combined_lines:
        low = ln.lower()
        if "memory allocation" in low or "out of memory" in low or "alloc_error" in low or "safetensor" in low:
            return f"Native/Rust memory abort (exit {returncode}): {ln[:220]}"

    if combined_lines:
        return f"Isolated load probe exited with code {returncode}: {combined_lines[-1][:220]}"
    return f"Isolated load probe aborted unexpectedly (exit code {returncode})."


def _probe_model_load_in_subprocess(
    target_model_id: str,
    device: str,
    dtype,
    use_local_only: bool,
) -> tuple[bool, Optional[str]]:
    """Test-load a heavy model in a child process so Rust OOM aborts never kill this server."""
    dtype_name = str(dtype).split(".")[-1]
    env = os.environ.copy()
    env["PYTHONNOUSERSITE"] = "1"
    env.pop("PYTHONPATH", None)
    env["HF_HOME"] = str(HF_CACHE_DIR)
    env["TORCH_HOME"] = str(HF_CACHE_DIR / "torch")
    env["HF_HUB_DISABLE_TELEMETRY"] = "1"
    env["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
    if use_local_only:
        env["HF_HUB_OFFLINE"] = "1"
        env["TRANSFORMERS_OFFLINE"] = "1"

    cmd = [
        sys.executable,
        "-s",
        "-u",
        "-c",
        _SUBPROCESS_PROBE_CODE,
        target_model_id,
        device,
        dtype_name,
        "1" if use_local_only else "0",
        str(HF_CACHE_DIR),
        str(_MIN_POST_LOAD_COMMIT_MB),
        str(_MIN_POST_LOAD_VRAM_MB),
    ]

    _log(
        f"[5/5] Running crash-safe memory probe for {target_model_id} on {device} ({dtype_name})..."
    )
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            cmd,
            env=env,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            errors="replace",
            timeout=_PROBE_TIMEOUT_SEC,
        )
    except subprocess.TimeoutExpired:
        return False, f"Isolated load probe timed out after {_PROBE_TIMEOUT_SEC}s."
    except Exception as exc:
        return False, f"Failed to launch isolated load probe: {type(exc).__name__}: {exc}"

    dt = time.perf_counter() - t0
    if proc.returncode == 0:
        _log(f"      -> Isolated memory probe passed in {dt:.1f}s (safe to load in server).")
        return True, None

    reason = _summarize_probe_failure(proc.returncode, proc.stdout, proc.stderr)
    _log(f"      -> Isolated probe blocked crash in {dt:.1f}s: {reason}")
    return False, reason


def _load_model_attempt(target_model_id: str, device: str, dtype):
    """Single attempt to load processor and model onto the given device without fallback."""
    cached, online_now, unavail_err = _check_model_availability(target_model_id)
    if unavail_err:
        raise RuntimeError(unavail_err)

    # Use local_files_only=True whenever cached so offline/online runs never stall on Hub API retries
    use_local_only = cached or (not online_now)
    _set_runtime_offline(use_local_only)

    mode_label = "offline/local cache" if use_local_only else "online Hub download"
    load_t0 = time.perf_counter()
    _log(f"[5/5] Loading {target_model_id} on {device} ({dtype}) [{mode_label}]...")

    processor = None
    model = None
    try:
        processor = AutoProcessor.from_pretrained(
            target_model_id,
            local_files_only=use_local_only,
        )
        model = _load_seq2seq_memory_safe(target_model_id, device, dtype, use_local_only)

        # Clear default max_length=512 from generation_config so max_new_tokens does not emit warnings
        if getattr(model, "generation_config", None) is not None:
            model.generation_config.max_length = None

        _log(f"      -> Model ready: {target_model_id} on {device} in {time.perf_counter() - load_t0:.1f}s!")
        return processor, model, use_local_only
    except Exception:
        model = None
        processor = None
        raise


def _load_model_into_memory(target_model_id: str, allow_fallback: bool = True) -> dict:
    """Thread-safe model loader/switcher with crash-safe probe and auto-fallback to Nano."""
    with _model_lock:
        active_id = ml_models.get("active_model_id")
        has_active = "model" in ml_models and "processor" in ml_models
        if has_active and active_id == target_model_id:
            ml_models["last_error"] = None
            return _build_model_load_result(target_model_id, target_model_id, False, None, None)

        ml_models["loading"] = True
        try:
            errors: list[str] = []
            cached, online_now, unavail_err = _check_model_availability(target_model_id)
            cuda_available = torch.cuda.is_available()
            primary_device = "cuda" if cuda_available else "cpu"
            primary_dtype = torch.float16 if cuda_available else torch.float32
            skip_primary = False

            if unavail_err:
                # Never unload a healthy Nano model just because an uncached target cannot be downloaded offline
                if allow_fallback and has_active and active_id == NANO_MODEL_ID:
                    result = _build_model_load_result(NANO_MODEL_ID, target_model_id, True, "model", unavail_err)
                    ml_models["last_fallback"] = result
                    ml_models["last_error"] = None
                    _log(
                        f"[FALLBACK] {unavail_err} Keeping {NANO_MODEL_ID} active on {result['device']}."
                    )
                    return result

                if not allow_fallback or target_model_id == NANO_MODEL_ID:
                    if not has_active:
                        ml_models["last_error"] = unavail_err
                    raise RuntimeError(unavail_err)

                _log(f"[FALLBACK] {unavail_err} Trying {NANO_MODEL_ID} instead...")
                errors.append(unavail_err)
                skip_primary = True
            else:
                # Pre-flight memory check BEFORE unloading a healthy Nano model
                reclaim_nano = has_active and active_id == NANO_MODEL_ID
                mem_ok, mem_err = _check_memory_preflight(
                    target_model_id, primary_device, primary_dtype, reclaim_nano=reclaim_nano
                )
                if not mem_ok and mem_err:
                    if allow_fallback and has_active and active_id == NANO_MODEL_ID:
                        result = _build_model_load_result(
                            NANO_MODEL_ID, target_model_id, True, "model", mem_err
                        )
                        ml_models["last_fallback"] = result
                        ml_models["last_error"] = None
                        _log(
                            f"[FALLBACK] {mem_err} Keeping {NANO_MODEL_ID} active on {result['device']}."
                        )
                        return result
                    if not allow_fallback or target_model_id == NANO_MODEL_ID:
                        if not has_active:
                            ml_models["last_error"] = mem_err
                        raise RuntimeError(mem_err)
                    _log(f"[FALLBACK] {mem_err} Falling back to {NANO_MODEL_ID}...")
                    errors.append(mem_err)
                    skip_primary = True

            if not skip_primary:
                # If online and uncached heavy model, fetch files to disk first (no big RAM allocation)
                if target_model_id != NANO_MODEL_ID and (not cached) and online_now:
                    try:
                        _download_model_files_only(target_model_id)
                        cached = _is_model_cached(target_model_id)
                    except Exception as exc:
                        err_msg = f"Download failed: {type(exc).__name__}: {exc}"
                        _log(f"[ERROR] {err_msg}")
                        _release_exception_refs(exc)
                        del exc
                        if allow_fallback and has_active and active_id == NANO_MODEL_ID:
                            result = _build_model_load_result(
                                NANO_MODEL_ID, target_model_id, True, "model", err_msg
                            )
                            ml_models["last_fallback"] = result
                            ml_models["last_error"] = None
                            return result
                        if not allow_fallback:
                            if not has_active:
                                ml_models["last_error"] = err_msg
                            raise RuntimeError(err_msg)
                        errors.append(err_msg)
                        skip_primary = True

            if not skip_primary:
                _unload_active_model()
                time.sleep(0.05)

            candidates: list[tuple[str, str, "torch.dtype", Optional[str]]] = []

            if not skip_primary:
                candidates.append((target_model_id, primary_device, primary_dtype, None))

            if allow_fallback:
                if target_model_id != NANO_MODEL_ID:
                    if cuda_available:
                        candidates.append((NANO_MODEL_ID, "cuda", torch.float16, "model"))
                        candidates.append((NANO_MODEL_ID, "cpu", torch.float32, "model+device"))
                    else:
                        candidates.append((NANO_MODEL_ID, "cpu", torch.float32, "model"))
                elif cuda_available:
                    candidates.append((NANO_MODEL_ID, "cpu", torch.float32, "device"))

            for cand_model, cand_device, cand_dtype, fallback_type in candidates:
                if fallback_type is not None:
                    _, _, fb_unavail = _check_model_availability(cand_model)
                    if fb_unavail:
                        errors.append(fb_unavail)
                        _log(f"[FALLBACK] Skipping {cand_model} on {cand_device}: {fb_unavail}")
                        if cand_model == NANO_MODEL_ID:
                            break
                        continue
                    _log(
                        f"[FALLBACK] Retrying with {cand_model} on {cand_device} ({cand_dtype})..."
                    )

                # Re-verify memory headroom after unloading previous model & run isolated crash probe for 2B
                if cand_model != NANO_MODEL_ID:
                    post_ok, post_err = _check_memory_preflight(
                        cand_model, cand_device, cand_dtype, reclaim_nano=False
                    )
                    if not post_ok and post_err:
                        _log(f"[ERROR] Post-unload memory check failed for {cand_model}: {post_err}")
                        errors.append(f"{cand_model} ({cand_device}): {post_err}")
                        continue

                    if not _SKIP_LOAD_PROBE and _is_model_cached(cand_model):
                        probe_ok, probe_err = _probe_model_load_in_subprocess(
                            cand_model, cand_device, cand_dtype, use_local_only=True
                        )
                        if not probe_ok:
                            errors.append(f"{cand_model} ({cand_device}): {probe_err}")
                            _release_memory(clear_cuda=True)
                            continue

                try:
                    processor, model, _ = _load_model_attempt(cand_model, cand_device, cand_dtype)
                    ml_models["processor"] = processor
                    ml_models["model"] = model
                    ml_models["active_model_id"] = cand_model
                    ml_models["last_error"] = None

                    if fallback_type is not None:
                        reason = " | ".join(errors)
                        result = _build_model_load_result(
                            cand_model, target_model_id, True, fallback_type, reason
                        )
                        ml_models["last_fallback"] = result
                        _log(
                            f"[FALLBACK] Recovered without restart! Active model: {cand_model} on {result['device']} ({fallback_type})."
                        )
                        return result

                    ml_models["last_fallback"] = None
                    return _build_model_load_result(
                        cand_model, target_model_id, False, None, None
                    )
                except Exception as exc:
                    err_msg = f"{type(exc).__name__}: {exc}"
                    _log(f"[ERROR] Failed to load {cand_model} on {cand_device}: {err_msg}")
                    errors.append(f"{cand_model} ({cand_device}): {err_msg}")
                    _release_exception_refs(exc)
                    del exc
                    _release_memory(clear_cuda=True)

            combined = " | ".join(errors) or f"Failed to load {target_model_id}."
            ml_models["last_error"] = combined
            raise RuntimeError(combined)
        finally:
            ml_models["loading"] = False


# ---------------------------------------------------------------------------
# 2. Universal Audio Decoder (handles .m4a, .mp3, .aac, .mp4, .ogg, .webm, etc.)
# ---------------------------------------------------------------------------
def _find_ffmpeg_binary() -> Optional[str]:
    for candidate in (
        BASE_DIR / "ffmpeg.exe",
        BASE_DIR / "bin" / "ffmpeg.exe",
        BASE_DIR / "python" / "ffmpeg.exe",
    ):
        if candidate.exists():
            return str(candidate)
    return shutil.which("ffmpeg")


def _can_soundfile_read(audio_path: str) -> bool:
    try:
        sf.info(audio_path)
        return True
    except Exception:
        return False


def _convert_to_wav_16k(src_path: str) -> str:
    """Convert non-soundfile audio containers (.m4a, .mp4, .aac, .mp3, .ogg, .webm) to 16kHz mono PCM WAV."""
    fd, wav_path = tempfile.mkstemp(suffix=".wav")
    os.close(fd)

    errors = []

    # Method 1: PyAV (bundled FFmpeg libraries, zero external DLL setup needed)
    try:
        import av  # type: ignore

        with av.open(src_path) as container:
            audio_streams = [s for s in container.streams if s.type == "audio"]
            if not audio_streams:
                raise RuntimeError("No audio stream found in file.")
            resampler = av.AudioResampler(format="s16", layout="mono", rate=16000)
            pcm_chunks = []
            for frame in container.decode(audio_streams[0]):
                for resampled in resampler.resample(frame):
                    arr = resampled.to_ndarray()
                    pcm_chunks.append(arr.reshape(-1))
            # Flush resampler
            for resampled in resampler.resample(None):
                arr = resampled.to_ndarray()
                pcm_chunks.append(arr.reshape(-1))

            if not pcm_chunks:
                raise RuntimeError("Decoded audio stream is empty.")
            samples = np.concatenate(pcm_chunks)
            sf.write(wav_path, samples, 16000, subtype="PCM_16")
            return wav_path
    except Exception as e:
        errors.append(f"PyAV: {e}")

    # Method 2: FFmpeg executable (in portable folder or system PATH)
    ffmpeg_bin = _find_ffmpeg_binary()
    if ffmpeg_bin:
        try:
            cmd = [
                ffmpeg_bin,
                "-y",
                "-nostdin",
                "-loglevel",
                "error",
                "-i",
                src_path,
                "-ac",
                "1",
                "-ar",
                "16000",
                "-c:a",
                "pcm_s16le",
                wav_path,
            ]
            subprocess.run(cmd, check=True, capture_output=True, text=True)
            if os.path.exists(wav_path) and os.path.getsize(wav_path) > 44:
                return wav_path
        except Exception as e:
            errors.append(f"FFmpeg: {e}")

    # Method 3: torchaudio fallback
    try:
        import torchaudio  # type: ignore

        waveform, sr = torchaudio.load(src_path)
        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)
        if sr != 16000:
            waveform = torchaudio.functional.resample(waveform, sr, 16000)
        samples = waveform.squeeze(0).cpu().numpy()
        sf.write(wav_path, samples, 16000, subtype="PCM_16")
        return wav_path
    except Exception as e:
        errors.append(f"torchaudio: {e}")

    if os.path.exists(wav_path):
        os.remove(wav_path)

    ext = Path(src_path).suffix.lower() or "unknown"
    raise HTTPException(
        status_code=400,
        detail=(
            f"Cannot decode '{ext}' audio file. Soundfile only supports WAV/FLAC/OGG natively. "
            "Install PyAV by running 'install_m4a_support.bat' (or: python\\python.exe -s -m pip install av), "
            f"or place ffmpeg.exe in the app folder. Details: {' | '.join(errors)}"
        ),
    )


def _prepare_decodable_audio(src_path: str) -> tuple[str, Optional[str]]:
    """Return (decodable_audio_path, extra_temp_wav_to_cleanup_or_None)."""
    if _can_soundfile_read(src_path):
        return src_path, None
    converted_wav = _convert_to_wav_16k(src_path)
    return converted_wav, converted_wav


def _get_audio_duration(audio_path: str) -> Optional[float]:
    """Read exact audio duration in seconds from a soundfile-readable path."""
    try:
        dur = float(sf.info(audio_path).duration)
        if dur > 0 and math.isfinite(dur):
            return round(dur, 3)
    except Exception:
        pass
    return None


def _open_browser_when_ready(host: str = "127.0.0.1", port: int = 8000):
    if os.environ.get("NO_BROWSER") == "1":
        return
    url = f"http://{host}:{port}"
    for _ in range(60):
        try:
            with socket.create_connection((host, port), timeout=0.3):
                break
        except OSError:
            time.sleep(0.25)
    webbrowser.open(url)


@asynccontextmanager
async def lifespan(app: FastAPI):
    _log("[4/5] Uvicorn lifespan started; preparing default model...")
    boot_info = _load_model_into_memory(DEFAULT_MODEL_ID, allow_fallback=True)
    if boot_info.get("fallback_used"):
        _log(
            f"[FALLBACK] Startup recovered on {boot_info['model']} ({boot_info['device']}): "
            f"{boot_info['fallback_reason']}"
        )
    _log("Server ready! Opening http://127.0.0.1:8000 ...")
    threading.Thread(target=_open_browser_when_ready, daemon=True).start()
    yield
    ml_models.clear()


app = FastAPI(title="Cohere Transcribe 2 Local API", lifespan=lifespan)

# Enable CORS for localhost, file:// (Origin: null), and optional COHERE_CORS_ORIGINS
# (comma-separated origins, e.g. "https://yourname.github.io" — origin only, no path/trailing slash).
_cohere_cors_origins = ["null"] + [
    origin.strip().rstrip("/")
    for origin in os.environ.get("COHERE_CORS_ORIGINS", "").split(",")
    if origin.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_cohere_cors_origins,
    allow_origin_regex=r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$",
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["X-Job-Id", "X-Model-Used", "X-Model-Fallback", "X-Model-Fallback-Type"],
)


# Added after CORSMiddleware so it wraps outside it and decorates OPTIONS preflight responses.
@app.middleware("http")
async def _allow_private_network(request: Request, call_next):
    response = await call_next(request)
    if (
        request.headers.get("access-control-request-private-network") == "true"
        and response.headers.get("access-control-allow-origin")
    ):
        response.headers["Access-Control-Allow-Private-Network"] = "true"
        vary = response.headers.get("Vary", "")
        if "Access-Control-Request-Private-Network" not in vary:
            response.headers["Vary"] = (
                f"{vary}, Access-Control-Request-Private-Network"
                if vary
                else "Access-Control-Request-Private-Network"
            )
    return response


class SwitchModelRequest(BaseModel):
    model: str = NANO_MODEL_ID
    allow_fallback: bool = True


@app.get("/")
async def serve_ui():
    index_path = BASE_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="index.html not found in application directory.")
    return FileResponse(index_path)


@app.get("/sample")
async def serve_sample_ui():
    sample_path = BASE_DIR / "cohere_local_api_sample.html"
    if not sample_path.exists():
        raise HTTPException(
            status_code=404,
            detail="cohere_local_api_sample.html not found in application directory.",
        )
    return FileResponse(sample_path)


@app.get("/favicon.ico", include_in_schema=False)
async def favicon():
    return Response(status_code=204)


@app.get("/health")
async def health_check():
    loading = bool(ml_models.get("loading", False))
    has_model = "model" in ml_models and "processor" in ml_models
    ready = has_model and not loading
    if loading:
        status = "loading"
    elif ready:
        status = "ready"
    else:
        status = "error"
    device = str(ml_models["model"].device) if "model" in ml_models else "none"
    active_model = ml_models.get("active_model_id") if has_model else None
    with _jobs_lock:
        active_job_count = len(_active_jobs)
    return {
        "status": status,
        "device": device,
        "model": active_model,
        "default_model": NANO_MODEL_ID,
        "offline": IS_OFFLINE,
        "active_jobs": active_job_count,
        "last_fallback": ml_models.get("last_fallback"),
        "last_error": ml_models.get("last_error"),
        "memory": _get_memory_snapshot(),
        "available_models": [
            {
                "id": NANO_MODEL_ID,
                "alias": "cohere-transcribe-2.0-nano",
                "label": "Cohere Transcribe 2.0 Nano (450M - Main / Fast)",
                "cached": _is_model_cached(NANO_MODEL_ID),
                "active": active_model == NANO_MODEL_ID,
            },
            {
                "id": FULL_2B_MODEL_ID,
                "alias": "cohere-transcribe-2.0",
                "label": "Cohere Transcribe 2.0 (2B - High Accuracy)",
                "cached": _is_model_cached(FULL_2B_MODEL_ID),
                "active": active_model == FULL_2B_MODEL_ID,
            },
        ],
    }


@app.get("/jobs")
async def list_active_jobs():
    now = time.monotonic()
    with _jobs_lock:
        jobs = [
            {
                "job_id": j["job_id"],
                "mode": j["mode"],
                "filename": j["filename"],
                "elapsed_sec": round(max(0.0, now - j["started_at"]), 2),
                "abort_requested": j["abort_event"].is_set(),
            }
            for j in _active_jobs.values()
        ]
    return {"active_jobs": jobs}


@app.post("/abort")
async def abort_job(request: Request, job_id: Optional[str] = None):
    target_job_id = job_id
    if not target_job_id:
        ctype = (request.headers.get("content-type") or "").lower()
        if "application/json" in ctype:
            try:
                body = await request.json()
                if isinstance(body, dict) and body.get("job_id"):
                    target_job_id = str(body["job_id"])
            except Exception:
                pass
        elif "form" in ctype:
            try:
                form = await request.form()
                raw = form.get("job_id")
                if raw:
                    target_job_id = str(raw)
            except Exception:
                pass

    status, job_ids, aborted_count = _request_abort(target_job_id)
    if aborted_count > 0:
        _log(f"[ABORT] Requested abort for job(s): {', '.join(job_ids)}")
    elif status == "pre_aborted":
        _log(f"[ABORT] Pre-aborted pending upload job: {job_ids[0]}")

    return {
        "status": status,
        "aborted_count": aborted_count,
        "job_ids": job_ids,
    }


def _switch_model_sync(target_model_id: str, allow_fallback: bool = True) -> dict:
    with _inference_lock:
        return _load_model_into_memory(target_model_id, allow_fallback=allow_fallback)


@app.post("/models/switch")
async def switch_model(req: SwitchModelRequest):
    target_model_id = _resolve_model_id(req.model)
    try:
        load_info = await asyncio.to_thread(
            _switch_model_sync, target_model_id, req.allow_fallback
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to load {target_model_id}: {e}")

    return {
        "status": "ready",
        **load_info,
    }


def _build_processor_kwargs(
    processor,
    language: str,
    transcript_mode: Optional[str] = None,
    punctuation: Optional[bool] = None,
) -> dict:
    """Only pass keyword arguments supported by the installed processor method."""
    sig = inspect.signature(processor.apply_transcription_request)
    supported = sig.parameters
    kwargs = {}

    if "language" in supported:
        kwargs["language"] = None if language == "auto" else language
    if transcript_mode is not None and "transcript_mode" in supported:
        kwargs["transcript_mode"] = transcript_mode
    if punctuation is not None and "punctuation" in supported:
        kwargs["punctuation"] = punctuation

    return kwargs


def _infer_text_language(text: str) -> str:
    """Fallback language guess from script when language='auto' is used without model outputs."""
    if re.search(r"[぀-ヿ]", text):
        return "ja"
    if re.search(r"[가-힯]", text):
        return "ko"
    if re.search(r"[一-鿿]", text):
        return "zh"
    if re.search(r"[؀-ۿ]", text):
        return "ar"
    if re.search(r"[Ͱ-Ͽ]", text):
        return "el"
    if re.search(r"[ăâđêôơưĂÂĐÊÔƠƯ]", text):
        return "vi"
    return "en"


def _resolve_language(processor, language: str, outputs=None, fallback_text: str = "") -> str:
    """Resolve 'auto' into a concrete language code required by CohereAsrV2Processor."""
    if language and language != "auto":
        return language

    non_lang_tokens = {
        "bos", "eos", "pad", "unk", "sot", "eot", "endoftext", "startoftranscript",
        "transcribe", "translate", "verbatim", "clean", "pnc", "nopnc", "notimestamps",
    }

    if outputs is not None and hasattr(processor, "tokenizer"):
        try:
            seq = outputs.sequences[0] if hasattr(outputs, "sequences") else outputs[0]
            raw_seq = processor.tokenizer.decode(seq, skip_special_tokens=False)
            for tok in re.findall(r"<\|([a-zA-Z]{2,3})\|>", raw_seq):
                code = tok.lower()
                if code not in non_lang_tokens:
                    return code
        except Exception:
            pass

    return _infer_text_language(fallback_text)


def _decode_all_chunks(processor, outputs, inputs) -> str:
    """Decode all 30s audio chunks without dropping chunks after index 0."""
    sequences = outputs.sequences if hasattr(outputs, "sequences") else outputs
    decode_sig = inspect.signature(processor.batch_decode)
    chunk_index = getattr(inputs, "audio_chunk_index", None)

    if chunk_index is not None and "audio_chunk_index" in decode_sig.parameters:
        decoded = processor.batch_decode(
            sequences,
            skip_special_tokens=True,
            audio_chunk_index=chunk_index,
        )
    else:
        decoded = processor.batch_decode(sequences, skip_special_tokens=True)

    if isinstance(decoded, str):
        return decoded.strip()
    return " ".join(part.strip() for part in decoded if isinstance(part, str) and part.strip())


def _wrap_alignment_output(raw_logits):
    """Ensure alignment outputs expose .word_timestamp_logits and .word_boundary_logits."""
    if hasattr(raw_logits, "word_timestamp_logits"):
        if not hasattr(raw_logits, "word_boundary_logits"):
            raw_logits["word_boundary_logits"] = None
            raw_logits.word_boundary_logits = None
        return raw_logits

    if isinstance(raw_logits, tuple) and len(raw_logits) == 2:
        return ModelOutput(
            word_timestamp_logits=raw_logits[0],
            word_boundary_logits=raw_logits[1],
        )

    if hasattr(raw_logits, "ndim") and raw_logits.ndim == 3:
        raw_logits = [raw_logits[i] for i in range(raw_logits.shape[0])]

    return ModelOutput(
        word_timestamp_logits=raw_logits,
        word_boundary_logits=None,
    )


def _compute_alignment_logits(
    asr_model,
    inputs,
    resolution: str = "10ms",
    abort_event: Optional[threading.Event] = None,
):
    """Compute 10ms or 80ms alignment outputs for standalone forced alignment or fallback."""
    _check_abort(abort_event, "alignment setup")
    if resolution == "80ms" and hasattr(asr_model, "get_word_timestamp_logits"):
        method = asr_model.get_word_timestamp_logits
    else:
        method = asr_model.get_alignment_logits

    params = inspect.signature(method).parameters

    call_kwargs = {}
    if "encoder_outputs" in params:
        _check_abort(abort_event, "alignment encoder")
        call_kwargs["encoder_outputs"] = asr_model.model.encoder(
            inputs.input_features,
            attention_mask=inputs.attention_mask,
            output_hidden_states=True,
        )
    _check_abort(abort_event, "alignment logits")
    if "input_features" in params:
        call_kwargs["input_features"] = inputs.input_features
    if "attention_mask" in params and getattr(inputs, "attention_mask", None) is not None:
        call_kwargs["attention_mask"] = inputs.attention_mask
    if "return_dict" in params:
        call_kwargs["return_dict"] = True

    raw_logits = method(**call_kwargs)
    _check_abort(abort_event, "alignment logits")
    return _wrap_alignment_output(raw_logits)


def _extract_alignment_from_generate_outputs(outputs):
    """Extract alignment outputs attached by generate(..., return_alignment_logits=True), if any."""
    if outputs is None:
        return None
    if hasattr(outputs, "alignment_logits") and outputs.alignment_logits is not None:
        return _wrap_alignment_output(outputs.alignment_logits)
    if hasattr(outputs, "word_timestamp_logits") and outputs.word_timestamp_logits is not None:
        return _wrap_alignment_output(outputs)
    return None


def _run_align_word_timestamps(
    processor,
    alignment_outputs,
    transcript_text: str,
    inputs,
    resolved_language: str,
):
    """Call processor.align_word_timestamps using exact CohereAsr v2 parameter names."""
    sig = inspect.signature(processor.align_word_timestamps)
    params = sig.parameters
    param_names = [name for name in params if name != "self"]

    alignment_outputs = _wrap_alignment_output(alignment_outputs)

    transcripts_arg = [transcript_text.strip()]
    attention_mask = getattr(inputs, "attention_mask", None)
    chunk_index = getattr(inputs, "audio_chunk_index", None)

    text_param_aliases = {
        "transcriptions",
        "transcripts",
        "transcript",
        "text",
        "texts",
        "target_text",
        "sentences",
    }
    output_param_aliases = {
        "alignment_logits",
        "outputs",
        "alignment_outputs",
        "model_outputs",
        "logits",
    }

    call_kwargs = {}
    matched_text = False
    matched_outputs = False

    for name in param_names:
        if name in text_param_aliases:
            call_kwargs[name] = transcripts_arg
            matched_text = True
        elif name in output_param_aliases:
            call_kwargs[name] = alignment_outputs
            matched_outputs = True
        elif name == "attention_mask":
            call_kwargs[name] = attention_mask
        elif name == "language":
            call_kwargs[name] = resolved_language
        elif name == "audio_chunk_index" and chunk_index is not None:
            call_kwargs[name] = chunk_index

    if matched_text and matched_outputs:
        return processor.align_word_timestamps(**call_kwargs)

    # Fallback if parameter names use unexpected identifiers
    first_two = param_names[:2]
    if len(first_two) >= 2 and (
        first_two[0] in text_param_aliases or first_two[1] in output_param_aliases
    ):
        pos_args = [transcripts_arg, alignment_outputs]
    else:
        pos_args = [alignment_outputs, transcripts_arg]

    extra_kwargs = {k: v for k, v in call_kwargs.items() if k not in first_two}
    return processor.align_word_timestamps(*pos_args, **extra_kwargs)


def _normalize_aligned_result(aligned_raw):
    """Normalize CohereAsr v1/v2 align_word_timestamps output into (words, unaligned_words, alignment_error)."""
    item = aligned_raw[0] if isinstance(aligned_raw, list) and len(aligned_raw) > 0 else aligned_raw

    unaligned_words = []
    alignment_error = None

    if isinstance(item, dict):
        unaligned_words = item.get("unaligned_words", [])
        alignment_error = item.get("alignment_error")
        raw_chunks = (
            item.get("chunks")
            or item.get("words")
            or item.get("word_timestamps")
            or []
        )
    elif isinstance(item, list):
        raw_chunks = item
    else:
        raw_chunks = []

    words = []
    for entry in raw_chunks:
        if not isinstance(entry, dict):
            continue
        word_text = entry.get("text") if "text" in entry else entry.get("word", "")
        if "timestamp" in entry and isinstance(entry["timestamp"], (list, tuple)) and len(entry["timestamp"]) >= 2:
            start, end = entry["timestamp"][0], entry["timestamp"][1]
        else:
            start = entry.get("start", 0.0)
            end = entry.get("end", start)
        words.append({
            "word": word_text,
            "start": float(start) if start is not None else 0.0,
            "end": float(end) if end is not None else 0.0,
        })

    return words, unaligned_words, alignment_error


def _extract_word_timestamps(
    processor,
    asr_model,
    inputs,
    transcript_text: str,
    resolved_language: str,
    resolution: str = "10ms",
    generate_outputs=None,
    abort_event: Optional[threading.Event] = None,
) -> list:
    """Align words using single-pass generate alignment logits (or encoder fallback)."""
    _check_abort(abort_event, "word timestamp alignment")
    if not transcript_text.strip():
        return []

    alignment_logits = _extract_alignment_from_generate_outputs(generate_outputs)
    if alignment_logits is None:
        with torch.inference_mode():
            alignment_logits = _compute_alignment_logits(
                asr_model,
                inputs,
                resolution=resolution,
                abort_event=abort_event,
            )

    _check_abort(abort_event, "word timestamp alignment")
    aligned_raw = _run_align_word_timestamps(
        processor,
        alignment_logits,
        transcript_text,
        inputs,
        resolved_language,
    )
    _check_abort(abort_event, "word timestamp alignment")
    words, _, _ = _normalize_aligned_result(aligned_raw)
    return words


def _supports_generate_kwarg(asr_model, kwarg_name: str) -> bool:
    """Check if model.generate() or generation_config supports a custom CohereAsr kwarg."""
    try:
        if kwarg_name in inspect.signature(asr_model.generate).parameters:
            return True
    except (TypeError, ValueError):
        pass
    gen_cfg = getattr(asr_model, "generation_config", None)
    return gen_cfg is not None and hasattr(gen_cfg, kwarg_name)


def _supports_generate_param(asr_model, param_name: str) -> bool:
    """Check if model.generate() accepts a standard HF parameter directly or via **kwargs."""
    try:
        params = inspect.signature(asr_model.generate).parameters
        if param_name in params:
            return True
        return any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    except (TypeError, ValueError):
        return False


def _ensure_requested_model(requested_model: Optional[str]) -> dict:
    """Switch active model if requested_model differs from currently loaded model."""
    target_id = _resolve_model_id(requested_model)
    if (
        ml_models.get("active_model_id") != target_id
        or "model" not in ml_models
        or "processor" not in ml_models
    ):
        return _load_model_into_memory(target_id, allow_fallback=True)
    return _build_model_load_result(target_id, target_id, False, None, None)


def _run_transcription_sync(
    tmp_path: str,
    filename: str,
    requested_model: Optional[str],
    language: str,
    transcript_mode: str,
    punctuation: bool,
    enable_words: bool,
    resolution: str,
    max_new_tokens: int,
    num_beams: int,
    temperature: float,
    repetition_penalty: float,
    job_id: str,
    abort_event: threading.Event,
):
    extra_wav_path = None
    aborted = False
    lock_acquired = False

    try:
        _check_abort(abort_event, "upload")
        _acquire_inference_lock(abort_event)
        lock_acquired = True
        _check_abort(abort_event, "model setup")

        load_info = _ensure_requested_model(requested_model)
        active_model_id = load_info["model"]
        processor = ml_models.get("processor")
        asr_model = ml_models.get("model")

        if not processor or not asr_model:
            raise HTTPException(status_code=503, detail="Model is not ready yet.")

        _check_abort(abort_event, "audio decoding")
        decodable_path, extra_wav_path = _prepare_decodable_audio(tmp_path)
        _check_abort(abort_event, "preprocessing")

        req_kwargs = _build_processor_kwargs(
            processor,
            language=language,
            transcript_mode=transcript_mode,
            punctuation=punctuation,
        )

        inputs = processor.apply_transcription_request(
            decodable_path,
            **req_kwargs,
        ).to(asr_model.device, dtype=asr_model.dtype)
        _check_abort(abort_event, "preprocessing")

        # Ensure generation_config has max_length=None so max_new_tokens never emits conflict warnings
        if getattr(asr_model, "generation_config", None) is not None:
            asr_model.generation_config.max_length = None

        # Cohere Transcribe 2 word alignment requires num_beams=1 (single sequence per chunk)
        effective_num_beams = 1 if enable_words else num_beams

        gen_kwargs = {
            "max_new_tokens": max_new_tokens,
            "num_beams": effective_num_beams,
            "repetition_penalty": repetition_penalty,
            "do_sample": temperature > 0.0,
        }
        if temperature > 0.0:
            gen_kwargs["temperature"] = temperature

        # Request alignment logits in the same forward pass when supported by generate()
        if enable_words:
            if resolution == "80ms" and _supports_generate_kwarg(asr_model, "return_word_timestamp_logits"):
                gen_kwargs["return_word_timestamp_logits"] = True
            elif _supports_generate_kwarg(asr_model, "return_alignment_logits"):
                gen_kwargs["return_alignment_logits"] = True

        # Attach token-level abort hook without polluting reported params dict
        call_gen_kwargs = dict(gen_kwargs)
        used_stopping_criteria = False
        if StoppingCriteriaList is not None and _supports_generate_param(asr_model, "stopping_criteria"):
            call_gen_kwargs["stopping_criteria"] = StoppingCriteriaList(
                [_AbortStoppingCriteria(abort_event)]
            )
            used_stopping_criteria = True

        _check_abort(abort_event, "token generation")
        with torch.inference_mode():
            try:
                outputs = asr_model.generate(**inputs, **call_gen_kwargs)
            except TypeError as te:
                if used_stopping_criteria and "stopping_criteria" in str(te):
                    _check_abort(abort_event, "token generation")
                    outputs = asr_model.generate(**inputs, **gen_kwargs)
                else:
                    raise

        _check_abort(abort_event, "decoding")
        text = _decode_all_chunks(processor, outputs, inputs)
        resolved_lang = _resolve_language(processor, language, outputs=outputs, fallback_text=text)

        words = (
            _extract_word_timestamps(
                processor,
                asr_model,
                inputs,
                text,
                resolved_language=resolved_lang,
                resolution=resolution,
                generate_outputs=outputs,
                abort_event=abort_event,
            )
            if enable_words
            else []
        )

        _check_abort(abort_event, "finalizing")
        audio_duration = _get_audio_duration(decodable_path)
        num_chunks = int(inputs.input_features.shape[0]) if hasattr(inputs, "input_features") else 1
        return text, words, gen_kwargs, num_chunks, resolved_lang, active_model_id, audio_duration, load_info

    except _JobAbortedError:
        aborted = True
        _log(f"[ABORT] Transcription job {job_id} aborted ({filename}).")
        raise
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        _remove_temp_file(extra_wav_path)
        _remove_temp_file(tmp_path)
        if aborted:
            _cleanup_cuda_after_abort()
        if lock_acquired:
            _inference_lock.release()


async def _run_transcription(
    request: Request,
    file: UploadFile,
    requested_model: Optional[str],
    language: str,
    transcript_mode: str,
    punctuation: bool,
    enable_words: bool,
    resolution: str,
    max_new_tokens: int,
    num_beams: int,
    temperature: float,
    repetition_penalty: float,
    raw_job_id: Optional[str] = None,
):
    job_id = _normalize_job_id(raw_job_id)
    filename = file.filename or "audio.wav"
    abort_event = _register_job(job_id, "transcribe", filename)
    suffix = os.path.splitext(filename)[1] or ".wav"
    tmp_path = None
    handed_off = False

    try:
        _check_abort(abort_event, "upload")
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(await file.read())
            tmp_path = tmp.name

        _check_abort(abort_event, "upload")

        task = asyncio.create_task(
            asyncio.to_thread(
                _run_transcription_sync,
                tmp_path,
                filename,
                requested_model,
                language,
                transcript_mode,
                punctuation,
                enable_words,
                resolution,
                max_new_tokens,
                num_beams,
                temperature,
                repetition_penalty,
                job_id,
                abort_event,
            )
        )
        handed_off = True
        result = await _await_job_with_disconnect_watch(request, job_id, abort_event, task)
        return job_id, result
    finally:
        if not handed_off:
            _remove_temp_file(tmp_path)
        _unregister_job(job_id)


def _aborted_response(job_id: str, exc: _JobAbortedError) -> JSONResponse:
    return JSONResponse(
        status_code=499,
        content={
            "status": "aborted",
            "job_id": job_id,
            "detail": str(exc) or "Job aborted.",
        },
        headers={"X-Job-Id": job_id},
    )


@app.post("/transcribe")
async def transcribe_audio(
    request: Request,
    file: UploadFile = File(...),
    model: Optional[str] = Form(None),
    language: str = Form("auto"),
    transcript_mode: str = Form("verbatim"),
    punctuation: bool = Form(True),
    word_timestamps: bool = Form(False),
    resolution: str = Form("10ms"),
    max_new_tokens: int = Form(512),
    num_beams: int = Form(1),
    temperature: float = Form(0.0),
    repetition_penalty: float = Form(1.0),
    job_id: Optional[str] = Form(None),
):
    resolved_job_id = _normalize_job_id(job_id)
    try:
        resolved_job_id, result = await _run_transcription(
            request,
            file,
            model,
            language,
            transcript_mode,
            punctuation,
            word_timestamps,
            resolution,
            max_new_tokens,
            num_beams,
            temperature,
            repetition_penalty,
            raw_job_id=resolved_job_id,
        )
    except _JobAbortedError as exc:
        return _aborted_response(resolved_job_id, exc)

    text, words, gen_kwargs, num_chunks, resolved_lang, active_model_id, audio_duration, load_info = result
    payload = {
        "status": "success",
        "mode": "transcribe",
        "model": active_model_id,
        "device": load_info["device"],
        "filename": file.filename,
        "language": resolved_lang,
        "transcript_mode": transcript_mode,
        "punctuation": punctuation,
        "duration": audio_duration,
        "chunks_processed": num_chunks,
        "params": gen_kwargs,
        "text": text,
        "words": words,
    }
    fallback_payload = _format_fallback_payload(load_info)
    if fallback_payload:
        payload["model_fallback"] = fallback_payload
    return JSONResponse(
        content=payload,
        headers=_build_response_headers(resolved_job_id, load_info),
    )


@app.post("/v2/audio/transcriptions")
async def transcribe_v2_compatible(
    request: Request,
    file: UploadFile = File(...),
    model: Optional[str] = Form(None),
    language: str = Form("auto"),
    transcript_mode: str = Form("verbatim"),
    punctuation: bool = Form(True),
    response_format: str = Form("verbose_json"),
    timestamp_granularities: Optional[List[str]] = Form(None, alias="timestamp_granularities[]"),
    word_timestamps: bool = Form(False),
    resolution: str = Form("10ms"),
    max_new_tokens: int = Form(512),
    num_beams: int = Form(1),
    temperature: float = Form(0.0),
    repetition_penalty: float = Form(1.0),
    job_id: Optional[str] = Form(None),
):
    enable_words = word_timestamps or (
        timestamp_granularities is not None and "word" in timestamp_granularities
    )
    resolved_job_id = _normalize_job_id(job_id)
    try:
        resolved_job_id, result = await _run_transcription(
            request,
            file,
            model,
            language,
            transcript_mode,
            punctuation,
            enable_words,
            resolution,
            max_new_tokens,
            num_beams,
            temperature,
            repetition_penalty,
            raw_job_id=resolved_job_id,
        )
    except _JobAbortedError as exc:
        return _aborted_response(resolved_job_id, exc)

    text, words, _, num_chunks, resolved_lang, active_model_id, audio_duration, load_info = result
    resp_headers = _build_response_headers(resolved_job_id, load_info)

    if response_format == "text":
        return PlainTextResponse(content=text, headers=resp_headers)

    if response_format == "json":
        return JSONResponse(content={"text": text}, headers=resp_headers)

    payload = {
        "status": "success",
        "mode": "transcribe",
        "task": "transcribe",
        "model": active_model_id,
        "device": load_info["device"],
        "filename": file.filename,
        "language": resolved_lang,
        "transcript_mode": transcript_mode,
        "punctuation": punctuation,
        "duration": audio_duration,
        "chunks_processed": num_chunks,
        "text": text,
        "words": words,
    }
    fallback_payload = _format_fallback_payload(load_info)
    if fallback_payload:
        payload["model_fallback"] = fallback_payload
    return JSONResponse(content=payload, headers=resp_headers)


def _run_align_sync(
    tmp_path: str,
    filename: str,
    transcript: str,
    requested_model: Optional[str],
    language: str,
    resolution: str,
    job_id: str,
    abort_event: threading.Event,
):
    extra_wav_path = None
    aborted = False
    lock_acquired = False

    try:
        _check_abort(abort_event, "upload")
        _acquire_inference_lock(abort_event)
        lock_acquired = True
        _check_abort(abort_event, "model setup")

        load_info = _ensure_requested_model(requested_model)
        active_model_id = load_info["model"]
        processor = ml_models.get("processor")
        asr_model = ml_models.get("model")

        if not processor or not asr_model:
            raise HTTPException(status_code=503, detail="Model is not ready yet.")

        _check_abort(abort_event, "audio decoding")
        decodable_path, extra_wav_path = _prepare_decodable_audio(tmp_path)
        _check_abort(abort_event, "preprocessing")

        audio_duration = _get_audio_duration(decodable_path)
        req_kwargs = _build_processor_kwargs(processor, language=language)
        inputs = processor.apply_transcription_request(decodable_path, **req_kwargs).to(
            asr_model.device, dtype=asr_model.dtype
        )
        _check_abort(abort_event, "alignment encoder")

        with torch.inference_mode():
            alignment_logits = _compute_alignment_logits(
                asr_model,
                inputs,
                resolution=resolution,
                abort_event=abort_event,
            )

        _check_abort(abort_event, "word timestamp alignment")
        resolved_lang = _resolve_language(processor, language, fallback_text=transcript)
        aligned_raw = _run_align_word_timestamps(
            processor,
            alignment_logits,
            transcript,
            inputs,
            resolved_lang,
        )
        _check_abort(abort_event, "finalizing")
        words, unaligned_words, alignment_error = _normalize_aligned_result(aligned_raw)

        payload = {
            "status": "success",
            "mode": "align",
            "model": active_model_id,
            "device": load_info["device"],
            "filename": filename,
            "language": resolved_lang,
            "resolution": resolution,
            "duration": audio_duration,
            "text": transcript.strip(),
            "words": words,
            "unaligned_words": unaligned_words,
            "alignment_error": alignment_error,
        }
        fallback_payload = _format_fallback_payload(load_info)
        if fallback_payload:
            payload["model_fallback"] = fallback_payload
        return payload, load_info

    except _JobAbortedError:
        aborted = True
        _log(f"[ABORT] Alignment job {job_id} aborted ({filename}).")
        raise
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        _remove_temp_file(extra_wav_path)
        _remove_temp_file(tmp_path)
        if aborted:
            _cleanup_cuda_after_abort()
        if lock_acquired:
            _inference_lock.release()


@app.post("/align")
async def forced_align_audio(
    request: Request,
    file: UploadFile = File(...),
    transcript: str = Form(...),
    model: Optional[str] = Form(None),
    language: str = Form("auto"),
    resolution: str = Form("10ms"),
    job_id: Optional[str] = Form(None),
):
    if not transcript.strip():
        raise HTTPException(status_code=400, detail="Reference transcript cannot be empty.")

    resolved_job_id = _normalize_job_id(job_id)
    filename = file.filename or "audio.wav"
    abort_event = _register_job(resolved_job_id, "align", filename)
    suffix = os.path.splitext(filename)[1] or ".wav"
    tmp_path = None
    handed_off = False

    try:
        _check_abort(abort_event, "upload")
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(await file.read())
            tmp_path = tmp.name

        _check_abort(abort_event, "upload")

        task = asyncio.create_task(
            asyncio.to_thread(
                _run_align_sync,
                tmp_path,
                filename,
                transcript,
                model,
                language,
                resolution,
                resolved_job_id,
                abort_event,
            )
        )
        handed_off = True
        payload, load_info = await _await_job_with_disconnect_watch(request, resolved_job_id, abort_event, task)
        return JSONResponse(content=payload, headers=_build_response_headers(resolved_job_id, load_info))
    except _JobAbortedError as exc:
        return _aborted_response(resolved_job_id, exc)
    finally:
        if not handed_off:
            _remove_temp_file(tmp_path)
        _unregister_job(resolved_job_id)
