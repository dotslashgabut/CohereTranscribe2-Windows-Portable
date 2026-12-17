import gc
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
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, PlainTextResponse, Response
from pydantic import BaseModel
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor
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

ml_models = {
    "active_model_id": DEFAULT_MODEL_ID,
    "loading": False,
}
_model_lock = threading.Lock()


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


def _load_model_into_memory(target_model_id: str):
    """Thread-safe model loader/switcher that unloads the previous model before loading the target."""
    with _model_lock:
        if (
            ml_models.get("active_model_id") == target_model_id
            and "model" in ml_models
            and "processor" in ml_models
        ):
            return

        ml_models["loading"] = True
        try:
            cached = _is_model_cached(target_model_id)
            online_now = False if cached else _can_reach_hf_hub()

            if not cached and not online_now:
                raise RuntimeError(
                    f"Model '{target_model_id}' is not cached in '{HF_CACHE_DIR}' and no internet connection was detected. "
                    "Connect to the internet or run download_model_2b.bat first."
                )

            # Use local_files_only=True whenever cached so offline/online runs never stall on Hub API retries
            use_local_only = cached or (not online_now)
            _set_runtime_offline(use_local_only)

            # Release previous model from VRAM/RAM before loading another model
            old_model = ml_models.pop("model", None)
            old_proc = ml_models.pop("processor", None)
            del old_model, old_proc
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            use_cuda = torch.cuda.is_available()
            device = "cuda" if use_cuda else "cpu"
            dtype = torch.float16 if use_cuda else torch.float32

            mode_label = "offline/local cache" if use_local_only else "online Hub download"
            load_t0 = time.perf_counter()
            _log(f"[5/5] Loading {target_model_id} on {device} ({dtype}) [{mode_label}]...")

            processor = AutoProcessor.from_pretrained(
                target_model_id,
                local_files_only=use_local_only,
            )
            model = AutoModelForSpeechSeq2Seq.from_pretrained(
                target_model_id,
                dtype=dtype,
                local_files_only=use_local_only,
            ).to(device)

            # Clear default max_length=512 from generation_config so max_new_tokens does not emit warnings
            if getattr(model, "generation_config", None) is not None:
                model.generation_config.max_length = None

            ml_models["processor"] = processor
            ml_models["model"] = model
            ml_models["active_model_id"] = target_model_id
            _log(f"      -> Model ready: {target_model_id} on {device} in {time.perf_counter() - load_t0:.1f}s!")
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
    _load_model_into_memory(DEFAULT_MODEL_ID)
    _log("Server ready! Opening http://127.0.0.1:8000 ...")
    threading.Thread(target=_open_browser_when_ready, daemon=True).start()
    yield
    ml_models.clear()


app = FastAPI(title="Cohere Transcribe 2 Local API", lifespan=lifespan)

# Enable CORS so local index.html (file:// or localhost) can access this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class SwitchModelRequest(BaseModel):
    model: str = NANO_MODEL_ID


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
    ready = "model" in ml_models and "processor" in ml_models and not ml_models.get("loading", False)
    device = str(ml_models["model"].device) if "model" in ml_models else "none"
    active_model = ml_models.get("active_model_id", DEFAULT_MODEL_ID)
    return {
        "status": "ready" if ready else "loading",
        "device": device,
        "model": active_model,
        "default_model": NANO_MODEL_ID,
        "offline": IS_OFFLINE,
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


@app.post("/models/switch")
async def switch_model(req: SwitchModelRequest):
    target_model_id = _resolve_model_id(req.model)
    try:
        _load_model_into_memory(target_model_id)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to load {target_model_id}: {e}")

    device = str(ml_models["model"].device) if "model" in ml_models else "none"
    return {
        "status": "ready",
        "model": target_model_id,
        "device": device,
        "cached": _is_model_cached(target_model_id),
        "offline": IS_OFFLINE,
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


def _compute_alignment_logits(asr_model, inputs, resolution: str = "10ms"):
    """Compute 10ms or 80ms alignment outputs for standalone forced alignment or fallback."""
    if resolution == "80ms" and hasattr(asr_model, "get_word_timestamp_logits"):
        method = asr_model.get_word_timestamp_logits
    else:
        method = asr_model.get_alignment_logits

    params = inspect.signature(method).parameters

    call_kwargs = {}
    if "encoder_outputs" in params:
        call_kwargs["encoder_outputs"] = asr_model.model.encoder(
            inputs.input_features,
            attention_mask=inputs.attention_mask,
            output_hidden_states=True,
        )
    if "input_features" in params:
        call_kwargs["input_features"] = inputs.input_features
    if "attention_mask" in params and getattr(inputs, "attention_mask", None) is not None:
        call_kwargs["attention_mask"] = inputs.attention_mask
    if "return_dict" in params:
        call_kwargs["return_dict"] = True

    raw_logits = method(**call_kwargs)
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
) -> list:
    """Align words using single-pass generate alignment logits (or encoder fallback)."""
    if not transcript_text.strip():
        return []

    alignment_logits = _extract_alignment_from_generate_outputs(generate_outputs)
    if alignment_logits is None:
        with torch.inference_mode():
            alignment_logits = _compute_alignment_logits(asr_model, inputs, resolution=resolution)

    aligned_raw = _run_align_word_timestamps(
        processor,
        alignment_logits,
        transcript_text,
        inputs,
        resolved_language,
    )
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


def _ensure_requested_model(requested_model: Optional[str]) -> str:
    """Switch active model if requested_model differs from currently loaded model."""
    target_id = _resolve_model_id(requested_model)
    if ml_models.get("active_model_id") != target_id or "model" not in ml_models:
        _load_model_into_memory(target_id)
    return target_id


async def _run_transcription(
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
):
    active_model_id = _ensure_requested_model(requested_model)
    processor = ml_models.get("processor")
    asr_model = ml_models.get("model")

    if not processor or not asr_model:
        raise HTTPException(status_code=503, detail="Model is not ready yet.")

    suffix = os.path.splitext(file.filename or "audio.wav")[1] or ".wav"
    tmp_path = None
    extra_wav_path = None

    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(await file.read())
            tmp_path = tmp.name

        decodable_path, extra_wav_path = _prepare_decodable_audio(tmp_path)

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

        with torch.inference_mode():
            outputs = asr_model.generate(**inputs, **gen_kwargs)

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
            )
            if enable_words
            else []
        )

        audio_duration = _get_audio_duration(decodable_path)
        num_chunks = int(inputs.input_features.shape[0]) if hasattr(inputs, "input_features") else 1
        return text, words, gen_kwargs, num_chunks, resolved_lang, active_model_id, audio_duration

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        if extra_wav_path and os.path.exists(extra_wav_path):
            os.remove(extra_wav_path)
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)


@app.post("/transcribe")
async def transcribe_audio(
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
):
    text, words, gen_kwargs, num_chunks, resolved_lang, active_model_id, audio_duration = await _run_transcription(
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
    )
    return {
        "status": "success",
        "mode": "transcribe",
        "model": active_model_id,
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


@app.post("/v2/audio/transcriptions")
async def transcribe_v2_compatible(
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
):
    enable_words = word_timestamps or (
        timestamp_granularities is not None and "word" in timestamp_granularities
    )
    text, words, _, num_chunks, resolved_lang, active_model_id, audio_duration = await _run_transcription(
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
    )

    if response_format == "text":
        return PlainTextResponse(content=text)

    if response_format == "json":
        return {"text": text}

    return {
        "status": "success",
        "mode": "transcribe",
        "task": "transcribe",
        "model": active_model_id,
        "filename": file.filename,
        "language": resolved_lang,
        "transcript_mode": transcript_mode,
        "punctuation": punctuation,
        "duration": audio_duration,
        "chunks_processed": num_chunks,
        "text": text,
        "words": words,
    }


@app.post("/align")
async def forced_align_audio(
    file: UploadFile = File(...),
    transcript: str = Form(...),
    model: Optional[str] = Form(None),
    language: str = Form("auto"),
    resolution: str = Form("10ms"),
):
    active_model_id = _ensure_requested_model(model)
    processor = ml_models.get("processor")
    asr_model = ml_models.get("model")

    if not processor or not asr_model:
        raise HTTPException(status_code=503, detail="Model is not ready yet.")

    if not transcript.strip():
        raise HTTPException(status_code=400, detail="Reference transcript cannot be empty.")

    suffix = os.path.splitext(file.filename or "audio.wav")[1] or ".wav"
    tmp_path = None
    extra_wav_path = None

    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(await file.read())
            tmp_path = tmp.name

        decodable_path, extra_wav_path = _prepare_decodable_audio(tmp_path)
        audio_duration = _get_audio_duration(decodable_path)

        req_kwargs = _build_processor_kwargs(processor, language=language)
        inputs = processor.apply_transcription_request(decodable_path, **req_kwargs).to(
            asr_model.device, dtype=asr_model.dtype
        )

        with torch.inference_mode():
            alignment_logits = _compute_alignment_logits(asr_model, inputs, resolution=resolution)

        resolved_lang = _resolve_language(processor, language, fallback_text=transcript)
        aligned_raw = _run_align_word_timestamps(
            processor,
            alignment_logits,
            transcript,
            inputs,
            resolved_lang,
        )
        words, unaligned_words, alignment_error = _normalize_aligned_result(aligned_raw)

        return {
            "status": "success",
            "mode": "align",
            "model": active_model_id,
            "filename": file.filename,
            "language": resolved_lang,
            "resolution": resolution,
            "duration": audio_duration,
            "text": transcript.strip(),
            "words": words,
            "unaligned_words": unaligned_words,
            "alignment_error": alignment_error,
        }

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        if extra_wav_path and os.path.exists(extra_wav_path):
            os.remove(extra_wav_path)
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)
