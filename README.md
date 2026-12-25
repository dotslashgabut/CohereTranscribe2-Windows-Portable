# Cohere Transcribe 2 — Portable Local Package

A self-contained Windows portable application for running **Cohere Transcribe 2.0 Nano (450M)** and **Cohere Transcribe 2.0 (2B)** locally on your PC—**100% offline or online**—with zero global Python installation required.

Everything runs on `127.0.0.1` so your audio files, transcripts, and lyrics never leave your machine. The package bundles a FastAPI local backend, a polished **Local Studio** web interface (`index.html`), and a minimal developer **API Sample Client** (`cohere_local_api_sample.html`).

---

## About the App

**Cohere Transcribe 2 — Portable Local Package** wraps Cohere's open-weight **Transcribe 2** speech recognition (ASR) model family (released December 2026 under the **Apache 2.0** license) into an isolated, ready-to-run Windows folder:

* **100% Local & Private:** Audio decoding, transcription, and forced alignment execute on your own GPU or CPU. After the models are downloaded once into `models\`, the app works completely offline.
* **Isolated Portable Python:** Uses Windows Embeddable Python 3.12.9 inside `python\` with `PYTHONNOUSERSITE=1` and cleared `PYTHONPATH`, preventing conflicts with any existing Python, Conda, or PyTorch installations on your PC.
* **Two Built-In Workflows:**
  1. **Transcribe:** Speech-to-text from recorded audio with optional automatic language detection, `verbatim` or `clean` styling, auto-punctuation, and word-level timestamps.
  2. **Forced Align:** Aligns an exact reference transcript or lyrics text onto your audio, preserving your manual line breaks when exporting subtitles or lyrics.
* **Ready-to-Use Caption & Lyric Exports:** Generate `.TXT`, `.JSON`, `.SRT`, `.VTT`, `.ASS` (karaoke `\kf` sweep tags), `.LRC`, `.ELRC` (word-synced enhanced LRC), and `.TTML` (Apple Music / iTunes word-timed XML) right in the browser.
* **Open Local API:** Exposes REST endpoints—including an OpenAI/v2-compatible `/v2/audio/transcriptions` route—so other local tools, scripts, or lyric video editors can connect directly.

### Model Comparison

Both models share the same FastConformer-based encoder-decoder architecture (`+RoPE`, `RMSNorm`, `SwiGLU`, GQA decoder, and Bayes Risk CTC timestamp head) and support the exact same API endpoints and 14 languages:

| Model ID | Parameters | Weight Footprint | Best For |
| :--- | :--- | :--- | :--- |
| `CohereLabs/cohere-transcribe-2.0-nano` *(default)* | ~450M (456M) | ~0.9 GB | Fast local inference on laptops/consumer GPUs, limited VRAM, high throughput. |
| `CohereLabs/cohere-transcribe-2.0` | 2B | ~4.3 GB | Maximum accuracy on noisy/far-field recordings, accented speech, and code-switching. |

You can switch between Nano and 2B on the fly from the UI dropdown or via `POST /models/switch`. Only one model is held in RAM/VRAM at a time—the previous model is unloaded and GPU memory is cleared automatically before loading the next.

### Supported Languages (14)

Both models support automatic language detection (`auto`) as well as explicit language selection across 14 languages:

* **European (9):** English (`en`), French (`fr`), German (`de`), Italian (`it`), Spanish (`es`), Portuguese (`pt`), Greek (`el`), Dutch (`nl`), Polish (`pl`)
* **APAC (4):** Mandarin Chinese (`zh`), Japanese (`ja`), Korean (`ko`), Vietnamese (`vi`)
* **MENA (1):** Arabic (`ar`)

### Known Model Limitations

These limits come from the underlying Cohere Transcribe 2 models (not the portable wrapper):

* **Recorded Audio Only (No Native Streaming):** Audio is processed in 30-second chunks after upload, not live microphone streaming.
* **No Speaker Diarization:** The models do not output speaker labels (`Speaker 1`, `Speaker 2`); combine with an external diarization tool if needed.
* **No Speech Translation:** Audio is transcribed in its spoken language rather than translated to another language.
* **No Prompting or Custom Vocabulary:** Free-form text prompts and hotword/vocabulary biasing lists are not supported.
* **Word Timestamp Evaluation Scope:** Cohere reports evaluating word-level timestamp precision on English, French, and Dutch; other languages are supported and may benefit from visual review in the playback UI.

---

## Core Features

### Local Studio Web UI (`index.html`, served at `/`)
* Neutral Obsidian Dark & Light theme switcher (saved in `localStorage`).
* Drag-and-drop audio upload supporting `.wav`, `.flac`, `.ogg`, `.opus`, `.m4a`, `.mp3`, `.aac`, `.mp4`, and `.webm`.
* Custom Studio audio deck with scrubber timeline, `-2s` / `+2s` skip buttons, playback speed (`0.5x`–`2.0x`), mute toggle, line timestamp overlay, and auto-scroll following active playback.
* Click any word in the interactive transcript to seek and play from that exact timestamp.
* Segmented **Transcribe** / **Forced Align** workflows with live line/word counts and collapsible **Advanced Settings** (`max_new_tokens`, `num_beams`, `temperature`, `repetition_penalty`, line-break pause gap, max words per line).
* Output switcher (**Interactive**, **Plain Text**, **JSON**) plus one-click copy and export for all 8 file formats.
* Keyboard shortcuts: `Space` plays/pauses audio; `Left` / `Right` arrows seek `-2s` / `+2s`.

### API Sample Client (`cohere_local_api_sample.html`, served at `/sample` or opened via `file://`)
* Lightweight single-file client designed for testing endpoints and integrating with external apps.
* Matches the neutral Obsidian Dark / Light aesthetic with saved preference.
* Includes drag-and-drop upload, speed control, live elapsed request timer, `AbortController` cancel button, response format selector (`verbose_json`, `json`, `text`), word match highlighting, auto-scroll, Raw JSON inspector, and a **live `cURL` command generator** reflecting your current settings.
* Clipboard copy fallback works even when opened directly from disk (`file://`).
* Keyboard shortcuts: `Ctrl+Enter` / `Cmd+Enter` runs the active request; `Space` plays/pauses audio when not typing.

### Universal Audio Decoding
Files readable natively by `libsoundfile` (`.wav`, `.flac`, `.ogg`) are passed straight to the processor. Other containers (`.m4a`, `.mp4`, `.aac`, `.mp3`, `.webm`) are automatically converted to 16 kHz mono PCM WAV in this fallback order:
1. **PyAV (`av`)** — Bundled FFmpeg libraries, zero external DLL setup needed.
2. **`ffmpeg.exe`** — Checked in app root, `bin\`, `python\`, then system `PATH`.
3. **`torchaudio`** — Fallback loader and resampler.

### Export Formats

| Category | Format | Notes |
| :--- | :--- | :--- |
| Text & Data | `.TXT`, `.JSON`, Copy | Plain text respects configured line breaks or preserved alignment lines; JSON stores the raw API payload (includes `"duration"` in seconds). |
| Subtitles | `.SRT`, `.VTT` | Standard SubRip and WebVTT cue blocks grouped by pause gap and max words per line (or manual lines in Forced Align mode). |
| Karaoke Subtitles | `.ASS` | Advanced SubStation Alpha (1920x1080 default style) with per-word `\kf` sweep durations in centiseconds. |
| Lyrics | `.LRC`, `.ELRC`, `.TTML` | Line-synced LRC and enhanced word-synced `<MM:SS.xx>` LRC (both include standard `[length:MM:SS]` duration tag when track length is known), plus refined Apple Music / W3C-compatible word-timed TTML (`<ttm:agent>`, `<ttm:desc>`, full `<body dur>`, multi-`<div>` stanza/silence grouping, `<span ttm:role="x-bg">` background vocals, monotonic integer-ms sanitization, XML 1.0 control-char cleanup, and smart CJK spacing). |

---

## System Requirements

* **OS:** Windows 10 / 11 (64-bit).
* **GPU (Recommended):** NVIDIA GPU with CUDA 12.4-compatible drivers. Automatically runs in `float16` on CUDA.
  * Nano (450M) fits easily on modest GPUs (4 GB+ VRAM recommended for comfortable headroom).
  * 2.0 (2B) works best on 6–8 GB+ VRAM GPUs.
* **CPU Fallback:** If no CUDA GPU is detected, the server automatically falls back to CPU (`float32`), which works accurately at slower speeds.
* **RAM & Disk:** 8 GB+ RAM recommended (16 GB+ recommended for 2B); ~5–8 GB free disk space for `python\` (PyTorch + dependencies) plus ~0.9 GB for Nano and ~4.3 GB for 2B in `models\`.
* **Internet:** Required only once for `setup_portable.bat`, initial model downloads, or `install_m4a_support.bat`.

---

## Package Contents

| File | Purpose |
| :--- | :--- |
| `start.bat` | Launches the isolated portable FastAPI server (Nano default) with unbuffered startup logs and opens `http://127.0.0.1:8000`. |
| `setup_portable.bat` | Freshly installs isolated Windows Embeddable Python 3.12.9, pip, PyTorch (CUDA 12.4), Transformers (`>=5.27.0`), PyAV, and FastAPI into `python\`. |
| `download_model_2b.bat` | Pre-downloads **Cohere Transcribe 2.0 (2B)** (~4.3 GB) into `models\` for offline switching. |
| `install_m4a_support.bat` | Installs **PyAV (`av`)** into an existing `python\` folder to enable `.m4a` / `.mp3` / `.aac` / `.mp4` / `.webm` decoding. |
| `server.py` | FastAPI backend handling offline auto-detection, timed boot logs, thread-safe model switching, universal audio decoding, transcription, and forced alignment. |
| `index.html` | Primary **Cohere Transcribe 2 — Local Studio** Web UI served at `/`. |
| `cohere_local_api_sample.html` | Standalone developer API sample client (accessible at `/sample` or via `file://`). |
| `README.md` | Full application guide, API reference, troubleshooting, and changelog. |

*(Created automatically alongside these files: `python\` for the isolated runtime and `models\` for Hugging Face and PyTorch caches. When upgrading from an earlier zip, extract over the existing folder without deleting `python\` or `models\`.)*

---

## Quick Start

### First-Time Setup (Online)
1. Extract this zip into a folder (avoid deeply nested paths or cloud-sync folders like OneDrive for best DLL loading speed).
2. Double-click **`setup_portable.bat`** once to download Python 3.12.9 and all packages into `python\`.
3. *(Optional)* Double-click **`download_model_2b.bat`** to cache the higher-accuracy 2B model (~4.3 GB) for offline use.
4. *(Upgrading an older `python\` folder without PyAV?)* Run **`install_m4a_support.bat`** once while online.

### Daily Usage
1. Double-click **`start.bat`**.
2. Watch the startup progress steps `[1/5]`–`[5/5]` (**10–30 seconds** on cold boot is normal on Windows while PyTorch/CUDA DLLs and model weights load):
   * `[1/5]` Checking Hugging Face Hub reachability (bounded timeout, ~1.2s max)
   * `[2/5]` Importing NumPy, SoundFile & PyTorch (slowest step on cold boot)
   * `[3/5]` Importing FastAPI & Transformers
   * `[4/5]` Starting Uvicorn lifespan & preparing the default model
   * `[5/5]` Loading model weights into RAM/VRAM
3. Your browser opens automatically at `http://127.0.0.1:8000` (Local Studio UI).
4. Optional: visit `http://127.0.0.1:8000/sample` or double-click `cohere_local_api_sample.html` for the API Sample Client.
5. To launch directly with the **2B** model from Command Prompt:
   ```bat
   start.bat 2b
   ```
   *(Or pass the full ID: `start.bat CohereLabs/cohere-transcribe-2.0`.)*

---

## Local API Reference

Base URL: `http://127.0.0.1:8000` (CORS enabled for `localhost` / `127.0.0.1` on any port, `file://` (`Origin: null`), and any origins set via `COHERE_CORS_ORIGINS`).

### Endpoints

| Method | Path | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Serves `index.html` (Local Studio UI). |
| `GET` | `/sample` | Serves `cohere_local_api_sample.html` (API Sample Client). |
| `GET` | `/health` | Returns readiness status (`ready`/`loading`/`error`), active device (`cuda`/`cpu`), active model, offline flag, `active_jobs` count, `last_fallback`, `last_error`, and cache status for both models. |
| `POST` | `/models/switch` | Thread-safe model swap in RAM/VRAM with automatic fallback to Nano (CUDA, then CPU) on failure. JSON body: `{"model": "CohereLabs/cohere-transcribe-2.0", "allow_fallback": true}` (aliases: `nano`, `2b`, `2.0`). |
| `POST` | `/transcribe` | Multipart transcription returning full verbose JSON metadata including effective `params`. |
| `POST` | `/v2/audio/transcriptions` | OpenAI/v2-compatible multipart transcription supporting `response_format` (`verbose_json`, `json`, `text`) and `timestamp_granularities[]`. |
| `POST` | `/align` | Forced alignment mapping a user-supplied reference `transcript` onto an uploaded audio file. |
| `POST` | `/abort` | Signals true server-side abort for a running job (`{"job_id": "..."}` JSON, `?job_id=...` query, or form field); omit `job_id` to abort all active jobs. |
| `GET` | `/jobs` | Lists currently active transcription/alignment jobs (`job_id`, `mode`, `filename`, `elapsed_sec`, `abort_requested`). |

### Common Multipart Form Parameters

| Field | Default | Description |
| :--- | :--- | :--- |
| `file` | *(required)* | Audio file upload. |
| `model` | Active model | Alias (`nano`, `2b`, `2.0`) or full HF repo ID. Auto-switches model if different from the currently loaded one. |
| `language` | `auto` | `auto` or one of: `en`, `ja`, `ko`, `zh`, `vi`, `ar`, `de`, `fr`, `es`, `it`, `pt`, `nl`, `pl`, `el`. |
| `transcript_mode` | `verbatim` | `verbatim` (as spoken) or `clean` (cleaned phrasing). |
| `punctuation` | `true` | Include automatic punctuation and casing. |
| `word_timestamps` | `false` *(UI: `true`)* | Return per-word `{word, start, end}` timing array. Automatically forces `num_beams=1`. |
| `resolution` | `10ms` | `10ms` (high precision, CTC + boundary head) or `80ms` (faster). |
| `max_new_tokens` | `512` | Max generated tokens per 30-second audio chunk. |
| `num_beams` | `1` | Beam search width (overridden to `1` when `word_timestamps=true`). |
| `temperature` | `0.0` | Greedy decoding when `0.0`; enables sampling when `> 0.0`. |
| `repetition_penalty` | `1.0` | Token repetition penalty (`>= 1.0` discourages repeats). |
| `response_format` | `verbose_json` | `/v2/audio/transcriptions` only: `verbose_json`, `json`, or `text`. |
| `timestamp_granularities[]` | *(optional)* | `/v2/audio/transcriptions` only: pass `word` to enable word timestamps. |
| `transcript` | *(required on `/align`)* | Exact reference transcript or lyrics text to align. |
| `job_id` | Auto-generated | Optional client-supplied ID (also returned in `X-Job-Id` header) used with `POST /abort` to stop a specific job. |

### Example `curl` Requests

**Transcribe with word timestamps:**
```bash
curl -X POST "http://127.0.0.1:8000/v2/audio/transcriptions" \
  -F "file=@sample.m4a" \
  -F "model=CohereLabs/cohere-transcribe-2.0-nano" \
  -F "language=auto" \
  -F "transcript_mode=verbatim" \
  -F "punctuation=true" \
  -F "word_timestamps=true" \
  -F "resolution=10ms" \
  -F "response_format=verbose_json"
```

**Forced alignment (preserving line breaks):**
```bash
curl -X POST "http://127.0.0.1:8000/align" \
  -F "file=@song.mp3" \
  -F "language=en" \
  -F "resolution=10ms" \
  -F "transcript=First line of lyrics
Second line of lyrics"
```

**Abort active job (or omit body to abort all):**
```bash
curl -X POST "http://127.0.0.1:8000/abort" \
  -H "Content-Type: application/json" \
  -d "{\"job_id\": \"your_job_id\"}"
```

**Switch active model:**
```bash
curl -X POST "http://127.0.0.1:8000/models/switch" \
  -H "Content-Type: application/json" \
  -d "{\"model\": \"2b\"}"
```

### Example JSON Response

```json
{
  "status": "success",
  "mode": "transcribe",
  "task": "transcribe",
  "model": "CohereLabs/cohere-transcribe-2.0-nano",
  "filename": "sample.m4a",
  "language": "en",
  "transcript_mode": "verbatim",
  "punctuation": true,
  "duration": 14.28,
  "chunks_processed": 1,
  "text": "Hello world.",
  "words": [
    { "word": "Hello", "start": 0.12, "end": 0.48 },
    { "word": "world.", "start": 0.52, "end": 0.96 }
  ]
}
```

---

## Environment Variables

| Variable | Default | Description |
| :--- | :--- | :--- |
| `COHERE_DEFAULT_MODEL` | `CohereLabs/cohere-transcribe-2.0-nano` | Startup model (`nano`, `2b`, `2.0`, or full HF repo ID; case-insensitive). |
| `COHERE_CORS_ORIGINS` | Empty | Optional comma-separated extra browser origins allowed by CORS (origin only, no path or trailing slash; e.g. `https://yourname.github.io`). |
| `HF_HOME` | `%~dp0models` | Portable Hugging Face cache directory. |
| `TORCH_HOME` | `%~dp0models\torch` | Portable PyTorch cache directory. |
| `HF_HUB_OFFLINE` | Auto-detected | Set to `1` to force offline mode immediately with zero network probe. |
| `TRANSFORMERS_OFFLINE` | Auto-detected | Set to `1` to stop Transformers from contacting Hugging Face Hub. |
| `NO_BROWSER` | Unset | Set to `1` to prevent auto-opening the browser on startup. |
| `PYTHONUNBUFFERED` | `1` *(in `start.bat`)* | Flushes Python logs immediately to the console. |
| `COHERE_SKIP_LOAD_PROBE` | `0` | Set to `1` to bypass the isolated subprocess memory probe before loading 2B (only recommended on high-RAM PCs). |
| `COHERE_MIN_POST_LOAD_COMMIT_MB` | `768` | Minimum Windows commit memory (MB) that must remain free after test-loading 2B inside the probe subprocess. |
| `COHERE_MIN_POST_LOAD_VRAM_MB` | `384` | Minimum CUDA VRAM (MB) that must remain free after test-loading 2B inside the probe subprocess. |

---

## Calling the API from an Online Web Page (CORS / GitHub Pages)

By default, `server.py` allows browser requests from `http(s)://localhost:*`, `http(s)://127.0.0.1:*`, and `file://` (`Origin: null`) with `allow_credentials=False`. Arbitrary public websites are blocked unless explicitly allow-listed.

To allow an HTTPS web app such as GitHub Pages on the same PC to call `http://127.0.0.1:8000`:

1. Uncomment and set `COHERE_CORS_ORIGINS` in `start.bat` (use the **origin only** — no repo path or trailing slash; comma-separate multiple origins):
   ```bat
   set "COHERE_CORS_ORIGINS=https://yourname.github.io"
   ```
2. Restart `start.bat` and set the web app's Cohere API URL to `http://127.0.0.1:8000`.

**Browser notes:**
* The server responds with `Access-Control-Allow-Private-Network: true` (and updates `Vary`) when an allowed origin sends `Access-Control-Request-Private-Network: true` during preflight.
* Chrome/Edge may show a Local Network Access permission prompt the first time an HTTPS site calls `http://127.0.0.1`.
* `127.0.0.1` always refers to the visitor's own PC. Safari often blocks `https://` → `http://127.0.0.1`; for cross-browser HTTPS access, run a tunnel (e.g. `cloudflared tunnel --url http://127.0.0.1:8000`).
* CORS is not authentication—only add origins you trust.

---

## Troubleshooting

* **Long wait after the `====` startup banner:** Normal on cold Windows boots while PyTorch/CUDA DLLs and model weights load from disk (typically 10–30s). Step markers `[1/5]`–`[5/5]` now show which phase is running. Adding the portable folder to **Windows Defender exclusions** noticeably reduces cold-start time.
* **Offline startup delay:** If your network stalls DNS lookups, run `set HF_HUB_OFFLINE=1` before `start.bat` to skip the reachability check completely (v15 already caps this wait at ~1.2s).
* **`Folder "python\" was not found!`:** Run `setup_portable.bat` once while connected to the internet.
* **`.m4a` / `.mp3` / `.aac` decode error:** Run `install_m4a_support.bat` once while online, or place `ffmpeg.exe` in the application folder.
* **2B model fails to load offline:** Run `download_model_2b.bat` while online to cache `CohereLabs/cohere-transcribe-2.0` inside `models\`.
* **`memory allocation of ... bytes failed` / 2B falls back to Nano:** Windows ran out of RAM + pagefile commit memory while loading the 2B checkpoint (`~4.3 GB` BF16 on disk; `~8.6+ GB` in `float32` on CPU). v20 catches this safely inside an isolated probe subprocess so you stay on Nano without restarting. Close heavy apps/browsers, increase the Windows paging file (Virtual Memory), or stick with **Nano**.
* **Port `8000` already in use:** Close any previous server terminal window, or run `uvicorn` with a different `--port` and update the Local API Base URL in the UI.
* **Slow transcription on CPU:** Verify an NVIDIA GPU and CUDA drivers are present (`[2/5]` prints `CUDA available: True/False`). On CPU, stick with the default **Nano** model and `80ms` resolution for faster turnaround.

---

## License & Credits

* Underlying ASR models (**Cohere Transcribe 2.0** and **Cohere Transcribe 2.0 Nano**) are published by Cohere Labs under the **Apache 2.0** license.
* Local backend powered by FastAPI, Uvicorn, Hugging Face Transformers, PyTorch, SoundFile, and PyAV.
