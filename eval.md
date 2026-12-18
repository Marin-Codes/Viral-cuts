# ViralCuts — Project Evaluation & Summary

## 1. Overview
**ViralCuts** is a dual-mode (Cloud Serverless + Local Full Studio) web application that ingests YouTube videos, live streams (live capture configurable from **30s to 2 minutes / 120s**), or local video files, automatically detects **at least 10** engaging highlights, frames them in **9:16 vertical format**, generates editable captions, and exports vertical videos with burned-in styled subtitles (plus `.srt`).

---

## 2. Deployment & Architecture

| File | Role | Key Responsibilities |
|---|---|---|
| [requirements.txt](file:///c:/Users/deepanjali%20vishwa/Desktop/Viral-cuts/requirements.txt) | Vercel cloud dependencies | Lightweight bundle (`fastapi`, `uvicorn`, `python-multipart`, `yt-dlp`) keeping serverless deployment well below Vercel's 500 MB limit (eliminates 6,031.97 MB `torch`/CUDA bloat) |
| [requirements-local.txt](file:///c:/Users/deepanjali%20vishwa/Desktop/Viral-cuts/requirements-local.txt) | Full local ML/FFmpeg deps | Adds `imageio-ffmpeg`, `openai-whisper`, `numpy<2.5`, `opencv-python`, `scipy` for local `1080x1920` MP4 & Whisper processing |
| [vercel.json](file:///c:/Users/deepanjali%20vishwa/Desktop/Viral-cuts/vercel.json) & [.vercelignore](file:///c:/Users/deepanjali%20vishwa/Desktop/Viral-cuts/.vercelignore) | Vercel build configuration | Sets `maxDuration: 60` on `app.py` and excludes `.venv/`, `jobs/`, `tests/`, `*.mp4`, and `eval.md` from function bundles |
| [media_ingest.py](file:///c:/Users/deepanjali%20vishwa/Desktop/Viral-cuts/media_ingest.py) | Media ingestion & probing | `ensure_ffmpeg`, `probe_video`, `download_media` (30s–120s live cap), `inspect_url_cloud` (`android_vr` + `ignore_no_formats_error`, `heatmap`, `chapters`, multi-language `json3`/`vtt`/`srt` captions + `oEmbed`/watch fallback), `generate_demo_video` |
| [viral_detector.py](file:///c:/Users/deepanjali%20vishwa/Desktop/Viral-cuts/viral_detector.py) | Viral highlight engine | Local `detect_viral_clips` (audio RMS/surge, OpenCV motion/subject tracking, Whisper ASR) & pure-Python `detect_viral_clips_cloud` (YouTube `heatmap`, hook lexicon, pacing, chapter anchors), guaranteed `>= 10` clips |
| [video_renderer.py](file:///c:/Users/deepanjali%20vishwa/Desktop/Viral-cuts/video_renderer.py) | Vertical 9:16 & captions | `build_vertical_vf` (`smart`, `center`, `blur_fit`), `render_clip` (`540x960` previews, `1080x1920` FFmpeg `libass` burn-in), `write_ass`, `write_srt`, stateless `format_srt_text` |
| [app.py](file:///c:/Users/deepanjali%20vishwa/Desktop/Viral-cuts/app.py) | FastAPI backend | Auto-detects `IS_SERVERLESS` (`VERCEL`) & `HAS_LOCAL_MEDIA`: uses `/tmp/viralcuts_jobs` on read-only serverless FS, runs inline sync jobs in cloud mode, background `ThreadPoolExecutor` locally, adds `POST .../transcribe`, stateless `POST /api/export/srt`, and `Cache-Control: no-store` headers |
| [static/index.html](file:///c:/Users/deepanjali%20vishwa/Desktop/Viral-cuts/static/index.html), [static/styles.css](file:///c:/Users/deepanjali%20vishwa/Desktop/Viral-cuts/static/styles.css), [static/app.js](file:///c:/Users/deepanjali%20vishwa/Desktop/Viral-cuts/static/app.js) | Chic bento studio UI | Warm parchment & obsidian theme (`#F5F0EA`, `#FFFFFF`, `#111111`, `#FFE59A`, `#B7E1D1`, `#FFB5C1`, `#A9D3FF`), unified pill command bar (`30s–2m` Live Cap), 9:16 phone bezel stage, **Caption Editing Section** (`Auto-Detect`, `+ Cue`, `Save`), plus browser Whisper (`@huggingface/transformers`) & Web Audio peak upload analyzer, synced 9:16 YouTube IFrame player, and `<canvas>`/`MediaRecorder` burned-caption exporter |
| [tests/test_pipeline.py](file:///c:/Users/deepanjali%20vishwa/Desktop/Viral-cuts/tests/test_pipeline.py) | End-to-end test suite | `--mode unit`, `--mode cloud` (`VERCEL=1` with blocked ML/FFmpeg imports), and `--mode http` (live Uvicorn API workflow) |

---

## 3. Cloud vs. Local Execution Modes
- **Vercel Cloud Serverless (`local_media: false`)**:
  - Pasted YouTube/Live links run inline during `POST /api/jobs` using `yt-dlp` skip-download inspection (Most-Replayed `heatmap`, chapters, `json3` word-timed captions) with `oEmbed`/HTML fallback, rendering inside a synced `9:16` YouTube IFrame phone stage with live editable captions and `.srt` download.
  - Uploaded local videos bypass Vercel's 4.5 MB payload limit via in-browser `AudioContext` energy-peak detection (`>= 10` clips) and `<canvas>` + `MediaRecorder` burned-caption export.
  - Demo mode runs instantaneously via procedural `<canvas>` studio playback and downloadable video export.
- **Local Studio (`local_media: true`)**:
  - Full `yt-dlp` + FFmpeg 30s–120s bounded capture, local OpenAI Whisper word-level ASR, OpenCV motion/subject tracking, `540x960` previews, and `1080x1920` H.264/AAC MP4 exports with `libass` burned captions.

---

## 4. Setup & Run
- **Deploy to Vercel**: Push repository with `requirements.txt`, `vercel.json`, and `.vercelignore` (no `torch`/FFmpeg binary in cloud bundle).
- **Run Locally (Full 1080p FFmpeg + Whisper Studio)**:
  ```powershell
  .\.venv\Scripts\python.exe -m pip install -r requirements-local.txt
  .\.venv\Scripts\python.exe -m uvicorn app:app --host 127.0.0.1 --port 8000
  ```

---

## 5. Verification Results
- **Syntax checks**: `node --check static/app.js` and `py_compile` across `media_ingest.py`, `viral_detector.py`, `video_renderer.py`, `app.py`, and `tests/test_pipeline.py` passed (`exit 0`).
- **Cloud serverless mode (`tests/test_pipeline.py --mode cloud`)**: Passed (`exit 0`) — verified `VERCEL=1` with `cv2`/`numpy`/`whisper`/`imageio_ffmpeg`/`torch` blocked, `>= 10` cloud clips within 120s live cap, inline demo job, and stateless caption update & `.srt` export.
- **Unit pipeline (`tests/test_pipeline.py --mode unit`)**: Passed (`exit 0`) — verified 120s & 30s demo synthesis, `>= 10` Whisper-captioned clips, `1080x1920` renders (`smart`, `center`, `blur_fit`), ASS caption burn-in, and `.srt` export.
- **Live HTTP server (`tests/test_pipeline.py --mode http`)**: Passed (`exit 0`) — verified Uvicorn serving `/` (`Caption Editing Section`, `30s`–`2 min` live cap), HTTP `422` rejection outside `30..120s`, `>= 10` clips, preview streaming, `PUT /captions`, `PUT /trim`, `1080x1920` MP4 download, and `.srt` download.
