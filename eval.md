# ViralCuts — Project Evaluation & Summary

## 1. Overview
**ViralCuts** is a local-first web application that ingests YouTube videos, live streams (live capture configurable from **30s to 2 minutes / 120s**), or uploaded local video files, automatically detects **at least 10** engaging highlights, frames them into **9:16 vertical format (`1080x1920`)**, generates editable word-timed captions via **OpenAI Whisper**, and exports vertical MP4s with burned-in styled subtitles (plus `.srt`).

---

## 2. Architecture & File Summary

| File | Role | Key Symbols / Responsibilities |
|---|---|---|
| [media_ingest.py](file:///c:/Users/deepanjali%20vishwa/Desktop/Viral-cuts/media_ingest.py) | Media ingestion & probing | `ensure_ffmpeg`, `probe_video`, `inspect_url`, `download_media` (VOD download + 30s–120s live stream cap with `yt-dlp`/FFmpeg fallback), `generate_demo_video` (120s SAPI TTS demo) |
| [viral_detector.py](file:///c:/Users/deepanjali%20vishwa/Desktop/Viral-cuts/viral_detector.py) | Viral highlight engine | `detect_viral_clips`, `compute_audio_timeline`, `compute_visual_timeline` (1 fps motion + face/subject X-centroid), `transcribe_audio_slice`, `build_caption_cues` |
| [video_renderer.py](file:///c:/Users/deepanjali%20vishwa/Desktop/Viral-cuts/video_renderer.py) | Vertical 9:16 & caption burn-in | `build_vertical_vf` (`smart`, `center`, `blur_fit`), `render_clip`, `write_ass`, `write_srt`, `CaptionStyle` |
| [app.py](file:///c:/Users/deepanjali%20vishwa/Desktop/Viral-cuts/app.py) | FastAPI server & job queue | Background `ThreadPoolExecutor`, JSON persistence (`jobs/{job_id}/job.json`), REST APIs for URL/demo/upload jobs, caption CRUD, trim/recrop, export & download |
| [static/index.html](file:///c:/Users/deepanjali%20vishwa/Desktop/Viral-cuts/static/index.html) | Studio UI layout | Link bar with `30s–2 min` Live Cap selector (`30s`, `1 min`, `1.5 min`, `2 min`), 3-column workspace (Clips list, 9:16 vertical player, **Caption Editing Section**) |
| [static/styles.css](file:///c:/Users/deepanjali%20vishwa/Desktop/Viral-cuts/static/styles.css) | Warm bento theme | Warm cream canvas (`#F7F3EF`), pure white bento cards (`#FFFFFF`), charcoal ink (`#111111`), sunny yellow (`#FFE59A`), pastel mint/pink/blue (`#B7E1D1`, `#FFB5C1`, `#A9D3FF`), rounded pill buttons & phone frame |
| [static/app.js](file:///c:/Users/deepanjali%20vishwa/Desktop/Viral-cuts/static/app.js) | Client interactivity | Job polling, clip switching, `requestAnimationFrame`-synced live caption overlay, inline cue edit/split/delete/add, style controls, MP4 & `.srt` export |
| [tests/test_pipeline.py](file:///c:/Users/deepanjali%20vishwa/Desktop/Viral-cuts/tests/test_pipeline.py) | Verification suite | `--mode unit` (pipeline & 1080x1920 render checks) and `--mode http` (live Uvicorn API workflow) |
| [requirements.txt](file:///c:/Users/deepanjali%20vishwa/Desktop/Viral-cuts/requirements.txt) | Python dependencies | FastAPI, Uvicorn, `yt-dlp`, `imageio-ffmpeg`, `openai-whisper`, `numpy<2.5`, `opencv-python`, `scipy` |

---

## 3. Viral Engagement Scoring & Clipping Logic
1. **Multi-Signal Timeline (1s resolution)**:
   - **Audio (`0.34`)**: 16kHz mono PCM RMS energy + local 9s surge delta to capture excitement peaks.
   - **Hooks (`0.28`)**: Opening 5s & full-window lexicon hits (`HOOK_WORDS`, questions `?`, exclamations `!`, digits/lists).
   - **Pacing (`0.22`)**: Whisper words-per-second density normalized against ~3.8 wps.
   - **Visual (`0.16`)**: 1 fps OpenCV frame-diff motion energy + active subject X-centroid presence.
2. **Boundary Snapping & >=10 Clip Guarantee**:
   - Snaps start/end timestamps to Whisper speech pauses and sentence endings.
   - Greedy Non-Maximum Suppression (NMS) progressively relaxes overlap thresholds (`0.20 -> 0.42 -> 0.65 -> 0.85`) with an evenly-spaced fallback so **at least 10 clips** are reliably returned (adaptive lengths `9s–42s`, capped <= `120s`).

---

## 4. Vertical Formatting & Caption Editing Workflow
- **Framing Modes**: `smart` (centers 9:16 crop on detected speaker face/motion X-centroid), `center` (center 9:16 crop), and `blur_fit` (centered full frame over Gaussian-blurred 9:16 fill).
- **Live Caption Editing Section**: Auto-detected Whisper word cues (`2–4` words/chunk) support inline text editing, start/end timestamp edits, jump-to-playhead (`▶`), split, delete, `+ Cue at Playhead`, and live style controls (`Editorial Bold`, `Clean Minimal`, `Slate Pill`, position, font size, accent highlight color, uppercase toggle).
- **Export**: Fast `540x960` previews render without burned captions for instant live HTML overlay feedback; export burns edited `.ass` subtitles into `1080x1920` H.264/AAC MP4 via FFmpeg `libass` (or downloads `.srt`).

---

## 5. API Endpoints
- `GET /` & `GET /api/health` — Web UI and health check
- `POST /api/jobs` — Start URL job (`target_clips >= 10`, `live_seconds` capped `30..120`, `model_name`, `crop_mode`)
- `POST /api/jobs/demo` & `POST /api/jobs/upload` — Offline 120s demo stream or local video upload
- `GET /api/jobs` & `GET /api/jobs/{job_id}` — Job listing and live progress/clips polling
- `PUT /api/jobs/{job_id}/clips/{clip_id}/captions` — Save edited cues and style
- `PUT /api/jobs/{job_id}/clips/{clip_id}/trim` — Adjust clip trim (`<= 120s`) and framing mode
- `POST /api/jobs/{job_id}/clips/{clip_id}/export` & `POST /api/jobs/{job_id}/export-all` — Burn captions into `1080x1920` MP4
- `GET /api/jobs/{job_id}/clips/{clip_id}/preview.mp4`, `/download`, `/captions.srt` — Stream preview, download exported MP4, or download `.srt`

---

## 6. Setup & Run
```powershell
.\.venv\Scripts\python.exe -m uvicorn app:app --host 127.0.0.1 --port 8000
```
Open `http://127.0.0.1:8000` in a browser. (Note: `numpy==2.4.6` is pinned in `.venv` for `numba` compatibility with `openai-whisper`, and FFmpeg 9.0.2 from `imageio-ffmpeg` is bundled at `.venv\Scripts\ffmpeg.exe`.)

---

## 7. Verification Status
- **Syntax checks**: `node --check static/app.js` and `py_compile` across all Python modules passed (`exit 0`).
- **Unit pipeline (`tests/test_pipeline.py --mode unit`)**: Passed (`exit 0`) — verified 120s & 30s demo synthesis, `10` ranked viral clips with Whisper caption cues, `1080x1920` rendering across `smart` / `center` / `blur_fit`, ASS caption burn-in, and `.srt` export.
- **Live HTTP server (`tests/test_pipeline.py --mode http`)**: Passed (`exit 0`) — verified Uvicorn serving `/` (with `Caption Editing Section` and `30s`–`2 min` live cap), HTTP `422` rejection when `live_seconds` is outside `30..120`, demo job producing `>= 10` clips (`<= 120s`), preview streaming, `PUT /captions`, `PUT /trim`, `1080x1920` MP4 export/download, and `.srt` download.
- **Browser UI inspection**: Live Chrome DevTools verification was not run because Chrome remote debugging (`DevToolsActivePort`) was unavailable in this environment.
