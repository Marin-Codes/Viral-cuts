"""FastAPI backend for ViralCuts: supports both local FFmpeg+Whisper studio and Vercel serverless."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
from typing import Literal, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from media_ingest import (
    VideoInfo,
    download_media,
    generate_demo_video,
    has_local_media_tools,
    inspect_url_cloud,
    probe_video,
)
from video_renderer import CaptionStyle, format_srt_text, render_clip, write_srt
from viral_detector import (
    CaptionCue,
    ViralClip,
    build_caption_cues,
    detect_viral_clips,
    detect_viral_clips_cloud,
    extract_audio_pcm,
    has_whisper_stack,
    transcribe_audio_slice,
)

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
IS_SERVERLESS = bool(os.environ.get("VERCEL") or os.environ.get("AWS_LAMBDA_FUNCTION_NAME"))
HAS_LOCAL_MEDIA = has_local_media_tools() and has_whisper_stack() and not IS_SERVERLESS

JOBS_DIR = (Path(tempfile.gettempdir()) / "viralcuts_jobs") if IS_SERVERLESS else (BASE_DIR / "jobs")
try:
    JOBS_DIR.mkdir(parents=True, exist_ok=True)
except Exception:
    JOBS_DIR = Path(tempfile.gettempdir()) / "viralcuts_jobs"
    JOBS_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="ViralCuts Studio", version="1.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_EXECUTOR = ThreadPoolExecutor(max_workers=2)
_JOB_LOCK = threading.Lock()
_JOBS: dict[str, dict] = {}


class CreateUrlJobRequest(BaseModel):
    url: str
    target_clips: int = Field(default=10, ge=10, le=25)
    live_seconds: int = Field(default=120, ge=30, le=120)
    model_name: Literal["tiny", "base"] = "tiny"
    crop_mode: Literal["smart", "center", "blur_fit"] = "smart"


class CaptionCuePayload(BaseModel):
    id: str
    start: float = Field(ge=0.0)
    end: float = Field(gt=0.0)
    text: str


class CaptionStylePayload(BaseModel):
    preset: Literal["viral_bold", "clean_minimal", "boxed_neon"] = "viral_bold"
    font_size: int = Field(default=68, ge=34, le=110)
    primary_color: str = "#FFFFFF"
    highlight_color: str = "#FFE59A"
    position: Literal["bottom", "middle", "top"] = "bottom"
    uppercase: bool = True


class UpdateCaptionsRequest(BaseModel):
    captions: list[CaptionCuePayload]
    style: Optional[CaptionStylePayload] = None


class TrimClipRequest(BaseModel):
    start: float = Field(ge=0.0)
    end: float = Field(gt=0.0)
    crop_mode: Literal["smart", "center", "blur_fit"] = "smart"


class StatelessSrtRequest(BaseModel):
    clip_id: str = "clip-01"
    captions: list[CaptionCuePayload]


class TranscribeClipRequest(BaseModel):
    model_name: Literal["tiny", "base"] = "tiny"
    source_url: str = ""
    start: Optional[float] = None
    end: Optional[float] = None


def _save_job(job: dict) -> None:
    try:
        job_path = JOBS_DIR / job["job_id"] / "job.json"
        job_path.parent.mkdir(parents=True, exist_ok=True)
        job_path.write_text(json.dumps(job, indent=2), encoding="utf-8")
    except Exception:
        pass


def _load_existing_jobs() -> None:
    if IS_SERVERLESS:
        return
    for p in JOBS_DIR.glob("*/job.json"):
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            if "job_id" in data:
                _JOBS[data["job_id"]] = data
        except Exception:
            continue


_load_existing_jobs()


def _get_job(job_id: str) -> dict:
    with _JOB_LOCK:
        job = _JOBS.get(job_id)
        if not job:
            p = JOBS_DIR / job_id / "job.json"
            if p.exists():
                job = json.loads(p.read_text(encoding="utf-8"))
                _JOBS[job_id] = job
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return job


def _update_progress(job_id: str, message: str, progress: float, status: str = "processing") -> None:
    with _JOB_LOCK:
        job = _JOBS.get(job_id)
        if not job:
            return
        job["status"] = status
        job["stage"] = message
        job["progress"] = round(float(progress), 3)
        _save_job(job)


def _dict_to_clip(d: dict) -> ViralClip:
    cues = [CaptionCue(**c) for c in d.get("captions", [])]
    return ViralClip(
        clip_id=d["clip_id"],
        rank=d["rank"],
        title=d["title"],
        start=d["start"],
        end=d["end"],
        duration=d["duration"],
        viral_score=d["viral_score"],
        scores=d["scores"],
        reasons=d["reasons"],
        hook_text=d.get("hook_text", ""),
        face_center_x=d.get("face_center_x", 0.5),
        crop_mode=d.get("crop_mode", "smart"),
        captions=cues,
        preview_url=d.get("preview_url", ""),
        export_url=d.get("export_url", ""),
        exported=d.get("exported", False),
        source_type=d.get("source_type", "mp4"),
        youtube_id=d.get("youtube_id", ""),
    )


def _dict_to_video(d: dict) -> VideoInfo:
    return VideoInfo(**{k: v for k, v in d.items() if k in VideoInfo.__dataclass_fields__})


def _dict_to_style(d: Optional[dict]) -> CaptionStyle:
    if not d:
        return CaptionStyle()
    return CaptionStyle(**d)


def _process_job(
    job_id: str,
    mode: str,
    url: str = "",
    local_path: str = "",
    target_clips: int = 10,
    live_seconds: int = 120,
    model_name: str = "tiny",
    crop_mode: str = "smart",
) -> None:
    job_dir = JOBS_DIR / job_id
    previews_dir = job_dir / "previews"
    previews_dir.mkdir(parents=True, exist_ok=True)
    try:
        pre_subs: list[dict] = []
        if mode == "url":
            video, pre_subs = download_media(
                url,
                job_dir,
                live_seconds=min(120, max(30, int(live_seconds))),
                progress_cb=lambda msg, p: _update_progress(job_id, msg, p),
            )
        elif mode == "demo":
            _update_progress(job_id, "Generating 2 min demo live stream sample...", 0.14)
            video = generate_demo_video(job_dir / "source.mp4", duration=120)
        else:
            _update_progress(job_id, "Inspecting uploaded video...", 0.16)
            video = probe_video(local_path)

        with _JOB_LOCK:
            _JOBS[job_id]["video"] = asdict(video)
            _save_job(_JOBS[job_id])

        clips = detect_viral_clips(
            video,
            target_clips=target_clips,
            model_name=model_name,
            crop_mode=crop_mode,
            pre_subs=pre_subs,
            progress_cb=lambda msg, p: _update_progress(job_id, msg, p),
        )

        total = max(1, len(clips))
        clip_dicts = []
        for idx, clip in enumerate(clips):
            _update_progress(
                job_id,
                f"Rendering 9:16 vertical preview {idx + 1}/{total}...",
                0.74 + 0.24 * (idx / total),
            )
            preview_path = previews_dir / f"{clip.clip_id}.mp4"
            render_clip(
                video,
                clip,
                preview_path,
                burn_captions=False,
                width=540,
                height=960,
                preset="ultrafast",
                crf=23,
            )
            clip.preview_url = f"/api/jobs/{job_id}/clips/{clip.clip_id}/preview.mp4"
            clip.export_url = f"/api/jobs/{job_id}/clips/{clip.clip_id}/download"
            cd = asdict(clip)
            cd["style"] = asdict(CaptionStyle(highlight_color="#FFE59A"))
            clip_dicts.append(cd)

        with _JOB_LOCK:
            _JOBS[job_id]["clips"] = clip_dicts
            _JOBS[job_id]["status"] = "ready"
            _JOBS[job_id]["stage"] = f"Ready — {len(clip_dicts)} viral 9:16 clips extracted"
            _JOBS[job_id]["progress"] = 1.0
            _save_job(_JOBS[job_id])

    except Exception as exc:
        with _JOB_LOCK:
            _JOBS[job_id]["status"] = "error"
            _JOBS[job_id]["stage"] = "Failed"
            _JOBS[job_id]["error"] = str(exc)
            _save_job(_JOBS[job_id])


def _create_job_record(title: str, source_url: str = "") -> str:
    job_id = uuid.uuid4().hex[:10]
    job = {
        "job_id": job_id,
        "status": "queued",
        "stage": "Queued...",
        "progress": 0.02,
        "error": None,
        "source_url": source_url,
        "video": {"title": title},
        "clips": [],
    }
    with _JOB_LOCK:
        _JOBS[job_id] = job
        _save_job(job)
    return job_id


def _build_cloud_url_job(url: str, target_clips: int, live_seconds: int, crop_mode: str) -> dict:
    meta = inspect_url_cloud(url)
    clips = detect_viral_clips_cloud(meta, target_clips=target_clips, crop_mode=crop_mode, live_seconds=live_seconds)
    job_id = uuid.uuid4().hex[:10]
    default_style = asdict(CaptionStyle(highlight_color="#FFE59A"))
    clip_dicts = []
    for c in clips:
        cd = asdict(c)
        cd["style"] = dict(default_style)
        clip_dicts.append(cd)
    job = {
        "job_id": job_id,
        "status": "ready",
        "stage": f"Ready — {len(clip_dicts)} viral 9:16 clips extracted",
        "progress": 1.0,
        "error": None,
        "source_url": url,
        "cloud_mode": True,
        "video": {
            "path": "",
            "title": meta["title"],
            "duration": float(meta.get("duration") or (live_seconds if meta.get("is_live") else 180.0)),
            "needs_duration_sync": float(meta.get("duration") or 0.0) <= 0.0 and not meta.get("is_live"),
            "width": 1280,
            "height": 720,
            "fps": 30.0,
            "has_audio": True,
            "is_live": bool(meta.get("is_live")),
            "uploader": meta.get("uploader", ""),
            "source_url": meta.get("webpage_url", url),
            "thumbnail": meta.get("thumbnail", ""),
            "youtube_id": meta.get("youtube_id", ""),
        },
        "clips": clip_dicts,
    }
    with _JOB_LOCK:
        _JOBS[job_id] = job
        _save_job(job)
    return job


def _build_cloud_demo_job(target_clips: int, crop_mode: str) -> dict:
    demo_lines = [
        (3.0, "Wait, nobody tells you the biggest mistake creators make when editing live streams!"),
        (14.5, "Watch what happens when we cut the dead air in the first two seconds!"),
        (26.0, "Here is the exact three step secret that took this channel to one million views."),
        (38.0, "Stop scrolling right now! Why do most clips lose viewers before five seconds?"),
        (50.0, "Actually, the truth is insane: audio energy spikes predict viral retention!"),
        (62.0, "First, always anchor the speaker dead center in vertical nine by sixteen format."),
        (74.0, "Second, never skip dynamic word captions because eighty percent watch on mute!"),
        (86.0, "Wait until you see this crazy live reaction, literally everyone in chat lost it!"),
        (98.0, "How do you export ten high quality shorts in under one minute? Watch this."),
        (110.0, "This is the fastest workflow for turning any stream into ten viral vertical clips!"),
    ]
    word_subs = []
    for start_s, line in demo_lines:
        toks = line.split()
        step = 7.5 / max(1, len(toks))
        for i, tok in enumerate(toks):
            word_subs.append({"start": round(start_s + i * step, 2), "end": round(start_s + (i + 1) * step, 2), "word": tok})

    meta = {
        "title": "Demo Creator Live Stream (Cloud Studio)",
        "duration": 120.0,
        "is_live": True,
        "uploader": "ViralCuts Demo",
        "webpage_url": "",
        "thumbnail": "",
        "youtube_id": "",
        "direct_stream_url": "",
        "heatmap": [{"start_time": s, "end_time": s + 9.0, "value": 0.92 - i * 0.03} for i, (s, _) in enumerate(demo_lines)],
        "chapters": [],
        "word_subs": word_subs,
    }
    clips = detect_viral_clips_cloud(meta, target_clips=max(10, target_clips), crop_mode=crop_mode, live_seconds=120)
    job_id = uuid.uuid4().hex[:10]
    default_style = asdict(CaptionStyle(highlight_color="#FFE59A"))
    clip_dicts = []
    for c in clips:
        cd = asdict(c)
        cd["source_type"] = "browser_demo"
        cd["style"] = dict(default_style)
        clip_dicts.append(cd)
    job = {
        "job_id": job_id,
        "status": "ready",
        "stage": f"Ready — {len(clip_dicts)} demo 9:16 clips extracted",
        "progress": 1.0,
        "error": None,
        "source_url": "",
        "cloud_mode": True,
        "video": {
            "path": "",
            "title": meta["title"],
            "duration": 120.0,
            "width": 1280,
            "height": 720,
            "fps": 30.0,
            "has_audio": True,
            "is_live": True,
            "uploader": "ViralCuts Demo",
            "source_url": "",
            "thumbnail": "",
            "youtube_id": "",
        },
        "clips": clip_dicts,
    }
    with _JOB_LOCK:
        _JOBS[job_id] = job
        _save_job(job)
    return job


@app.get("/api/health")
def health() -> dict:
    return {
        "ok": True,
        "serverless": IS_SERVERLESS,
        "local_media": HAS_LOCAL_MEDIA,
        "whisper": has_whisper_stack(),
        "ffmpeg": has_local_media_tools(),
    }


@app.get("/api/jobs")
def list_jobs() -> list[dict]:
    with _JOB_LOCK:
        items = list(_JOBS.values())
    return [
        {
            "job_id": j["job_id"],
            "status": j["status"],
            "stage": j["stage"],
            "progress": j["progress"],
            "title": (j.get("video") or {}).get("title", "Untitled"),
            "clip_count": len(j.get("clips") or []),
        }
        for j in reversed(items[-12:])
    ]


@app.post("/api/jobs")
def create_url_job(req: CreateUrlJobRequest) -> dict:
    url = req.url.strip()
    if url and not (url.startswith("http://") or url.startswith("https://")) and "." in url:
        url = "https://" + url
    if not (url.startswith("http://") or url.startswith("https://")):
        raise HTTPException(status_code=400, detail="Please paste a valid http(s) YouTube or live stream URL.")

    if not HAS_LOCAL_MEDIA:
        try:
            return _build_cloud_url_job(url, req.target_clips, req.live_seconds, req.crop_mode)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    job_id = _create_job_record("Analyzing link...", source_url=url)
    _EXECUTOR.submit(
        _process_job,
        job_id,
        "url",
        url=url,
        target_clips=req.target_clips,
        live_seconds=req.live_seconds,
        model_name=req.model_name,
        crop_mode=req.crop_mode,
    )
    return {"job_id": job_id}


@app.post("/api/jobs/demo")
def create_demo_job(
    target_clips: int = 10,
    model_name: Literal["tiny", "base"] = "tiny",
    crop_mode: Literal["smart", "center", "blur_fit"] = "smart",
) -> dict:
    if not HAS_LOCAL_MEDIA:
        return _build_cloud_demo_job(target_clips, crop_mode)
    job_id = _create_job_record("Demo Creator Live Stream")
    _EXECUTOR.submit(
        _process_job,
        job_id,
        "demo",
        target_clips=max(10, target_clips),
        model_name=model_name,
        crop_mode=crop_mode,
    )
    return {"job_id": job_id}


@app.post("/api/jobs/upload")
async def create_upload_job(
    file: UploadFile = File(...),
    target_clips: int = Form(10),
    model_name: str = Form("tiny"),
    crop_mode: str = Form("smart"),
) -> dict:
    if not HAS_LOCAL_MEDIA:
        raise HTTPException(
            status_code=400,
            detail="Serverless cloud mode processes video uploads directly in your browser without uploading.",
        )
    ext = Path(file.filename or "upload.mp4").suffix.lower() or ".mp4"
    if ext not in (".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v"):
        raise HTTPException(status_code=400, detail="Unsupported video format.")
    job_id = _create_job_record(file.filename or "Uploaded Video")
    job_dir = JOBS_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    target = job_dir / f"source{ext}"
    with target.open("wb") as f:
        shutil.copyfileobj(file.file, f)
    _EXECUTOR.submit(
        _process_job,
        job_id,
        "upload",
        local_path=str(target),
        target_clips=max(10, int(target_clips)),
        model_name=model_name if model_name in ("tiny", "base") else "tiny",
        crop_mode=crop_mode if crop_mode in ("smart", "center", "blur_fit") else "smart",
    )
    return {"job_id": job_id}


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str) -> dict:
    return _get_job(job_id)


def _find_clip_idx(job: dict, clip_id: str) -> int:
    for i, c in enumerate(job.get("clips") or []):
        if c["clip_id"] == clip_id:
            return i
    raise HTTPException(status_code=404, detail="Clip not found")


@app.put("/api/jobs/{job_id}/clips/{clip_id}/captions")
def update_clip_captions(job_id: str, clip_id: str, req: UpdateCaptionsRequest) -> dict:
    cues = []
    for i, cue in enumerate(req.captions, start=1):
        if cue.end <= cue.start:
            continue
        cues.append(
            {
                "id": cue.id or f"cue-{i}",
                "start": round(float(cue.start), 2),
                "end": round(float(cue.end), 2),
                "text": cue.text.strip(),
            }
        )

    # Locate the job in memory or on disk so caption edits are persisted
    # even across serverless cold starts where _JOBS is empty.
    job = None
    with _JOB_LOCK:
        job = _JOBS.get(job_id)
    if not job:
        p = JOBS_DIR / job_id / "job.json"
        if p.exists():
            try:
                job = json.loads(p.read_text(encoding="utf-8"))
                with _JOB_LOCK:
                    _JOBS[job_id] = job
            except Exception:
                job = None

    if not job:
        # Truly stateless: no job in memory or on disk, just acknowledge
        return {"clip_id": clip_id, "captions": cues, "style": req.style.model_dump() if req.style else None}

    with _JOB_LOCK:
        idx = _find_clip_idx(job, clip_id)
        job["clips"][idx]["captions"] = cues
        if req.style is not None:
            job["clips"][idx]["style"] = req.style.model_dump()
        job["clips"][idx]["exported"] = False
        _save_job(job)
        return job["clips"][idx]


@app.put("/api/jobs/{job_id}/clips/{clip_id}/trim")
def trim_or_recrop_clip(job_id: str, clip_id: str, req: TrimClipRequest) -> dict:
    if req.end <= req.start + 1.0:
        raise HTTPException(status_code=400, detail="Clip duration must be at least 1 second.")
    if req.end - req.start > 120.0:
        raise HTTPException(status_code=400, detail="Clip duration cannot exceed 2 minutes (120s).")

    if not HAS_LOCAL_MEDIA:
        return {
            "clip_id": clip_id,
            "start": round(req.start, 2),
            "end": round(req.end, 2),
            "duration": round(req.end - req.start, 2),
            "crop_mode": req.crop_mode,
        }

    job = _get_job(job_id)
    video = _dict_to_video(job["video"])
    with _JOB_LOCK:
        idx = _find_clip_idx(job, clip_id)
        clip_d = dict(job["clips"][idx])

    old_start = float(clip_d["start"])
    new_start = round(max(0.0, min(req.start, max(0.0, video.duration - 1.5))), 2)
    new_end = round(min(req.end, video.duration), 2)
    if new_end <= new_start + 1.0:
        raise HTTPException(status_code=400, detail="Trimmed clip must be at least 1 second within source duration.")
    new_dur = round(new_end - new_start, 2)

    delta = new_start - old_start
    if abs(delta) > 0.01 or new_dur < float(clip_d.get("duration") or new_dur):
        shifted = []
        for c in clip_d.get("captions") or []:
            cs = round(float(c["start"]) - delta, 2)
            ce = round(float(c["end"]) - delta, 2)
            if ce <= 0.05 or cs >= new_dur - 0.05:
                continue
            cs_clamped = max(0.0, cs)
            ce_clamped = min(new_dur, max(cs_clamped + 0.15, ce))
            shifted.append({"id": c["id"], "start": cs_clamped, "end": ce_clamped, "text": c["text"]})
        clip_d["captions"] = shifted

    clip_d["start"] = new_start
    clip_d["end"] = new_end
    clip_d["duration"] = new_dur
    clip_d["crop_mode"] = req.crop_mode
    clip_d["exported"] = False

    clip_obj = _dict_to_clip(clip_d)
    preview_path = JOBS_DIR / job_id / "previews" / f"{clip_id}.mp4"
    render_clip(video, clip_obj, preview_path, burn_captions=False, width=540, height=960, preset="ultrafast", crf=23)

    with _JOB_LOCK:
        job["clips"][idx] = clip_d
        _save_job(job)
        return job["clips"][idx]


def _render_export_clip(job_id: str, clip_d: dict, video: VideoInfo) -> Path:
    export_path = JOBS_DIR / job_id / "exports" / f"{clip_d['clip_id']}_9x16.mp4"
    clip_obj = _dict_to_clip(clip_d)
    style_obj = _dict_to_style(clip_d.get("style"))
    render_clip(
        video,
        clip_obj,
        export_path,
        style=style_obj,
        burn_captions=True,
        width=1080,
        height=1920,
        preset="fast",
        crf=19,
    )
    return export_path


@app.post("/api/jobs/{job_id}/clips/{clip_id}/export")
def export_single_clip(job_id: str, clip_id: str) -> dict:
    if not HAS_LOCAL_MEDIA:
        raise HTTPException(
            status_code=400,
            detail="Server-side FFmpeg is disabled in cloud mode; use browser export or .SRT download.",
        )
    job = _get_job(job_id)
    video = _dict_to_video(job["video"])
    with _JOB_LOCK:
        idx = _find_clip_idx(job, clip_id)
        clip_d = dict(job["clips"][idx])

    out_path = _render_export_clip(job_id, clip_d, video)
    with _JOB_LOCK:
        job["clips"][idx]["exported"] = True
        _save_job(job)
    return {"exported": True, "download_url": f"/api/jobs/{job_id}/clips/{clip_id}/download", "size_bytes": out_path.stat().st_size}


@app.post("/api/jobs/{job_id}/export-all")
def export_all_clips(job_id: str) -> dict:
    if not HAS_LOCAL_MEDIA:
        raise HTTPException(
            status_code=400,
            detail="Batch FFmpeg export requires local media mode; export individual clips in browser.",
        )
    job = _get_job(job_id)
    video = _dict_to_video(job["video"])
    results = []
    for clip_d in list(job.get("clips") or []):
        out_path = _render_export_clip(job_id, clip_d, video)
        results.append({"clip_id": clip_d["clip_id"], "size_bytes": out_path.stat().st_size})
    with _JOB_LOCK:
        for c in job.get("clips") or []:
            c["exported"] = True
        _save_job(job)
    return {"exported_count": len(results), "clips": results}


@app.get("/api/jobs/{job_id}/clips/{clip_id}/preview.mp4")
def stream_preview(job_id: str, clip_id: str) -> FileResponse:
    p = JOBS_DIR / job_id / "previews" / f"{clip_id}.mp4"
    if not p.exists():
        raise HTTPException(status_code=404, detail="Preview video not found")
    return FileResponse(p, media_type="video/mp4")


@app.get("/api/jobs/{job_id}/clips/{clip_id}/download")
def download_exported_clip(job_id: str, clip_id: str) -> FileResponse:
    if not HAS_LOCAL_MEDIA:
        raise HTTPException(status_code=400, detail="Server MP4 download requires local media mode.")
    job = _get_job(job_id)
    idx = _find_clip_idx(job, clip_id)
    clip_d = job["clips"][idx]
    export_path = JOBS_DIR / job_id / "exports" / f"{clip_id}_9x16.mp4"
    if not clip_d.get("exported") or not export_path.exists():
        video = _dict_to_video(job["video"])
        export_path = _render_export_clip(job_id, clip_d, video)
        with _JOB_LOCK:
            job["clips"][idx]["exported"] = True
            _save_job(job)
    return FileResponse(
        export_path,
        media_type="video/mp4",
        filename=f"{clip_id}_viral_9x16.mp4",
    )


@app.get("/api/jobs/{job_id}/clips/{clip_id}/captions.srt")
def download_srt(job_id: str, clip_id: str) -> Response:
    job = _get_job(job_id)
    idx = _find_clip_idx(job, clip_id)
    cues = [CaptionCue(**c) for c in job["clips"][idx].get("captions", [])]
    if IS_SERVERLESS:
        return Response(
            content=format_srt_text(cues),
            media_type="application/x-subrip",
            headers={"Content-Disposition": f'attachment; filename="{clip_id}.srt"'},
        )
    srt_path = JOBS_DIR / job_id / "exports" / f"{clip_id}.srt"
    write_srt(cues, srt_path)
    return FileResponse(srt_path, media_type="application/x-subrip", filename=f"{clip_id}.srt")


@app.post("/api/export/srt")
def export_stateless_srt(req: StatelessSrtRequest) -> Response:
    """Stateless SRT export for cloud serverless mode (works even without /tmp job persistence)."""
    cues = [CaptionCue(**c.model_dump()) for c in req.captions if c.end > c.start and c.text.strip()]
    return Response(
        content=format_srt_text(cues),
        media_type="application/x-subrip",
        headers={"Content-Disposition": f'attachment; filename="{req.clip_id}.srt"'},
    )


@app.post("/api/jobs/{job_id}/clips/{clip_id}/transcribe")
def transcribe_single_clip(job_id: str, clip_id: str, req: Optional[TranscribeClipRequest] = None) -> dict:
    """Re-run Whisper (local) or YouTube subtitle extraction (cloud) for a clip."""
    if not HAS_LOCAL_MEDIA:
        with _JOB_LOCK:
            job = _JOBS.get(job_id)
        source_url = (req.source_url if req and req.source_url else "") or (job.get("source_url", "") if job else "")
        clip_d = next((c for c in (job.get("clips") or []) if c["clip_id"] == clip_id), None) if job else None
        st = float(req.start if req and req.start is not None else (clip_d["start"] if clip_d else 0.0))
        en = float(req.end if req and req.end is not None else (clip_d["end"] if clip_d else 15.0))
        if not source_url:
            if clip_d and clip_d.get("source_type") == "browser_demo":
                return clip_d
            raise HTTPException(
                status_code=400,
                detail="No source URL on server; browser Whisper will transcribe uploaded files client-side.",
            )
        meta = inspect_url_cloud(source_url)
        words = meta.get("word_subs") or []
        cues = [asdict(c) for c in build_caption_cues(words, st, en)]
        if clip_d and job:
            clip_d["captions"] = cues
            _save_job(job)
            return clip_d
        return {"clip_id": clip_id, "captions": cues}

    job = _get_job(job_id)
    video = _dict_to_video(job["video"])
    with _JOB_LOCK:
        idx = _find_clip_idx(job, clip_id)
        clip_d = dict(job["clips"][idx])

    st = float(clip_d["start"])
    en = float(clip_d["end"])
    sr = 16000
    audio = extract_audio_pcm(video.path, sample_rate=sr) if video.has_audio else []
    s_idx = int(st * sr)
    e_idx = min(len(audio), int(en * sr))
    model_name = req.model_name if req else "tiny"
    words = transcribe_audio_slice(audio[s_idx:e_idx], offset_sec=st, model_name=model_name, sr=sr)
    cues = [asdict(c) for c in build_caption_cues(words, st, en)]

    with _JOB_LOCK:
        job["clips"][idx]["captions"] = cues
        job["clips"][idx]["exported"] = False
        _save_job(job)
        return job["clips"][idx]


@app.middleware("http")
async def _no_cache_static(request, call_next):
    response = await call_next(request)
    if request.url.path == "/" or request.url.path.startswith("/static/"):
        response.headers["Cache-Control"] = "no-store"
    return response


app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
def serve_ui():
    index = STATIC_DIR / "index.html"
    if not index.exists():
        return JSONResponse({"message": "ViralCuts API running. UI loading..."})
    return FileResponse(index, headers={"Cache-Control": "no-store"})
