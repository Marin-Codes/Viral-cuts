"""FastAPI backend for ViralCuts: link ingestion, viral clip detection, caption editing, and 9:16 export."""

from __future__ import annotations

import json
import shutil
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
from typing import Literal, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from media_ingest import VideoInfo, download_media, generate_demo_video, probe_video
from video_renderer import CaptionStyle, render_clip, write_srt
from viral_detector import CaptionCue, ViralClip, detect_viral_clips

BASE_DIR = Path(__file__).resolve().parent
JOBS_DIR = BASE_DIR / "jobs"
STATIC_DIR = BASE_DIR / "static"
JOBS_DIR.mkdir(parents=True, exist_ok=True)
STATIC_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="ViralCuts Studio", version="1.0.0")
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
    highlight_color: str = "#FFD426"
    position: Literal["bottom", "middle", "top"] = "bottom"
    uppercase: bool = True


class UpdateCaptionsRequest(BaseModel):
    captions: list[CaptionCuePayload]
    style: Optional[CaptionStylePayload] = None


class TrimClipRequest(BaseModel):
    start: float = Field(ge=0.0)
    end: float = Field(gt=0.0)
    crop_mode: Literal["smart", "center", "blur_fit"] = "smart"


def _save_job(job: dict) -> None:
    job_path = JOBS_DIR / job["job_id"] / "job.json"
    job_path.parent.mkdir(parents=True, exist_ok=True)
    job_path.write_text(json.dumps(job, indent=2), encoding="utf-8")


def _load_existing_jobs() -> None:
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
    )


def _dict_to_video(d: dict) -> VideoInfo:
    return VideoInfo(**d)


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
            cd["style"] = asdict(CaptionStyle())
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


@app.get("/api/health")
def health() -> dict:
    return {"ok": True}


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
    job = _get_job(job_id)
    with _JOB_LOCK:
        idx = _find_clip_idx(job, clip_id)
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
        job["clips"][idx]["captions"] = cues
        if req.style is not None:
            job["clips"][idx]["style"] = req.style.model_dump()
        job["clips"][idx]["exported"] = False
        _save_job(job)
        return job["clips"][idx]


@app.put("/api/jobs/{job_id}/clips/{clip_id}/trim")
def trim_or_recrop_clip(job_id: str, clip_id: str, req: TrimClipRequest) -> dict:
    job = _get_job(job_id)
    if req.end <= req.start + 1.0:
        raise HTTPException(status_code=400, detail="Clip duration must be at least 1 second.")
    if req.end - req.start > 120.0:
        raise HTTPException(status_code=400, detail="Clip duration cannot exceed 2 minutes (120s).")
    video = _dict_to_video(job["video"])
    with _JOB_LOCK:
        idx = _find_clip_idx(job, clip_id)
        clip_d = dict(job["clips"][idx])

    clip_d["start"] = round(min(req.start, max(0.0, video.duration - 1.5)), 2)
    clip_d["end"] = round(min(req.end, video.duration), 2)
    clip_d["duration"] = round(clip_d["end"] - clip_d["start"], 2)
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
def download_srt(job_id: str, clip_id: str) -> FileResponse:
    job = _get_job(job_id)
    idx = _find_clip_idx(job, clip_id)
    cues = [CaptionCue(**c) for c in job["clips"][idx].get("captions", [])]
    srt_path = JOBS_DIR / job_id / "exports" / f"{clip_id}.srt"
    write_srt(cues, srt_path)
    return FileResponse(srt_path, media_type="application/x-subrip", filename=f"{clip_id}.srt")


app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
def serve_ui():
    index = STATIC_DIR / "index.html"
    if not index.exists():
        return JSONResponse({"message": "ViralCuts API running. UI loading..."})
    return FileResponse(index, headers={"Cache-Control": "no-store"})
