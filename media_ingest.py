"""Media ingestion, URL inspection, live-stream capture, and probing."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import cv2
import imageio_ffmpeg
import yt_dlp


def ensure_ffmpeg() -> str:
    """Resolve ffmpeg binary and ensure its folder is on PATH for Whisper and yt-dlp."""
    venv_ffmpeg = Path(os.sys.executable).resolve().parent / "ffmpeg.exe"
    if venv_ffmpeg.exists():
        ffmpeg_path = str(venv_ffmpeg)
    else:
        found = shutil.which("ffmpeg")
        ffmpeg_path = found if found else imageio_ffmpeg.get_ffmpeg_exe()

    ff_dir = str(Path(ffmpeg_path).resolve().parent)
    if ff_dir not in os.environ.get("PATH", ""):
        os.environ["PATH"] = ff_dir + os.pathsep + os.environ.get("PATH", "")
    return ffmpeg_path


@dataclass
class VideoInfo:
    path: str
    title: str
    duration: float
    width: int
    height: int
    fps: float
    has_audio: bool
    is_live: bool = False
    uploader: str = ""
    source_url: str = ""
    thumbnail: str = ""


def probe_video(path: str, title: Optional[str] = None) -> VideoInfo:
    """Inspect a local video file using OpenCV and ffmpeg stderr metadata."""
    ffmpeg = ensure_ffmpeg()
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Video file not found: {path}")

    cap = cv2.VideoCapture(str(p))
    if not cap.isOpened():
        raise ValueError(f"Cannot open video file: {path}")
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    frame_count = float(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0)
    cap.release()

    proc = subprocess.run(
        [ffmpeg, "-i", str(p)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    meta = proc.stderr or ""

    duration = 0.0
    dur_match = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", meta)
    if dur_match:
        h, m, s = dur_match.groups()
        duration = int(h) * 3600 + int(m) * 60 + float(s)
    elif fps > 0 and frame_count > 0:
        duration = frame_count / fps

    if width <= 0 or height <= 0:
        dim_match = re.search(r"Video:.*?,\s*(\d{2,5})x(\d{2,5})", meta)
        if dim_match:
            width, height = int(dim_match.group(1)), int(dim_match.group(2))

    has_audio = "Audio:" in meta

    return VideoInfo(
        path=str(p.resolve()),
        title=title or p.stem,
        duration=round(duration, 3),
        width=width or 1280,
        height=height or 720,
        fps=round(fps if fps > 1 else 30.0, 3),
        has_audio=has_audio,
    )


def inspect_url(url: str) -> dict:
    """Fetch video/live-stream metadata via yt-dlp without downloading media."""
    ffmpeg = ensure_ffmpeg()
    ydl_opts = {
        "quiet": True,
        "no_warnings": True,
        "skip_download": True,
        "noplaylist": True,
        "ffmpeg_location": ffmpeg,
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=False)
    if "entries" in info and info["entries"]:
        info = next((e for e in info["entries"] if e), info["entries"][0])
    return {
        "id": info.get("id", ""),
        "title": info.get("title") or "Untitled Stream",
        "duration": float(info.get("duration") or 0.0),
        "is_live": bool(info.get("is_live")),
        "was_live": bool(info.get("was_live")),
        "uploader": info.get("uploader") or info.get("channel") or "",
        "thumbnail": info.get("thumbnail") or "",
        "webpage_url": info.get("webpage_url") or url,
        "raw": info,
    }


def _extract_yt_subtitles(info: dict) -> list[dict]:
    """Extract subtitle cues from yt-dlp info if English manual/auto JSON3 captions exist."""
    for bucket in (info.get("subtitles") or {}, info.get("automatic_captions") or {}):
        for lang in ("en", "en-US", "en-orig"):
            tracks = bucket.get(lang) or []
            json3 = next((t for t in tracks if t.get("ext") == "json3" and t.get("url")), None)
            if not json3:
                continue
            try:
                with urllib.request.urlopen(json3["url"], timeout=12) as resp:
                    payload = json.loads(resp.read().decode("utf-8"))
                cues = []
                for ev in payload.get("events", []):
                    segs = ev.get("segs") or []
                    text = "".join(s.get("utf8", "") for s in segs).replace("\n", " ").strip()
                    if not text:
                        continue
                    start = (ev.get("tStartMs") or 0) / 1000.0
                    dur = (ev.get("dDurationMs") or 1800) / 1000.0
                    cues.append({"start": start, "end": start + dur, "text": text})
                if cues:
                    return cues
            except Exception:
                return []
    return []


def download_media(
    url: str,
    out_dir: str | Path,
    live_seconds: int = 120,
    max_height: int = 1080,
    progress_cb: Optional[Callable[[str, float], None]] = None,
) -> tuple[VideoInfo, list[dict]]:
    """Download a YouTube video or bounded window (max 2 min) of a live stream to MP4.

    Returns (VideoInfo, pre_extracted_subtitles).
    """
    ffmpeg = ensure_ffmpeg()
    live_seconds = min(120, max(30, int(live_seconds)))
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    target_mp4 = out_path / "source.mp4"

    if progress_cb:
        progress_cb("Inspecting pasted link metadata...", 0.05)

    meta = inspect_url(url)
    raw = meta["raw"]
    is_live = meta["is_live"]
    pre_subs = _extract_yt_subtitles(raw)

    if is_live:
        if progress_cb:
            progress_cb(f"Capturing {live_seconds}s (2 min cap) from live stream...", 0.12)
        stream_url = raw.get("manifest_url") or raw.get("url")
        if not stream_url:
            formats = [f for f in (raw.get("formats") or []) if f.get("url")]
            if formats:
                stream_url = formats[-1]["url"]
        captured = False
        if stream_url:
            ua = (raw.get("http_headers") or {}).get("User-Agent")
            cmd = [ffmpeg, "-y"]
            if ua:
                cmd.extend(["-user_agent", ua])
            cmd.extend([
                "-i",
                stream_url,
                "-t",
                str(live_seconds),
                "-vf",
                f"scale=-2:'min({max_height},ih)'",
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "22",
                "-c:a",
                "aac",
                "-b:a",
                "160k",
                "-movflags",
                "+faststart",
                str(target_mp4),
            ])
            proc = subprocess.run(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=live_seconds + 60,
            )
            captured = proc.returncode == 0 and target_mp4.exists()
        if not captured:
            ydl_opts = {
                "quiet": True,
                "no_warnings": True,
                "noplaylist": True,
                "ffmpeg_location": ffmpeg,
                "outtmpl": str(out_path / "source.%(ext)s"),
                "live_from_start": False,
                "external_downloader": "ffmpeg",
                "external_downloader_args": {"ffmpeg_i": ["-t", str(live_seconds)]},
            }
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                ydl.download([url])
    else:
        if progress_cb:
            progress_cb("Downloading source video...", 0.12)

        def _hook(d: dict) -> None:
            if not progress_cb or d.get("status") != "downloading":
                return
            total = d.get("total_bytes") or d.get("total_bytes_estimate") or 0
            done = d.get("downloaded_bytes") or 0
            if total > 0:
                pct = min(0.32, 0.12 + 0.20 * (done / total))
                progress_cb(f"Downloading source video ({int(100 * done / total)}%)...", pct)

        fmt = (
            f"bv*[height<={max_height}][ext=mp4]+ba[ext=m4a]/"
            f"bv*[height<={max_height}]+ba/"
            f"b[height<={max_height}][ext=mp4]/b[height<={max_height}]/b"
        )
        ydl_opts = {
            "quiet": True,
            "no_warnings": True,
            "noplaylist": True,
            "ffmpeg_location": ffmpeg,
            "format": fmt,
            "merge_output_format": "mp4",
            "outtmpl": str(out_path / "source.%(ext)s"),
            "progress_hooks": [_hook],
        }
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            ydl.download([url])

    if not target_mp4.exists():
        candidates = sorted(out_path.glob("source.*"))
        if not candidates:
            raise RuntimeError("Download finished without producing a source video file.")
        src = candidates[0]
        if src.suffix.lower() != ".mp4":
            subprocess.run(
                [ffmpeg, "-y", "-i", str(src), "-c:v", "libx264", "-preset", "veryfast", "-c:a", "aac", str(target_mp4)],
                check=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            src.unlink(missing_ok=True)
        else:
            target_mp4 = src

    info = probe_video(str(target_mp4), title=meta["title"])
    info.is_live = is_live
    info.uploader = meta["uploader"]
    info.source_url = meta["webpage_url"]
    info.thumbnail = meta["thumbnail"]
    return info, pre_subs


def generate_demo_video(out_path: str | Path, duration: int = 120) -> VideoInfo:
    """Create a synthetic 16:9 multi-scene video with spoken hooks for offline/demo runs."""
    import numpy as np

    ffmpeg = ensure_ffmpeg()
    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    wav_file = out_file.with_suffix(".wav")

    # Build spoken audio track using offline Windows SAPI via pyttsx3 if available, else tones.
    lines = [
        (4, "Wait, nobody tells you the biggest mistake creators make when editing live streams."),
        (24, "Watch what happens when we cut the dead air and boost the hook in the first two seconds!"),
        (46, "Here is the exact three step secret that took this channel from zero to one million views."),
        (68, "Stop scrolling right now! Why does almost every podcast clip lose viewers before five seconds?"),
        (90, "Actually, the truth is insane: audio energy spikes predict viral retention way better than length."),
        (114, "First, always anchor the speaker dead center in vertical nine by sixteen format."),
        (138, "Second, never skip dynamic word captions because eighty percent watch on mute!"),
        (162, "Wait until you see this crazy live reaction moment, literally everyone in chat lost their mind!"),
        (184, "Finally, how do you export ten high quality shorts in under one minute? Let me show you."),
        (204, "This is the fastest workflow for turning any two hour stream into ten viral vertical clips!"),
    ]

    sr = 16000
    audio = np.zeros(duration * sr, dtype=np.float32)

    tts_ok = False
    try:
        import wave
        import win32com.client

        voice = win32com.client.Dispatch("SAPI.SpVoice")
        voice.Rate = 1
        for idx, (start_s, text) in enumerate(lines):
            if start_s >= duration - 4:
                break
            seg_wav = out_file.parent / f"_tts_{idx}.wav"
            stream = win32com.client.Dispatch("SAPI.SpFileStream")
            stream.Open(str(seg_wav), 3)
            voice.AudioOutputStream = stream
            voice.Speak(text)
            stream.Close()

            if not seg_wav.exists():
                continue
            with wave.open(str(seg_wav), "rb") as wf:
                raw_bytes = wf.readframes(wf.getnframes())
                src_sr = wf.getframerate()
                ch = wf.getnchannels()
                samples = np.frombuffer(raw_bytes, dtype=np.int16).astype(np.float32) / 32768.0
                if ch > 1:
                    samples = samples.reshape(-1, ch).mean(axis=1)
                if src_sr != sr and len(samples) > 1:
                    x_old = np.linspace(0, 1, len(samples))
                    x_new = np.linspace(0, 1, int(len(samples) * sr / src_sr))
                    samples = np.interp(x_new, x_old, samples).astype(np.float32)
            idx0 = start_s * sr
            idx1 = min(len(audio), idx0 + len(samples))
            audio[idx0:idx1] += samples[: idx1 - idx0] * 0.9
            seg_wav.unlink(missing_ok=True)
            tts_ok = True
    except Exception:
        tts_ok = False

    if not tts_ok:
        t = np.arange(len(audio), dtype=np.float32) / sr
        audio += 0.02 * np.sin(2 * np.pi * 110 * t)
        for start_s, _ in lines:
            if start_s >= duration - 5:
                break
            mask = (t >= start_s) & (t <= start_s + 7.5)
            audio[mask] += 0.35 * np.sin(2 * np.pi * 240 * t[mask]) * (0.5 + 0.5 * np.sin(8 * t[mask]))

    # Write 16-bit PCM WAV
    import wave

    pcm = np.clip(audio * 32767.0, -32768, 32767).astype(np.int16)
    with wave.open(str(wav_file), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())

    # Render lightweight 854x480 @ 10fps video track with moving speaker & energy visuals via OpenCV, muxed with ffmpeg.
    raw_mp4 = out_file.with_suffix(".raw.mp4")
    fps = 10
    w, h = 854, 480
    writer = cv2.VideoWriter(str(raw_mp4), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    total_frames = duration * fps
    for f_idx in range(total_frames):
        sec = f_idx / fps
        frame = np.zeros((h, w, 3), dtype=np.uint8)
        frame[:, :] = (24 + int(20 * np.sin(sec * 0.3)), 20, 42)

        # Moving speaker avatar so smart motion/subject crop has dynamic signal
        cx = int(w * (0.5 + 0.18 * np.sin(sec * 0.25)))
        cy = 215
        cv2.circle(frame, (cx, cy), 72, (215, 185, 165), -1)
        cv2.circle(frame, (cx - 24, cy - 16), 9, (40, 40, 40), -1)
        cv2.circle(frame, (cx + 24, cy - 16), 9, (40, 40, 40), -1)
        cv2.ellipse(frame, (cx, cy + 20), (24, 11), 0, 0, 180, (70, 40, 40), 4)

        active_line = "LIVE STREAM HIGHLIGHTS"
        for st, txt in lines:
            if st <= sec <= st + 14:
                active_line = txt[:46]
                break
        cv2.rectangle(frame, (48, 370), (w - 48, 435), (15, 15, 25), -1)
        cv2.putText(frame, active_line, (66, 412), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 225, 90), 2, cv2.LINE_AA)
        cv2.putText(frame, f"STREAM T+{int(sec)}s", (42, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (180, 220, 255), 2, cv2.LINE_AA)
        writer.write(frame)
    writer.release()

    subprocess.run(
        [
            ffmpeg,
            "-y",
            "-i",
            str(raw_mp4),
            "-i",
            str(wav_file),
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-c:a",
            "aac",
            "-shortest",
            str(out_file),
        ],
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    raw_mp4.unlink(missing_ok=True)
    wav_file.unlink(missing_ok=True)
    return probe_video(str(out_file), title="Demo Creator Live Stream (Synthetic)")
