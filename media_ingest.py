"""Media ingestion, URL inspection, live-stream capture, and probing."""

from __future__ import annotations

import http.cookiejar
import json
import os
import re
import shutil
import subprocess
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import yt_dlp

try:
    import cv2
except ImportError:  # Cloud serverless builds omit heavy OpenCV binaries
    cv2 = None

try:
    import imageio_ffmpeg
except ImportError:  # Cloud serverless builds omit bundled FFmpeg
    imageio_ffmpeg = None


def ensure_ffmpeg() -> Optional[str]:
    """Resolve ffmpeg binary if installed locally and prepend its folder to PATH."""
    venv_ffmpeg = Path(os.sys.executable).resolve().parent / "ffmpeg.exe"
    if venv_ffmpeg.exists():
        ffmpeg_path: Optional[str] = str(venv_ffmpeg)
    else:
        found = shutil.which("ffmpeg")
        if found:
            ffmpeg_path = found
        elif imageio_ffmpeg is not None:
            try:
                ffmpeg_path = imageio_ffmpeg.get_ffmpeg_exe()
            except Exception:
                ffmpeg_path = None
        else:
            ffmpeg_path = None

    if ffmpeg_path:
        ff_dir = str(Path(ffmpeg_path).resolve().parent)
        if ff_dir not in os.environ.get("PATH", ""):
            os.environ["PATH"] = ff_dir + os.pathsep + os.environ.get("PATH", "")
    return ffmpeg_path


def has_local_media_tools() -> bool:
    """Return True when both FFmpeg and OpenCV are available on the host."""
    return ensure_ffmpeg() is not None and cv2 is not None


def extract_youtube_id(url: str) -> str:
    """Extract 11-character YouTube video ID from watch/live/shorts/youtu.be URLs."""
    try:
        parsed = urllib.parse.urlparse(url.strip())
        host = parsed.netloc.lower()
        if "youtu.be" in host:
            vid = parsed.path.strip("/").split("/")[0]
            return vid if re.fullmatch(r"[A-Za-z0-9_-]{11}", vid or "") else ""
        if "youtube.com" in host or "youtube-nocookie.com" in host:
            qs = urllib.parse.parse_qs(parsed.query)
            if "v" in qs and re.fullmatch(r"[A-Za-z0-9_-]{11}", qs["v"][0]):
                return qs["v"][0]
            parts = [p for p in parsed.path.strip("/").split("/") if p]
            if len(parts) >= 2 and parts[0] in ("live", "shorts", "embed", "v"):
                if re.fullmatch(r"[A-Za-z0-9_-]{11}", parts[1]):
                    return parts[1]
    except Exception:
        pass
    return ""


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
    if cv2 is None or not ffmpeg:
        raise RuntimeError("Local video probing requires OpenCV and FFmpeg.")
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
    base_opts: dict = {
        "quiet": True,
        "no_warnings": True,
        "skip_download": True,
        "noplaylist": True,
        "ignore_no_formats_error": True,
        "socket_timeout": 12,
        "extractor_retries": 1,
    }
    if ffmpeg:
        base_opts["ffmpeg_location"] = ffmpeg

    attempts = [
        {**base_opts, "extractor_args": {"youtube": {"player_client": ["android_vr", "web"]}}},
        base_opts,
    ]
    info = None
    last_exc = None
    for opts in attempts:
        try:
            with yt_dlp.YoutubeDL(opts) as ydl:
                info = ydl.extract_info(url, download=False)
            if info:
                break
        except Exception as exc:
            last_exc = exc
    if not info:
        raise last_exc or RuntimeError("Failed to inspect URL metadata.")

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
        "heatmap": info.get("heatmap") or [],
        "chapters": info.get("chapters") or [],
        "raw": info,
    }


def _parse_json3_words(json3_url: str, opener: Optional[urllib.request.OpenerDirector] = None) -> tuple[list[dict], list[dict]]:
    """Fetch YouTube JSON3 captions and return (cue_list, word_list)."""
    req = urllib.request.Request(json3_url, headers={"User-Agent": "Mozilla/5.0"})
    open_fn = opener.open if opener else urllib.request.urlopen
    with open_fn(req, timeout=10) as resp:
        raw_body = resp.read().decode("utf-8", errors="ignore").strip()
    if not raw_body:
        return [], []
    payload = json.loads(raw_body)

    cues: list[dict] = []
    words: list[dict] = []
    for ev in payload.get("events", []):
        segs = ev.get("segs") or []
        t0 = (ev.get("tStartMs") or 0) / 1000.0
        dur = (ev.get("dDurationMs") or 1800) / 1000.0
        text = "".join(s.get("utf8", "") for s in segs).replace("\n", " ").strip()
        if not text:
            continue
        cues.append({"start": t0, "end": t0 + dur, "text": text})

        ev_words = []
        for s in segs:
            tok = (s.get("utf8") or "").replace("\n", " ").strip()
            if not tok:
                continue
            off = (s.get("tOffsetMs") or 0) / 1000.0
            for sub in tok.split():
                ev_words.append({"start": t0 + off, "word": sub})
        for idx, item in enumerate(ev_words):
            ws = item["start"]
            we = ev_words[idx + 1]["start"] if idx + 1 < len(ev_words) else t0 + dur
            words.append({"start": round(ws, 3), "end": round(max(ws + 0.12, we), 3), "word": item["word"]})
    return cues, words


def _parse_ts_sec(ts: str) -> float:
    parts = ts.replace(",", ".").split(":")
    if len(parts) == 3:
        return int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2])
    if len(parts) == 2:
        return int(parts[0]) * 60 + float(parts[1])
    return 0.0


def _parse_vtt_or_srt_words(sub_url: str, opener: Optional[urllib.request.OpenerDirector] = None) -> tuple[list[dict], list[dict]]:
    """Parse VTT or SRT subtitle text into (cue_list, word_list)."""
    req = urllib.request.Request(sub_url, headers={"User-Agent": "Mozilla/5.0"})
    open_fn = opener.open if opener else urllib.request.urlopen
    with open_fn(req, timeout=10) as resp:
        text = resp.read().decode("utf-8", errors="ignore")
    if not text.strip():
        return [], []

    cues: list[dict] = []
    words: list[dict] = []
    blocks = re.split(r"\r?\n\r?\n", text)
    ts_re = re.compile(r"(\d{1,2}:?\d{2}:\d{2}[.,]\d{3})\s*-->\s*(\d{1,2}:?\d{2}:\d{2}[.,]\d{3})")
    for blk in blocks:
        lines = [ln.strip() for ln in blk.splitlines() if ln.strip()]
        m_idx = next((i for i, ln in enumerate(lines) if ts_re.search(ln)), None)
        if m_idx is None:
            continue
        m = ts_re.search(lines[m_idx])
        s0 = _parse_ts_sec(m.group(1))
        s1 = max(s0 + 0.25, _parse_ts_sec(m.group(2)))
        body = " ".join(lines[m_idx + 1 :])
        body = re.sub(r"<[^>]+>", " ", body)
        body = re.sub(r"\s+", " ", body).strip()
        if not body:
            continue
        if cues and body == cues[-1]["text"] and abs(s0 - cues[-1]["start"]) < 0.6:
            continue
        cues.append({"start": s0, "end": s1, "text": body})
        toks = body.split()
        step = (s1 - s0) / max(1, len(toks))
        for i, tok in enumerate(toks):
            words.append({"start": round(s0 + i * step, 3), "end": round(s0 + (i + 1) * step, 3), "word": tok})
    return cues, words


def _rank_caption_langs(bucket: dict) -> list[str]:
    """Order language keys preferring English variants first, then original tracks."""
    keys = list(bucket.keys())
    def _key_prio(k: str) -> tuple[int, int, str]:
        kl = k.lower()
        if kl in ("en", "en-orig"):
            return (0, len(k), k)
        if kl.startswith("en-") or kl.startswith("en_"):
            return (1, len(k), k)
        if "-" not in kl and "_" not in kl:
            return (2, len(k), k)
        return (3, len(k), k)
    return sorted(keys, key=_key_prio)


def _extract_yt_subtitles(info: dict) -> tuple[list[dict], list[dict]]:
    """Extract subtitle cues & word-level timing across any available language and format."""
    for bucket in (info.get("subtitles") or {}, info.get("automatic_captions") or {}):
        for lang in _rank_caption_langs(bucket):
            tracks = bucket.get(lang) or []
            for ext in ("json3", "vtt", "srt"):
                track = next((t for t in tracks if t.get("ext") == ext and t.get("url")), None)
                if not track:
                    continue
                try:
                    if ext == "json3":
                        cues, words = _parse_json3_words(track["url"])
                    else:
                        cues, words = _parse_vtt_or_srt_words(track["url"])
                    if cues or words:
                        return cues, words
                except Exception:
                    continue
    return [], []


def _decode_json_field(html: str, needle: str):
    idx = html.find(needle)
    if idx < 0:
        return None
    try:
        val, _ = json.JSONDecoder().raw_decode(html, idx + len(needle))
        return val
    except Exception:
        return None


def _youtube_oembed_and_page(url: str, video_id: str) -> dict:
    """Fallback metadata & caption extractor when yt-dlp hits a cloud IP block."""
    title = f"YouTube Video ({video_id})"
    uploader = ""
    thumbnail = f"https://i.ytimg.com/vi/{video_id}/hqdefault.jpg"
    duration = 0.0
    is_live = "/live/" in url.lower()
    word_subs: list[dict] = []
    cues: list[dict] = []
    heatmap: list[dict] = []

    try:
        oembed_url = f"https://www.youtube.com/oembed?url={urllib.parse.quote(url, safe='')}&format=json"
        req = urllib.request.Request(oembed_url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=6) as resp:
            oe = json.loads(resp.read().decode("utf-8"))
        title = oe.get("title") or title
        uploader = oe.get("author_name") or ""
        thumbnail = oe.get("thumbnail_url") or thumbnail
    except Exception:
        pass

    try:
        cj = http.cookiejar.CookieJar()
        opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(cj))
        ua = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
        watch_url = f"https://www.youtube.com/watch?v={video_id}&hl=en"
        with opener.open(urllib.request.Request(watch_url, headers={"User-Agent": ua}), timeout=8) as resp:
            html = resp.read().decode("utf-8", errors="ignore")

        len_m = re.search(r'"lengthSeconds":"(\d+)"', html)
        if len_m:
            duration = float(int(len_m.group(1)))
        if '"isLiveNow":true' in html or '"isLive":true' in html:
            is_live = True

        tracks = _decode_json_field(html, '"captionTracks":')
        if isinstance(tracks, list) and tracks:
            en_track = next(
                (t for t in tracks if str(t.get("languageCode", "")).startswith("en") and t.get("baseUrl")),
                tracks[0],
            )
            if en_track and en_track.get("baseUrl"):
                base_u = en_track["baseUrl"].replace("\\u0026", "&")
                for fmt_arg, parser in (("&fmt=json3", _parse_json3_words), ("&fmt=vtt", _parse_vtt_or_srt_words)):
                    try:
                        cues, word_subs = parser(f"{base_u}{fmt_arg}", opener=opener)
                        if cues or word_subs:
                            break
                    except Exception:
                        continue
    except Exception:
        pass

    return {
        "id": video_id,
        "title": title,
        "duration": duration,
        "is_live": is_live,
        "uploader": uploader,
        "thumbnail": thumbnail,
        "webpage_url": url,
        "heatmap": heatmap,
        "chapters": [],
        "word_subs": word_subs,
        "cues": cues,
        "direct_stream_url": "",
        "youtube_id": video_id,
    }


def inspect_url_cloud(url: str) -> dict:
    """Lightweight link analyzer for serverless deployments (no video file download)."""
    yt_id = extract_youtube_id(url)
    try:
        meta = inspect_url(url)
        raw = meta["raw"]
        cues, word_subs = _extract_yt_subtitles(raw)
        direct_url = ""
        for f in reversed(raw.get("formats") or []):
            if f.get("ext") == "mp4" and f.get("vcodec") not in (None, "none") and f.get("acodec") not in (None, "none"):
                direct_url = f.get("url") or ""
                break
        return {
            "id": meta["id"] or yt_id,
            "youtube_id": yt_id or (meta["id"] if len(meta.get("id", "")) == 11 else ""),
            "title": meta["title"],
            "duration": meta["duration"],
            "is_live": meta["is_live"],
            "uploader": meta["uploader"],
            "thumbnail": meta["thumbnail"],
            "webpage_url": meta["webpage_url"],
            "heatmap": meta["heatmap"],
            "chapters": meta["chapters"],
            "cues": cues,
            "word_subs": word_subs,
            "direct_stream_url": direct_url,
        }
    except Exception as exc:
        if yt_id:
            return _youtube_oembed_and_page(url, yt_id)
        raise RuntimeError(f"Could not analyze link: {exc}") from exc


def download_media(
    url: str,
    out_dir: str | Path,
    live_seconds: int = 120,
    max_height: int = 1080,
    progress_cb: Optional[Callable[[str, float], None]] = None,
) -> tuple[VideoInfo, list[dict]]:
    """Download a YouTube video or bounded window (30s to 2 min) of a live stream to MP4.

    Returns (VideoInfo, pre_extracted_subtitles).
    """
    ffmpeg = ensure_ffmpeg()
    if not ffmpeg or cv2 is None:
        raise RuntimeError("Local media downloading requires FFmpeg and OpenCV.")
    live_seconds = min(120, max(30, int(live_seconds)))
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    target_mp4 = out_path / "source.mp4"

    if progress_cb:
        progress_cb("Inspecting pasted link metadata...", 0.05)

    meta = inspect_url(url)
    raw = meta["raw"]
    is_live = meta["is_live"]
    pre_subs, _ = _extract_yt_subtitles(raw)

    if is_live:
        if progress_cb:
            progress_cb(f"Capturing {live_seconds}s from live stream...", 0.12)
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
    if not ffmpeg or cv2 is None:
        raise RuntimeError("Synthetic MP4 demo generation requires FFmpeg and OpenCV.")
    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    wav_file = out_file.with_suffix(".wav")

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

    import wave

    pcm = np.clip(audio * 32767.0, -32768, 32767).astype(np.int16)
    with wave.open(str(wav_file), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())

    raw_mp4 = out_file.with_suffix(".raw.mp4")
    fps = 10
    w, h = 854, 480
    writer = cv2.VideoWriter(str(raw_mp4), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    total_frames = duration * fps
    for f_idx in range(total_frames):
        sec = f_idx / fps
        frame = np.zeros((h, w, 3), dtype=np.uint8)
        frame[:, :] = (24 + int(20 * np.sin(sec * 0.3)), 20, 42)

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
