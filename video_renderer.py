"""Vertical 9:16 rendering, ASS/SRT caption generation, and burned-in subtitle export."""

from __future__ import annotations

import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from media_ingest import VideoInfo, ensure_ffmpeg
from viral_detector import HOOK_WORDS, CaptionCue, ViralClip


@dataclass
class CaptionStyle:
    preset: str = "viral_bold"  # viral_bold | clean_minimal | boxed_neon
    font_size: int = 68
    primary_color: str = "#FFFFFF"
    highlight_color: str = "#FFD426"
    position: str = "bottom"  # bottom | middle | top
    uppercase: bool = True


def _hex_to_ass(hex_color: str, alpha: str = "00") -> str:
    """Convert #RRGGBB to ASS &HAABBGGRR color string."""
    clean = (hex_color or "#FFFFFF").strip().lstrip("#")
    if len(clean) != 6 or not re.fullmatch(r"[0-9a-fA-F]{6}", clean):
        clean = "FFFFFF"
    rr, gg, bb = clean[0:2], clean[2:4], clean[4:6]
    return f"&H{alpha}{bb.upper()}{gg.upper()}{rr.upper()}"


def _format_srt_time(seconds: float) -> str:
    ms_total = max(0, int(round(seconds * 1000)))
    h = ms_total // 3600000
    m = (ms_total % 3600000) // 60000
    s = (ms_total % 60000) // 1000
    ms = ms_total % 1000
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def _format_ass_time(seconds: float) -> str:
    cs_total = max(0, int(round(seconds * 100)))
    h = cs_total // 360000
    m = (cs_total % 360000) // 6000
    s = (cs_total % 6000) // 100
    cs = cs_total % 100
    return f"{h:d}:{m:02d}:{s:02d}.{cs:02d}"


def write_srt(cues: Iterable[CaptionCue], out_path: str | Path) -> Path:
    """Write standard SRT subtitle file for the clip."""
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for idx, cue in enumerate(cues, start=1):
        txt = (cue.text or "").strip()
        if not txt:
            continue
        lines.append(f"{idx}\n{_format_srt_time(cue.start)} --> {_format_srt_time(cue.end)}\n{txt}\n")
    content = "\n".join(lines)
    p.write_text(content, encoding="utf-8")
    return p


def format_srt_text(cues: Iterable[CaptionCue]) -> str:
    """Return SRT subtitle content as a string without touching disk."""
    lines = []
    for idx, cue in enumerate(cues, start=1):
        txt = (cue.text or "").strip()
        if not txt:
            continue
        lines.append(f"{idx}\n{_format_srt_time(cue.start)} --> {_format_srt_time(cue.end)}\n{txt}\n")
    return "\n".join(lines)


def _style_ass_line(text: str, style: CaptionStyle) -> str:
    """Apply ASS inline highlight color to hook/emphasis words while escaping braces."""
    raw = text.upper() if style.uppercase else text
    raw = raw.replace("{", "(").replace("}", ")").replace("\\", "")
    hi_ass = _hex_to_ass(style.highlight_color)
    pr_ass = _hex_to_ass(style.primary_color)
    out_words = []
    for tok in raw.split():
        clean = re.sub(r"[^a-z0-9!?]", "", tok.lower())
        if clean in HOOK_WORDS or any(ch.isdigit() for ch in tok) or "?" in tok or "!" in tok:
            out_words.append(f"{{\\c{hi_ass}}}{tok}{{\\c{pr_ass}}}")
        else:
            out_words.append(tok)
    return " ".join(out_words)


def write_ass(
    cues: Iterable[CaptionCue],
    out_path: str | Path,
    style: CaptionStyle,
    width: int = 1080,
    height: int = 1920,
) -> Path:
    """Generate styled ASS subtitle file sized for 9:16 vertical export."""
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)

    primary = _hex_to_ass(style.primary_color)
    if style.preset == "clean_minimal":
        border_style = 1
        outline = 2.5
        shadow = 2.0
        back = "&H80000000"
        bold = 0
    elif style.preset == "boxed_neon":
        border_style = 3
        outline = 12.0
        shadow = 0.0
        back = "&HAA0A0E1A"
        bold = -1
    else:  # viral_bold
        border_style = 1
        outline = 5.5
        shadow = 2.5
        back = "&H99000000"
        bold = -1

    if style.position == "top":
        align, margin_v = 8, 220
    elif style.position == "middle":
        align, margin_v = 5, 0
    else:
        align, margin_v = 2, 280

    font_sz = max(34, min(110, int(style.font_size)))
    header = (
        "[Script Info]\n"
        "ScriptType: v4.00+\n"
        f"PlayResX: {width}\n"
        f"PlayResY: {height}\n"
        "WrapStyle: 2\n"
        "ScaledBorderAndShadow: yes\n\n"
        "[V4+ Styles]\n"
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
        "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
        "Alignment, MarginL, MarginR, MarginV, Encoding\n"
        f"Style: Default,Arial,{font_sz},{primary},&H00FFFFFF,&H00000000,{back},"
        f"{bold},0,0,0,100,100,0,0,{border_style},{outline},{shadow},{align},70,70,{margin_v},1\n\n"
        "[Events]\n"
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
    )
    events = []
    for cue in cues:
        txt = (cue.text or "").strip()
        if not txt or cue.end <= cue.start:
            continue
        styled = _style_ass_line(txt, style)
        events.append(f"Dialogue: 0,{_format_ass_time(cue.start)},{_format_ass_time(cue.end)},Default,,0,0,0,,{styled}")

    p.write_text(header + "\n".join(events) + "\n", encoding="utf-8")
    return p


def build_vertical_vf(crop_mode: str, face_center_x: float, width: int, height: int) -> str:
    """Construct FFmpeg video filter for 9:16 vertical framing."""
    cx = 0.5 if crop_mode == "center" else max(0.08, min(0.92, float(face_center_x)))
    if crop_mode == "blur_fit":
        return (
            f"split=2[bg][fg];"
            f"[bg]scale={width}:{height}:force_original_aspect_ratio=increase,"
            f"crop={width}:{height},gblur=sigma=28[b];"
            f"[fg]scale={width}:{height}:force_original_aspect_ratio=decrease[f];"
            f"[b][f]overlay=(W-w)/2:(H-h)/2,setsar=1"
        )
    return (
        f"scale={width}:{height}:force_original_aspect_ratio=increase,"
        f"crop={width}:{height}:'max(0,min(iw-{width},iw*{cx:.4f}-{width}/2))':'(ih-{height})/2',"
        f"setsar=1"
    )


def render_clip(
    source_video: VideoInfo,
    clip: ViralClip,
    out_path: str | Path,
    style: CaptionStyle | None = None,
    burn_captions: bool = False,
    width: int = 1080,
    height: int = 1920,
    preset: str = "fast",
    crf: int = 20,
) -> Path:
    """Render a vertical 9:16 MP4 clip, optionally burning edited ASS captions."""
    ffmpeg = ensure_ffmpeg()
    if not ffmpeg:
        raise RuntimeError("Server-side FFmpeg is unavailable in cloud serverless mode.")
    out_file = Path(out_path).resolve()
    out_file.parent.mkdir(parents=True, exist_ok=True)

    duration = max(1.0, min(120.0, float(clip.end) - float(clip.start)))
    vf = build_vertical_vf(clip.crop_mode, clip.face_center_x, width, height)

    ass_file: Path | None = None
    if burn_captions and clip.captions:
        ass_file = out_file.with_suffix(".ass")
        write_ass(clip.captions, ass_file, style or CaptionStyle(), width=width, height=height)
        vf = f"{vf},ass={ass_file.name}"

    cmd = [
        ffmpeg,
        "-y",
        "-ss",
        f"{clip.start:.3f}",
        "-i",
        source_video.path,
        "-t",
        f"{duration:.3f}",
        "-vf",
        vf,
        "-c:v",
        "libx264",
        "-preset",
        preset,
        "-crf",
        str(crf),
        "-pix_fmt",
        "yuv420p",
    ]
    if source_video.has_audio:
        cmd.extend(["-c:a", "aac", "-b:a", "160k"])
    else:
        cmd.extend(["-an"])
    cmd.extend(["-movflags", "+faststart", out_file.name])

    proc = subprocess.run(
        cmd,
        cwd=str(out_file.parent),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if ass_file and ass_file.exists():
        ass_file.unlink(missing_ok=True)
    if proc.returncode != 0 or not out_file.exists():
        raise RuntimeError(f"FFmpeg render failed for {clip.clip_id}: {proc.stderr[-500:]}")
    return out_file
