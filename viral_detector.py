"""Viral engagement detection engine combining audio, Whisper transcript, and visual dynamics."""

from __future__ import annotations

import math
import os
import re
import subprocess
import threading
from dataclasses import dataclass, field
from typing import Callable, Optional

import cv2
import numpy as np
import whisper

from media_ingest import VideoInfo, ensure_ffmpeg

# ponytail: global lock & single-process cache for CPU Whisper model inference
_WHISPER_LOCK = threading.Lock()
_MODEL_CACHE: dict[str, whisper.Whisper] = {}

HOOK_WORDS = {
    "wait", "stop", "secret", "truth", "nobody", "never", "always", "why",
    "how", "actually", "literally", "crazy", "insane", "mistake", "wrong",
    "first", "best", "worst", "shocking", "finally", "listen", "watch",
    "biggest", "reason", "million", "billion", "hundred", "percent", "lose",
    "viral", "hack", "trick", "warning", "real", "problem", "amazing", "chat",
}


@dataclass
class CaptionCue:
    id: str
    start: float
    end: float
    text: str


@dataclass
class ViralClip:
    clip_id: str
    rank: int
    title: str
    start: float
    end: float
    duration: float
    viral_score: int
    scores: dict[str, int]
    reasons: list[str]
    hook_text: str
    face_center_x: float
    crop_mode: str = "smart"
    captions: list[CaptionCue] = field(default_factory=list)
    preview_url: str = ""
    export_url: str = ""
    exported: bool = False


def get_whisper_model(model_name: str = "tiny") -> whisper.Whisper:
    model_name = model_name if model_name in ("tiny", "base", "small") else "tiny"
    if model_name not in _MODEL_CACHE:
        _MODEL_CACHE[model_name] = whisper.load_model(model_name, device="cpu")
    return _MODEL_CACHE[model_name]


def extract_audio_pcm(video_path: str, sample_rate: int = 16000) -> np.ndarray:
    """Decode mono 16kHz float32 audio array directly via ffmpeg pipe."""
    ffmpeg = ensure_ffmpeg()
    proc = subprocess.run(
        [
            ffmpeg,
            "-v",
            "error",
            "-i",
            video_path,
            "-vn",
            "-ac",
            "1",
            "-ar",
            str(sample_rate),
            "-f",
            "f32le",
            "pipe:1",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    if proc.returncode != 0 or not proc.stdout:
        return np.zeros(0, dtype=np.float32)
    return np.frombuffer(proc.stdout, dtype=np.float32).copy()


def _norm_array(arr: np.ndarray) -> np.ndarray:
    if len(arr) == 0:
        return arr
    hi = float(np.percentile(arr, 95))
    lo = float(np.percentile(arr, 5))
    if hi <= lo + 1e-8:
        return np.zeros_like(arr, dtype=np.float32)
    return np.clip((arr - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)


def compute_audio_timeline(audio: np.ndarray, duration: float, sr: int = 16000) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-second normalized audio energy and excitement surge."""
    n_sec = max(1, int(math.ceil(duration)))
    rms = np.zeros(n_sec, dtype=np.float32)
    if len(audio) > 0:
        for s in range(n_sec):
            chunk = audio[s * sr : min(len(audio), (s + 1) * sr)]
            if len(chunk) > 0:
                rms[s] = float(np.sqrt(np.mean(chunk * chunk)))

    rms_norm = _norm_array(rms)
    # Local 9s baseline to highlight sudden excitement bursts over ambient speech
    kernel = np.ones(9, dtype=np.float32) / 9.0
    baseline = np.convolve(rms_norm, kernel, mode="same")
    surge = np.clip(rms_norm - baseline * 0.75, 0.0, 1.0)
    energy = np.clip(0.55 * rms_norm + 0.45 * _norm_array(surge), 0.0, 1.0)
    return rms_norm, energy


def compute_visual_timeline(video_path: str, duration: float) -> tuple[np.ndarray, np.ndarray]:
    """Sample 1 fps frames to extract visual motion score and speaker face X center."""
    n_sec = max(1, int(math.ceil(duration)))
    motion = np.zeros(n_sec, dtype=np.float32)
    face_x = np.full(n_sec, np.nan, dtype=np.float32)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return motion, np.full(n_sec, 0.5, dtype=np.float32)

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    step = max(1, int(round(fps)))
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    face_det = cv2.CascadeClassifier()
    if os.path.exists(cascade_path):
        face_det.load(cascade_path)
    has_cascade = not face_det.empty()

    prev_gray = None
    frame_idx = 0
    sec_idx = 0
    while sec_idx < n_sec:
        ok = cap.grab()
        if not ok:
            break
        if frame_idx % step == 0:
            ok2, frame = cap.retrieve()
            if not ok2 or frame is None:
                break
            h, w = frame.shape[:2]
            scale = 320.0 / max(1, w)
            small = cv2.resize(frame, (320, max(180, int(h * scale))))
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            if prev_gray is not None and prev_gray.shape == gray.shape:
                diff = cv2.absdiff(gray, prev_gray)
                motion[sec_idx] = float(np.mean(diff)) / 255.0
                # Motion-centroid fallback for subject X-tracking when no face is found
                col_energy = np.mean(diff, axis=0)
                if float(np.sum(col_energy)) > 25.0:
                    xs = np.linspace(0.0, 1.0, len(col_energy))
                    face_x[sec_idx] = float(np.sum(xs * col_energy) / np.sum(col_energy))
            prev_gray = gray

            if has_cascade:
                faces = face_det.detectMultiScale(gray, scaleFactor=1.15, minNeighbors=4, minSize=(26, 26))
                if len(faces) > 0:
                    fx, _, fw, _ = max(faces, key=lambda b: b[2] * b[3])
                    face_x[sec_idx] = float(fx + fw * 0.5) / float(small.shape[1])
            sec_idx += 1
        frame_idx += 1

    cap.release()
    motion_norm = _norm_array(motion)
    # Forward/back fill NaN face positions or default to 0.5
    valid = np.where(~np.isnan(face_x))[0]
    if len(valid) == 0:
        face_filled = np.full(n_sec, 0.5, dtype=np.float32)
    else:
        face_filled = np.interp(np.arange(n_sec), valid, face_x[valid]).astype(np.float32)
    return motion_norm, face_filled


def transcribe_audio_slice(
    audio: np.ndarray,
    offset_sec: float = 0.0,
    model_name: str = "tiny",
    sr: int = 16000,
) -> list[dict]:
    """Run Whisper with word timestamps on an audio slice and return word dicts."""
    if len(audio) < sr * 0.5:
        return []
    model = get_whisper_model(model_name)
    with _WHISPER_LOCK:
        res = model.transcribe(
            audio,
            word_timestamps=True,
            fp16=False,
            verbose=False,
            condition_on_previous_text=False,
        )
    words: list[dict] = []
    for seg in res.get("segments") or []:
        seg_words = seg.get("words") or []
        if seg_words:
            for w in seg_words:
                txt = (w.get("word") or "").strip()
                if not txt:
                    continue
                ws = float(w.get("start") or seg.get("start") or 0.0) + offset_sec
                we = float(w.get("end") or (ws - offset_sec + 0.25)) + offset_sec
                words.append({"start": round(ws, 3), "end": round(max(ws + 0.08, we), 3), "word": txt})
        else:
            txt = (seg.get("text") or "").strip()
            if txt:
                ws = float(seg.get("start") or 0.0) + offset_sec
                we = float(seg.get("end") or ws - offset_sec + 1.5) + offset_sec
                tokens = txt.split()
                step = max(0.12, (we - ws) / max(1, len(tokens)))
                for idx, tok in enumerate(tokens):
                    t0 = ws + idx * step
                    words.append({"start": round(t0, 3), "end": round(t0 + step, 3), "word": tok})
    return words


def build_caption_cues(words: list[dict], clip_start: float, clip_end: float, max_words: int = 4) -> list[CaptionCue]:
    """Group Whisper word timestamps into punchy viral caption cues relative to clip_start."""
    scoped = [
        {
            "start": max(0.0, w["start"] - clip_start),
            "end": min(clip_end - clip_start, w["end"] - clip_start),
            "word": w["word"],
        }
        for w in words
        if w["end"] > clip_start + 0.05 and w["start"] < clip_end - 0.05
    ]
    if not scoped:
        return []

    cues: list[CaptionCue] = []
    buf: list[dict] = []
    for idx, w in enumerate(scoped):
        buf.append(w)
        text_len = sum(len(x["word"]) + 1 for x in buf)
        ends_sentence = bool(re.search(r"[.!?]$", w["word"]))
        gap_next = (scoped[idx + 1]["start"] - w["end"]) if idx + 1 < len(scoped) else 1.0
        if len(buf) >= max_words or text_len >= 26 or ends_sentence or gap_next > 0.45:
            c0 = round(buf[0]["start"], 2)
            c1 = round(max(c0 + 0.25, buf[-1]["end"]), 2)
            cues.append(
                CaptionCue(
                    id=f"cue-{len(cues) + 1}",
                    start=c0,
                    end=c1,
                    text=" ".join(x["word"] for x in buf).strip(),
                )
            )
            buf = []
    if buf:
        c0 = round(buf[0]["start"], 2)
        c1 = round(max(c0 + 0.25, buf[-1]["end"]), 2)
        cues.append(
            CaptionCue(
                id=f"cue-{len(cues) + 1}",
                start=c0,
                end=c1,
                text=" ".join(x["word"] for x in buf).strip(),
            )
        )
    return cues


def _score_word_hook(word_text: str) -> float:
    clean = re.sub(r"[^a-z0-9!?]", "", word_text.lower())
    score = 0.0
    if clean in HOOK_WORDS:
        score += 1.0
    if "?" in word_text or "!" in word_text:
        score += 0.9
    if any(ch.isdigit() for ch in word_text):
        score += 0.6
    return score


def _words_from_pre_subs(pre_subs: list[dict]) -> list[dict]:
    words: list[dict] = []
    for cue in pre_subs:
        tokens = (cue.get("text") or "").split()
        if not tokens:
            continue
        s0 = float(cue["start"])
        s1 = max(s0 + 0.3, float(cue["end"]))
        step = (s1 - s0) / len(tokens)
        for i, tok in enumerate(tokens):
            words.append({"start": round(s0 + i * step, 3), "end": round(s0 + (i + 1) * step, 3), "word": tok})
    return words


def detect_viral_clips(
    video: VideoInfo,
    target_clips: int = 10,
    model_name: str = "tiny",
    crop_mode: str = "smart",
    pre_subs: Optional[list[dict]] = None,
    progress_cb: Optional[Callable[[str, float], None]] = None,
) -> list[ViralClip]:
    """Analyze video/audio/speech and return >= target_clips ranked vertical clip candidates."""
    target_clips = max(10, int(target_clips))
    duration = max(1.0, float(video.duration))
    n_sec = max(1, int(math.ceil(duration)))
    sr = 16000

    if progress_cb:
        progress_cb("Extracting audio energy & excitement peaks...", 0.36)
    audio = extract_audio_pcm(video.path, sample_rate=sr) if video.has_audio else np.zeros(0, dtype=np.float32)
    rms_norm, audio_energy = compute_audio_timeline(audio, duration, sr=sr)

    if progress_cb:
        progress_cb("Analyzing visual motion & speaker face positions...", 0.44)
    motion_norm, face_x = compute_visual_timeline(video.path, duration)

    # Decide speech transcription strategy (full for <= 9 min, smart top windows + pre_subs for long streams)
    words: list[dict] = []
    full_transcribed = False
    if len(audio) > sr and duration <= 540:
        if progress_cb:
            progress_cb(f"Transcribing speech with Whisper ({model_name})...", 0.52)
        words = transcribe_audio_slice(audio, offset_sec=0.0, model_name=model_name, sr=sr)
        full_transcribed = True
    elif pre_subs:
        words = _words_from_pre_subs(pre_subs)
    elif len(audio) > sr:
        if progress_cb:
            progress_cb(f"Transcribing top high-energy segments with Whisper ({model_name})...", 0.52)
        combined_fast = 0.7 * audio_energy + 0.3 * motion_norm
        slice_len = 45.0
        # Pick evenly spaced + top peaks covering ~14 windows (~10.5 min max audio)
        step = max(25.0, duration / 16.0)
        anchors = sorted({min(max(0.0, i * step), max(0.0, duration - slice_len)) for i in range(16)})
        peak_order = np.argsort(combined_fast)[::-1]
        for idx in peak_order:
            if len(anchors) >= 18:
                break
            t0 = max(0.0, float(idx) - 10.0)
            if all(abs(t0 - a) > 22.0 for a in anchors):
                anchors.append(min(t0, max(0.0, duration - slice_len)))
        for a in sorted(anchors):
            s_idx = int(a * sr)
            e_idx = min(len(audio), int((a + slice_len) * sr))
            words.extend(transcribe_audio_slice(audio[s_idx:e_idx], offset_sec=a, model_name=model_name, sr=sr))

    if progress_cb:
        progress_cb("Scoring viral hooks, pacing & ranking top clips...", 0.68)

    # Build 1s speech pacing & hook timelines
    speech_wps = np.zeros(n_sec, dtype=np.float32)
    hook_sec = np.zeros(n_sec, dtype=np.float32)
    for w in words:
        sec = min(n_sec - 1, max(0, int(w["start"])))
        speech_wps[sec] += 1.0
        hook_sec[sec] += _score_word_hook(w["word"])

    pacing_norm = np.clip(speech_wps / 3.8, 0.0, 1.0).astype(np.float32)
    hook_norm = _norm_array(hook_sec) if float(np.max(hook_sec)) > 0 else np.zeros(n_sec, dtype=np.float32)

    timeline = (
        0.34 * audio_energy
        + 0.28 * hook_norm
        + 0.22 * pacing_norm
        + 0.16 * motion_norm
    )

    # Determine adaptive clip length bounds so >= 10 clips fit cleanly
    if duration >= 320:
        min_len, max_len, target_len = 18.0, 42.0, 28.0
    elif duration >= 160:
        min_len, max_len, target_len = 13.0, 24.0, 17.0
    elif duration >= 70:
        min_len, max_len, target_len = 9.0, 16.0, 12.0
    else:
        min_len = max(3.5, duration * 0.16)
        max_len = max(min_len + 2.0, duration * 0.35)
        target_len = (min_len + max_len) * 0.5

    # Generate candidate windows around local peaks, hook word starts, and uniform coverage
    cand_starts: set[float] = set()
    stride = max(2.0, duration / max(32, target_clips * 4))
    t = 0.0
    while t <= max(0.0, duration - min_len):
        cand_starts.add(round(t, 1))
        t += stride

    # Add Whisper pause-preceded sentence starts (great natural entry points)
    for idx, w in enumerate(words):
        prev_end = words[idx - 1]["end"] if idx > 0 else -1.0
        if idx == 0 or (w["start"] - prev_end) >= 0.35 or _score_word_hook(w["word"]) >= 1.0:
            if w["start"] <= max(0.0, duration - min_len):
                cand_starts.add(round(w["start"], 1))

    # Add audio/timeline peak anchors shifted 3s back for context lead-in
    top_secs = np.argsort(timeline)[::-1][: max(25, target_clips * 3)]
    for sec in top_secs:
        cand_starts.add(round(max(0.0, min(float(sec) - 3.0, duration - min_len)), 1))

    scored_cands = []
    for raw_start in sorted(cand_starts):
        # Snap start to nearest word start within +-1.5s if close
        start = raw_start
        if words:
            nearby = [w["start"] for w in words if abs(w["start"] - raw_start) <= 1.5]
            if nearby:
                start = max(0.0, min(nearby, key=lambda x: abs(x - raw_start)))

        end = min(duration, start + target_len)
        if end - start < min_len:
            start = max(0.0, end - min_len)
        # Snap end to a sentence/pause boundary within +-3s if available
        if words:
            end_cands = [
                w["end"]
                for i, w in enumerate(words)
                if start + min_len <= w["end"] <= min(duration, start + max_len)
                and (
                    re.search(r"[.!?]$", w["word"])
                    or (i + 1 < len(words) and words[i + 1]["start"] - w["end"] >= 0.28)
                )
            ]
            if end_cands:
                end = min(end_cands, key=lambda x: abs(x - (start + target_len)))

        if end - start < min(4.0, duration * 0.2):
            continue

        s0 = max(0, min(n_sec - 1, int(math.floor(start))))
        s1 = max(s0 + 1, min(n_sec, int(math.ceil(end))))
        hook_end = min(s1, s0 + 5)

        a_score = float(np.mean(audio_energy[s0:s1]) * 0.6 + np.max(audio_energy[s0:s1]) * 0.4)
        p_score = float(np.mean(pacing_norm[s0:s1]))
        subject_active = float(np.mean(np.abs(face_x[s0:s1] - 0.5) > 0.015))
        v_score = float(np.mean(motion_norm[s0:s1]) * 0.72 + subject_active * 0.28)
        h_score = float(min(1.0, np.sum(hook_sec[s0:hook_end]) / 2.2 + np.mean(hook_norm[s0:s1]) * 0.4))

        # Slight bonus for non-silent opening and crisp duration in sweet spot
        sweet_spot = 1.0 - min(0.4, abs((end - start) - target_len) / max(10.0, target_len))
        raw_total = (0.34 * a_score + 0.28 * h_score + 0.22 * p_score + 0.16 * v_score) * (0.88 + 0.12 * sweet_spot)
        viral_score = int(round(max(45.0, min(99.0, 48.0 + raw_total * 51.0))))

        clip_words = [w["word"] for w in words if w["end"] > start and w["start"] < end]
        hook_snippet = " ".join(clip_words[:10]).strip()
        avg_face_x = float(np.median(face_x[s0:s1])) if s1 > s0 else 0.5

        reasons = []
        if h_score >= 0.45:
            reasons.append("Strong Opening Hook")
        if a_score >= 0.50:
            reasons.append("Vocal Energy Peak")
        if p_score >= 0.45:
            reasons.append("High Speech Pacing")
        if v_score >= 0.40:
            reasons.append("Dynamic Visual Motion")
        if not reasons:
            reasons.append("Balanced Story Segment")

        scored_cands.append(
            {
                "start": round(start, 2),
                "end": round(end, 2),
                "viral_score": viral_score,
                "scores": {
                    "audio": int(round(min(99, 40 + a_score * 59))),
                    "hook": int(round(min(99, 40 + h_score * 59))),
                    "pacing": int(round(min(99, 40 + p_score * 59))),
                    "visual": int(round(min(99, 40 + v_score * 59))),
                },
                "reasons": reasons[:3],
                "hook_text": hook_snippet,
                "face_center_x": round(avg_face_x, 3),
            }
        )

    # Sort descending by score; greedy NMS across progressively relaxed overlap thresholds to guarantee >= target_clips
    scored_cands.sort(key=lambda c: (c["viral_score"], c["scores"]["hook"], c["scores"]["audio"]), reverse=True)
    selected: list[dict] = []

    def _overlap_ratio(a: dict, b: dict) -> float:
        inter = max(0.0, min(a["end"], b["end"]) - max(a["start"], b["start"]))
        min_d = max(0.5, min(a["end"] - a["start"], b["end"] - b["start"]))
        return inter / min_d

    for max_ov in (0.20, 0.42, 0.65, 0.85):
        for cand in scored_cands:
            if len(selected) >= target_clips:
                break
            if any(abs(cand["start"] - s["start"]) < 1.5 and abs(cand["end"] - s["end"]) < 1.5 for s in selected):
                continue
            if all(_overlap_ratio(cand, s) <= max_ov for s in selected):
                selected.append(cand)
        if len(selected) >= target_clips:
            break

    # Final safety net for ultra-short source videos: evenly spaced hook entry points up to target_clips
    if len(selected) < target_clips:
        span = max(4.0, min(target_len, duration * 0.5))
        max_start = max(0.0, duration - span)
        for i in range(target_clips):
            if len(selected) >= target_clips:
                break
            st = round((max_start * i / max(1, target_clips - 1)), 2) if max_start > 0 else 0.0
            en = round(min(duration, st + span), 2)
            if any(abs(st - s["start"]) < 0.75 for s in selected):
                st = round(min(max_start, st + 0.8), 2)
                en = round(min(duration, st + span), 2)
            s0 = max(0, min(n_sec - 1, int(st)))
            s1 = max(s0 + 1, min(n_sec, int(math.ceil(en))))
            clip_words = [w["word"] for w in words if w["end"] > st and w["start"] < en]
            selected.append(
                {
                    "start": st,
                    "end": en,
                    "viral_score": max(52, 74 - i * 2),
                    "scores": {"audio": 65, "hook": 64, "pacing": 62, "visual": 60},
                    "reasons": ["Highlight Window"],
                    "hook_text": " ".join(clip_words[:10]).strip(),
                    "face_center_x": round(float(np.median(face_x[s0:s1])), 3),
                }
            )

    # Sort final selected list by viral_score descending and populate captions
    selected.sort(key=lambda c: c["viral_score"], reverse=True)
    clips: list[ViralClip] = []
    for idx, item in enumerate(selected[:target_clips], start=1):
        st, en = item["start"], item["end"]
        cues = build_caption_cues(words, st, en)
        # If long-stream transcription skipped this exact segment, transcribe the clip window now!
        if not cues and not full_transcribed and len(audio) > sr and video.has_audio:
            s_idx = int(st * sr)
            e_idx = min(len(audio), int(en * sr))
            slice_words = transcribe_audio_slice(audio[s_idx:e_idx], offset_sec=st, model_name=model_name, sr=sr)
            cues = build_caption_cues(slice_words, st, en)
            if slice_words and not item["hook_text"]:
                item["hook_text"] = " ".join(w["word"] for w in slice_words[:10]).strip()

        mm = int(st // 60)
        ss = int(st % 60)
        snippet = item["hook_text"]
        if len(snippet) > 46:
            snippet = snippet[:43].rstrip() + "..."
        title = f"#{idx} · {snippet}" if snippet else f"#{idx} · Highlight @ {mm:02d}:{ss:02d}"

        clips.append(
            ViralClip(
                clip_id=f"clip-{idx:02d}",
                rank=idx,
                title=title,
                start=st,
                end=en,
                duration=round(en - st, 2),
                viral_score=item["viral_score"],
                scores=item["scores"],
                reasons=item["reasons"],
                hook_text=item["hook_text"],
                face_center_x=item["face_center_x"],
                crop_mode=crop_mode,
                captions=cues,
            )
        )
    return clips
