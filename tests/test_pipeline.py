"""End-to-end verification tests for ViralCuts (media, detector, renderer, and live HTTP server)."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import media_ingest as mi
import video_renderer as vr
import viral_detector as vd


def test_pipeline_components(tmp: Path) -> None:
    print("[1/3] Testing synthetic stream generation & probing...")
    demo_path = tmp / "demo_stream.mp4"
    info = mi.generate_demo_video(demo_path, duration=120)
    assert info.duration >= 118.0, f"Unexpected duration: {info.duration}"
    assert info.has_audio is True
    assert info.width == 854 and info.height == 480

    print("[2/3] Testing viral engagement detection (>= 10 clips + Whisper captions)...")
    clips = vd.detect_viral_clips(info, target_clips=10, model_name="tiny", crop_mode="smart")
    assert len(clips) >= 10, f"Expected >= 10 clips, got {len(clips)}"
    for i, c in enumerate(clips):
        assert 0.0 <= c.start < c.end <= info.duration + 0.5
        assert 45 <= c.viral_score <= 99
        if i > 0:
            assert clips[i - 1].viral_score >= c.viral_score
    total_cues = sum(len(c.captions) for c in clips)
    assert total_cues > 0, "Expected Whisper auto-detected captions across clips"
    print(f"      -> {len(clips)} clips ranked, {total_cues} total caption cues.")

    print("[3/3] Testing 9:16 vertical rendering (smart, center, blur_fit) & burned ASS captions...")
    sample_clip = next((c for c in clips if c.captions), clips[0])
    for mode in ("smart", "center", "blur_fit"):
        sample_clip.crop_mode = mode
        out_mp4 = tmp / f"out_{mode}.mp4"
        vr.render_clip(
            info,
            sample_clip,
            out_mp4,
            style=vr.CaptionStyle(preset="viral_bold", position="bottom", uppercase=True),
            burn_captions=(mode == "smart"),
            width=1080,
            height=1920,
            preset="ultrafast",
        )
        p_info = mi.probe_video(str(out_mp4))
        assert p_info.width == 1080 and p_info.height == 1920, f"Wrong vertical dims: {p_info}"
        assert p_info.duration >= 3.0

    srt_file = vr.write_srt(sample_clip.captions, tmp / "test.srt")
    assert srt_file.exists() and "-->" in srt_file.read_text(encoding="utf-8")

    # Verify multi-language & VTT subtitle extraction helpers
    assert mi._rank_caption_langs({"es": [], "en-eEY6OEpapPo": [], "hi": []})[0] == "en-eEY6OEpapPo"
    vtt_sample = "WEBVTT\n\n00:00:01.000 --> 00:00:03.200\n<c>Hello</c> viral world!\n"
    vtt_tmp = tmp / "sample.vtt"
    vtt_tmp.write_text(vtt_sample, encoding="utf-8")
    v_cues, v_words = mi._parse_vtt_or_srt_words(vtt_tmp.as_uri())
    assert len(v_cues) == 1 and len(v_words) == 3 and v_words[0]["word"] == "Hello"

    # Verify minimum 30s live-cap stream still yields >= 10 clips cleanly
    short_path = tmp / "demo_30s.mp4"
    short_info = mi.generate_demo_video(short_path, duration=30)
    short_clips = vd.detect_viral_clips(short_info, target_clips=10, model_name="tiny")
    assert len(short_clips) >= 10, f"Expected >= 10 clips on 30s capture, got {len(short_clips)}"
    print("UNIT PIPELINE TESTS PASSED!")


_DIRECT_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _urlopen(url_or_req, timeout: int = 60):
    return _DIRECT_OPENER.open(url_or_req, timeout=timeout)


def _http_json(url: str, method: str = "GET", payload: dict | None = None) -> dict:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with _urlopen(req, timeout=60) as resp:
        return json.loads(resp.read().decode("utf-8"))


def test_live_http_server(tmp: Path) -> None:
    print("[HTTP] Starting live Uvicorn server and testing full web app API workflow...")
    import socket
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    base = f"http://127.0.0.1:{port}"
    log_file = tmp / "uvicorn.log"
    lf = log_file.open("w", encoding="utf-8")
    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "app:app", "--host", "127.0.0.1", "--port", str(port)],
        cwd=str(ROOT),
        stdin=subprocess.DEVNULL,
        stdout=lf,
        stderr=subprocess.STDOUT,
        text=True,
    )
    created_job_id = None
    last_err = ""
    try:
        for _ in range(120):
            if proc.poll() is not None:
                lf.flush()
                raise RuntimeError(f"Uvicorn exited early ({proc.returncode}):\n{log_file.read_text(encoding='utf-8')}")
            try:
                res = _http_json(f"{base}/api/health")
                if res.get("ok"):
                    break
            except Exception as exc:
                last_err = repr(exc)
                time.sleep(0.25)
        else:
            lf.flush()
            raise RuntimeError(f"Uvicorn failed to respond on {base}/api/health ({last_err}):\n{log_file.read_text(encoding='utf-8')}")

        with _urlopen(f"{base}/", timeout=10) as resp:
            html = resp.read().decode("utf-8")
            assert "Caption Editing Section" in html and "ViralCuts" in html
            assert 'value="30"' in html and 'value="120"' in html and "2 min" in html
            assert "set-in-btn" in html and "set-out-btn" in html and "yt-mute-btn" in html and "auto-caption-btn" in html

        try:
            _http_json(f"{base}/api/jobs", method="POST", payload={"url": "not-a-url"})
            raise AssertionError("Expected HTTP 400 for invalid URL")
        except urllib.error.HTTPError as e:
            assert e.code == 400

        # Verify live_seconds outside 30..120s is rejected (enforced 30s to 2 min live cap)
        for bad_cap in (15, 300):
            try:
                _http_json(
                    f"{base}/api/jobs",
                    method="POST",
                    payload={"url": "https://www.youtube.com/watch?v=dQw4w9WgXcQ", "live_seconds": bad_cap},
                )
                raise AssertionError(f"Expected HTTP 422 for live_seconds={bad_cap}")
            except urllib.error.HTTPError as e:
                assert e.code == 422

        created = _http_json(f"{base}/api/jobs/demo?target_clips=10", method="POST")
        created_job_id = created["job_id"]

        job = None
        for _ in range(180):
            job = _http_json(f"{base}/api/jobs/{created_job_id}")
            if job["status"] in ("ready", "error"):
                break
            time.sleep(1.0)
        assert job and job["status"] == "ready", f"Job failed or timed out: {job}"
        assert job["video"]["duration"] <= 121.0, f"Expected <= 2 min demo stream, got {job['video']['duration']}"
        assert len(job["clips"]) >= 10, f"Expected >= 10 clips from API, got {len(job['clips'])}"
        assert all(c["duration"] <= 120.0 for c in job["clips"])

        first_clip = job["clips"][0]
        clip_id = first_clip["clip_id"]

        with _urlopen(f"{base}{first_clip['preview_url']}", timeout=20) as resp:
            assert resp.status == 200
            assert len(resp.read(1024)) == 1024

        edited = _http_json(
            f"{base}/api/jobs/{created_job_id}/clips/{clip_id}/captions",
            method="PUT",
            payload={
                "captions": [
                    {"id": "cue-1", "start": 0.2, "end": 2.4, "text": "EDITED VIRAL HOOK"},
                    {"id": "cue-2", "start": 2.5, "end": 4.8, "text": "Wait until the end!"},
                ],
                "style": {
                    "preset": "boxed_neon",
                    "font_size": 74,
                    "primary_color": "#FFFFFF",
                    "highlight_color": "#14D990",
                    "position": "middle",
                    "uppercase": True,
                },
            },
        )
        assert edited["captions"][0]["text"] == "EDITED VIRAL HOOK"
        assert edited["style"]["preset"] == "boxed_neon"

        trimmed = _http_json(
            f"{base}/api/jobs/{created_job_id}/clips/{clip_id}/trim",
            method="PUT",
            payload={
                "start": first_clip["start"] + 0.5,
                "end": min(first_clip["end"], first_clip["start"] + 10.5),
                "crop_mode": "blur_fit",
            },
        )
        assert trimmed["crop_mode"] == "blur_fit"
        # Cue at 2.5..4.8 shifted by -0.5 -> 2.0..4.3
        assert trimmed["captions"][1]["start"] == 2.0

        exp = _http_json(f"{base}/api/jobs/{created_job_id}/clips/{clip_id}/export", method="POST")
        assert exp["exported"] is True and exp["size_bytes"] > 10000

        dl_mp4 = tmp / "downloaded_1080p.mp4"
        with _urlopen(f"{base}{exp['download_url']}", timeout=30) as resp:
            dl_mp4.write_bytes(resp.read())
        dl_info = mi.probe_video(str(dl_mp4))
        assert dl_info.width == 1080 and dl_info.height == 1920

        with _urlopen(f"{base}/api/jobs/{created_job_id}/clips/{clip_id}/captions.srt", timeout=10) as resp:
            srt_text = resp.read().decode("utf-8")
            assert "EDITED VIRAL HOOK" in srt_text

        # Verify on-demand per-clip Whisper re-transcription endpoint
        re_cap = _http_json(
            f"{base}/api/jobs/{created_job_id}/clips/{clip_id}/transcribe",
            method="POST",
            payload={"model_name": "tiny"},
        )
        assert re_cap["clip_id"] == clip_id and isinstance(re_cap["captions"], list)
        print("LIVE HTTP SERVER TESTS PASSED!")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
        lf.close()
        if created_job_id:
            shutil.rmtree(ROOT / "jobs" / created_job_id, ignore_errors=True)


def test_cloud_serverless_mode() -> None:
    """Verify Vercel serverless bundle imports & runs with cv2/numpy/whisper/imageio_ffmpeg blocked."""
    print("[CLOUD] Testing Vercel serverless mode (VERCEL=1, zero ML/FFmpeg libs)...")
    req_txt = (ROOT / "requirements.txt").read_text(encoding="utf-8")
    for heavy in ("openai-whisper", "torch", "opencv-python", "scipy", "imageio-ffmpeg"):
        assert heavy not in req_txt, f"Heavy dependency {heavy} must stay out of Vercel requirements.txt"
    vercel_cfg = json.loads((ROOT / "vercel.json").read_text(encoding="utf-8"))
    assert "app.py" in vercel_cfg.get("functions", {})
    assert (ROOT / ".vercelignore").exists()

    cloud_script = """
import json, os, sys
os.environ["VERCEL"] = "1"
for blocked in ("cv2", "numpy", "whisper", "imageio_ffmpeg", "torch"):
    sys.modules[blocked] = None
sys.path.insert(0, os.getcwd())

import media_ingest as mi
import viral_detector as vd
import video_renderer as vr
import app as a

assert a.IS_SERVERLESS is True
assert a.HAS_LOCAL_MEDIA is False
h = a.health()
assert h["ok"] is True and h["serverless"] is True and h["local_media"] is False

# 1. Test cloud YouTube heatmap + JSON3 word caption clipping on 120s live stream
meta = {
    "id": "dQw4w9WgXcQ",
    "youtube_id": "dQw4w9WgXcQ",
    "title": "Cloud Live Stream Test",
    "duration": 600.0,
    "is_live": True,
    "heatmap": [{"start_time": i * 10.0, "end_time": i * 10.0 + 8.0, "value": 0.9 - i * 0.03} for i in range(12)],
    "chapters": [{"start_time": 0.0, "title": "Intro"}, {"start_time": 55.0, "title": "Main"}],
    "word_subs": [
        {"start": 2.0 + i * 2.5, "end": 2.4 + i * 2.5, "word": w}
        for i, w in enumerate(["Wait", "nobody", "tells", "you", "the", "secret", "truth!", "Why", "actually", "crazy", "first", "million", "stop", "watch", "never", "best"] * 3)
    ],
}
clips = vd.detect_viral_clips_cloud(meta, target_clips=10, crop_mode="smart", live_seconds=120)
assert len(clips) >= 10, f"Expected >= 10 cloud clips, got {len(clips)}"
assert all(c.end <= 120.05 for c in clips), "Cloud live stream exceeded 2-min live cap!"
assert sum(len(c.captions) for c in clips) > 0

# 2. Test inline serverless demo job & stateless SRT export (simulating cold Lambda with empty _JOBS)
demo_job = a.create_demo_job(target_clips=10)
assert demo_job["status"] == "ready"
assert len(demo_job["clips"]) >= 10
assert demo_job["clips"][0]["source_type"] == "browser_demo"

a._JOBS.clear()
ack = a.update_clip_captions(
    demo_job["job_id"],
    "clip-01",
    a.UpdateCaptionsRequest(
        captions=[a.CaptionCuePayload(id="c1", start=0.1, end=1.8, text="CLOUD STATELESS EDIT")],
    ),
)
assert ack["captions"][0]["text"] == "CLOUD STATELESS EDIT"

srt_resp = a.export_stateless_srt(
    a.StatelessSrtRequest(
        clip_id="clip-01",
        captions=[a.CaptionCuePayload(id="c1", start=0.1, end=1.8, text="CLOUD STATELESS EDIT")],
    )
)
assert b"CLOUD STATELESS EDIT" in srt_resp.body
print("CLOUD SERVERLESS TESTS PASSED!")
"""
    env = dict(**__import__("os").environ)
    env["VERCEL"] = "1"
    proc = subprocess.run(
        [sys.executable, "-c", cloud_script],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Cloud mode test failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
    print(proc.stdout.strip())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("unit", "cloud", "http", "all"), default="all")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        if args.mode in ("unit", "all"):
            test_pipeline_components(tmp)
        if args.mode in ("cloud", "all"):
            test_cloud_serverless_mode()
        if args.mode in ("http", "all"):
            test_live_http_server(tmp)


if __name__ == "__main__":
    main()
