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

    # Verify minimum 30s live-cap stream still yields >= 10 clips cleanly
    short_path = tmp / "demo_30s.mp4"
    short_info = mi.generate_demo_video(short_path, duration=30)
    short_clips = vd.detect_viral_clips(short_info, target_clips=10, model_name="tiny")
    assert len(short_clips) >= 10, f"Expected >= 10 clips on 30s capture, got {len(short_clips)}"
    print("UNIT PIPELINE TESTS PASSED!")


def _http_json(url: str, method: str = "GET", payload: dict | None = None) -> dict:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.loads(resp.read().decode("utf-8"))


def test_live_http_server(tmp: Path) -> None:
    print("[HTTP] Starting live Uvicorn server and testing full web app API workflow...")
    port = 8765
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
    try:
        for _ in range(100):
            if proc.poll() is not None:
                lf.flush()
                raise RuntimeError(f"Uvicorn exited early ({proc.returncode}):\n{log_file.read_text(encoding='utf-8')}")
            try:
                res = _http_json(f"{base}/api/health")
                if res.get("ok"):
                    break
            except Exception:
                time.sleep(0.25)
        else:
            lf.flush()
            raise RuntimeError(f"Uvicorn failed to respond on /api/health:\n{log_file.read_text(encoding='utf-8')}")

        with urllib.request.urlopen(f"{base}/", timeout=10) as resp:
            html = resp.read().decode("utf-8")
            assert "Caption Editing Section" in html and "ViralCuts" in html
            assert 'value="30"' in html and 'value="120"' in html and "2 min" in html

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

        with urllib.request.urlopen(f"{base}{first_clip['preview_url']}", timeout=20) as resp:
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
                "start": first_clip["start"],
                "end": min(first_clip["end"], first_clip["start"] + 10.0),
                "crop_mode": "blur_fit",
            },
        )
        assert trimmed["crop_mode"] == "blur_fit"

        exp = _http_json(f"{base}/api/jobs/{created_job_id}/clips/{clip_id}/export", method="POST")
        assert exp["exported"] is True and exp["size_bytes"] > 10000

        dl_mp4 = tmp / "downloaded_1080p.mp4"
        with urllib.request.urlopen(f"{base}{exp['download_url']}", timeout=30) as resp:
            dl_mp4.write_bytes(resp.read())
        dl_info = mi.probe_video(str(dl_mp4))
        assert dl_info.width == 1080 and dl_info.height == 1920

        with urllib.request.urlopen(f"{base}/api/jobs/{created_job_id}/clips/{clip_id}/captions.srt", timeout=10) as resp:
            srt_text = resp.read().decode("utf-8")
            assert "EDITED VIRAL HOOK" in srt_text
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("unit", "http", "all"), default="all")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        if args.mode in ("unit", "all"):
            test_pipeline_components(tmp)
        if args.mode in ("http", "all"):
            test_live_http_server(tmp)


if __name__ == "__main__":
    main()
