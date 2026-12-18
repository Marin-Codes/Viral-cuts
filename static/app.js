const HOOK_WORDS = new Set([
  "wait", "stop", "secret", "truth", "nobody", "never", "always", "why",
  "how", "actually", "literally", "crazy", "insane", "mistake", "wrong",
  "first", "best", "worst", "shocking", "finally", "listen", "watch",
  "biggest", "reason", "million", "billion", "hundred", "percent", "lose",
  "viral", "hack", "trick", "warning", "real", "problem", "amazing", "chat",
]);

const state = {
  jobId: null,
  job: null,
  selectedClipId: null,
  pollTimer: null,
  saveTimer: null,
  rafId: null,
  localMedia: true,
  ytPlayer: null,
  ytReady: false,
  ytLoading: false,
  ytPending: null,
  ytLoadedVideoId: null,
  ytMuted: false,
  demoPlaying: false,
  demoTime: 0,
  demoLastTs: 0,
  localBlobUrl: null,
  browserAudio16k: null,
  browserAsr: null,
  browserAsrLoading: false,
};

const el = (id) => document.getElementById(id);

function fmtTime(sec) {
  const s = Math.max(0, Math.floor(sec));
  const m = Math.floor(s / 60);
  const r = s % 60;
  return `${String(m).padStart(2, "0")}:${String(r).padStart(2, "0")}`;
}

function getSelectedClip() {
  if (!state.job || !state.job.clips) return null;
  return state.job.clips.find((c) => c.clip_id === state.selectedClipId) || state.job.clips[0] || null;
}

function getActivePlaybackTime() {
  const clip = getSelectedClip();
  if (!clip) return 0;
  if (clip.source_type === "youtube") {
    if (state.ytPlayer && state.ytReady && typeof state.ytPlayer.getCurrentTime === "function") {
      return Math.max(0, state.ytPlayer.getCurrentTime() - clip.start);
    }
    return 0;
  }
  if (clip.source_type === "browser_demo") {
    return state.demoTime;
  }
  const vid = el("clip-video");
  if (clip.source_type === "browser_file") {
    return Math.max(0, (vid.currentTime || clip.start) - clip.start);
  }
  return vid.currentTime || 0;
}

function showBanner(stage, pct, error = null) {
  el("progress-banner").classList.remove("hidden");
  el("progress-stage").textContent = stage;
  el("progress-pct").textContent = `${Math.round(pct * 100)}%`;
  el("progress-fill").style.width = `${Math.max(2, Math.round(pct * 100))}%`;
  const errBox = el("error-box");
  if (error) {
    errBox.textContent = error;
    errBox.classList.remove("hidden");
  } else {
    errBox.classList.add("hidden");
  }
}

function showTrimStatus(msg, isError = false) {
  const badge = el("trim-status");
  if (!badge) return;
  badge.textContent = msg;
  badge.classList.toggle("is-error", isError);
  badge.classList.remove("hidden");
  if (!isError) {
    setTimeout(() => badge.classList.add("hidden"), 2500);
  }
}

function persistLocalJob() {
  try {
    if (state.job && state.job.cloud_mode) {
      const safe = JSON.parse(JSON.stringify(state.job));
      localStorage.setItem("viralcuts_last_job", JSON.stringify(safe));
    }
  } catch (_) {}
}

async function initCapabilities() {
  try {
    const res = await fetch("/api/health");
    if (res.ok) {
      const info = await res.json();
      state.localMedia = Boolean(info.local_media);
      if (!state.localMedia) {
        const expSpan = el("export-clip-btn").querySelector("span");
        if (expSpan) expSpan.textContent = "Export 9:16 Vertical Video";
      }
    }
  } catch (_) {}
  refreshRecentJobs();
}

async function refreshRecentJobs() {
  try {
    const res = await fetch("/api/jobs");
    if (!res.ok) return;
    const jobs = await res.json();
    const sel = el("recent-jobs");
    sel.innerHTML = `<option value="">History (${jobs.length})</option>`;
    for (const j of jobs) {
      const opt = document.createElement("option");
      opt.value = j.job_id;
      opt.textContent = `${j.title.slice(0, 26)} (${j.clip_count})`;
      sel.appendChild(opt);
    }
  } catch (_) {}
}

function openReadyJob(job) {
  state.job = job;
  state.jobId = job.job_id;
  state.selectedClipId = job.clips && job.clips[0] ? job.clips[0].clip_id : null;
  el("analyze-btn").disabled = false;
  el("progress-banner").classList.add("hidden");
  el("empty-state").classList.add("hidden");
  el("studio").classList.remove("hidden");
  persistLocalJob();
  renderStudio();
  refreshRecentJobs();
}

async function pollJob(jobId) {
  state.jobId = jobId;
  if (state.pollTimer) clearInterval(state.pollTimer);

  const tick = async () => {
    try {
      const res = await fetch(`/api/jobs/${jobId}`);
      if (!res.ok) return;
      const job = await res.json();
      state.job = job;

      if (job.status === "error") {
        clearInterval(state.pollTimer);
        showBanner("Failed", 1, job.error || "Unknown processing error");
        el("analyze-btn").disabled = false;
        return;
      }

      if (job.status !== "ready") {
        showBanner(job.stage || "Processing...", job.progress || 0.05);
        return;
      }

      clearInterval(state.pollTimer);
      openReadyJob(job);
    } catch (err) {
      clearInterval(state.pollTimer);
      showBanner("Connection Error", 1, err.message || "Lost connection to server");
      el("analyze-btn").disabled = false;
    }
  };

  await tick();
  state.pollTimer = setInterval(tick, 1100);
}

function renderStudio() {
  const job = state.job;
  if (!job) return;
  const video = job.video || {};
  el("source-title").textContent = video.title || "Detected Clips";
  el("source-meta").textContent = `${job.clips.length} clips · ${fmtTime(video.duration || 0)}`;

  if (!state.selectedClipId && job.clips.length > 0) {
    state.selectedClipId = job.clips[0].clip_id;
  }

  renderClipsList();
  selectClip(state.selectedClipId);
}

function renderClipsList() {
  const list = el("clips-list");
  list.innerHTML = "";
  for (const clip of state.job.clips) {
    const card = document.createElement("div");
    card.className = `clip-card ${clip.clip_id === state.selectedClipId ? "active" : ""}`;
    card.onclick = () => selectClip(clip.clip_id);
    card.innerHTML = `
      <div class="clip-top">
        <div class="clip-title">${escapeHtml(clip.title)}</div>
        <span class="viral-pill tabular">${clip.viral_score}</span>
      </div>
      <div class="clip-meta tabular">
        <span>${fmtTime(clip.start)} &ndash; ${fmtTime(clip.end)} &middot; ${clip.duration}s</span>
        <span>${clip.captions.length} cues</span>
      </div>
      <div class="clip-reason-line">
        <span class="reason-dot" aria-hidden="true"></span>
        <span>${escapeHtml((clip.reasons || []).join(" · "))}</span>
      </div>
    `;
    list.appendChild(card);
  }
}

function ensureYouTubeApi(onReady) {
  if (window.YT && window.YT.Player) {
    onReady();
    return;
  }
  state.ytPending = onReady;
  if (state.ytLoading) return;
  state.ytLoading = true;
  window.onYouTubeIframeAPIReady = () => {
    state.ytLoading = false;
    if (state.ytPending) {
      const fn = state.ytPending;
      state.ytPending = null;
      fn();
    }
  };
  const tag = document.createElement("script");
  tag.src = "https://www.youtube.com/iframe_api";
  document.head.appendChild(tag);
}

function loadYouTubeClip(clip) {
  const thumb = (state.job && state.job.video && state.job.video.thumbnail) || "";
  const blurBg = el("yt-blur-bg");
  if (thumb) {
    blurBg.style.backgroundImage = `url(${thumb})`;
    blurBg.classList.remove("hidden");
  } else {
    blurBg.classList.add("hidden");
  }
  el("yt-stage").className = `yt-stage mode-${clip.crop_mode || "smart"}`;
  el("yt-mute-btn").classList.remove("hidden");

  ensureYouTubeApi(() => {
    if (state.ytPlayer && state.ytReady && typeof state.ytPlayer.seekTo === "function") {
      if (state.ytLoadedVideoId === clip.youtube_id) {
        state.ytPlayer.seekTo(clip.start, true);
        state.ytPlayer.playVideo();
      } else {
        state.ytLoadedVideoId = clip.youtube_id;
        state.ytPlayer.loadVideoById({ videoId: clip.youtube_id, startSeconds: clip.start });
      }
      el("cloud-play-btn").textContent = "Pause";
      return;
    }

    if (state.ytPlayer) {
      try { state.ytPlayer.destroy(); } catch (_) {}
      state.ytPlayer = null;
      state.ytReady = false;
    }

    state.ytLoadedVideoId = clip.youtube_id;
    state.ytPlayer = new window.YT.Player("yt-player", {
      videoId: clip.youtube_id,
      playerVars: {
        start: Math.floor(clip.start),
        autoplay: 1,
        mute: 1,
        controls: 0,
        modestbranding: 1,
        rel: 0,
        playsinline: 1,
      },
      events: {
        onReady: (ev) => {
          state.ytReady = true;
          state.ytMuted = true;
          el("yt-mute-btn").textContent = "Unmute";
          ev.target.seekTo(clip.start, true);
          ev.target.playVideo();
          el("cloud-play-btn").textContent = "Pause";
          if (state.job && state.job.video && state.job.video.needs_duration_sync) {
            const realDur = ev.target.getDuration();
            if (realDur > 20) {
              state.job.video.duration = realDur;
              state.job.video.needs_duration_sync = false;
              el("source-meta").textContent = `${state.job.clips.length} clips · ${fmtTime(realDur)}`;
            }
          }
        },
        onStateChange: (ev) => {
          if (ev.data === window.YT.PlayerState.PLAYING) {
            el("cloud-play-btn").textContent = "Pause";
          } else if (ev.data === window.YT.PlayerState.PAUSED) {
            el("cloud-play-btn").textContent = "Play";
          }
        },
      },
    });
  });
}

function drawDemoFrame(clip, relTime) {
  const canvas = el("demo-canvas");
  const ctx = canvas.getContext("2d");
  const w = canvas.width;
  const h = canvas.height;
  const absT = clip.start + relTime;

  ctx.fillStyle = "#161820";
  ctx.fillRect(0, 0, w, h);

  ctx.fillStyle = "rgba(255, 229, 154, 0.14)";
  ctx.beginPath();
  ctx.arc(w / 2 + Math.sin(absT * 0.7) * 55, 360, 175, 0, Math.PI * 2);
  ctx.fill();

  const cx = w / 2 + Math.sin(absT * 1.1) * 32;
  const cy = 365;
  ctx.fillStyle = "#F7F3EF";
  ctx.beginPath();
  ctx.arc(cx, cy, 88, 0, Math.PI * 2);
  ctx.fill();
  ctx.fillStyle = "#111111";
  ctx.beginPath();
  ctx.ellipse(cx - 24, cy - 12, 8, 13, 0, 0, Math.PI * 2);
  ctx.ellipse(cx + 24, cy - 12, 8, 13, 0, 0, Math.PI * 2);
  ctx.fill();

  for (let i = 0; i < 18; i++) {
    const bh = 16 + Math.abs(Math.sin(absT * 5 + i * 0.6)) * 54;
    ctx.fillStyle = i % 3 === 0 ? "#FFE59A" : i % 3 === 1 ? "#B7E1D1" : "#FFB5C1";
    ctx.fillRect(68 + i * 23, 560 - bh / 2, 12, bh);
  }

  ctx.fillStyle = "#FFFFFF";
  ctx.font = "700 20px system-ui, sans-serif";
  ctx.fillText(`VIRALCUTS CLOUD · ${clip.clip_id.toUpperCase()}`, 38, 66);
  ctx.fillStyle = "#FFE59A";
  ctx.font = "600 18px system-ui, sans-serif";
  ctx.fillText(`SCORE ${clip.viral_score}/100 · ${fmtTime(absT)}`, 38, 98);
}

function setVideoStartSafely(vid, startTime) {
  const applySeek = () => {
    try {
      vid.currentTime = startTime;
    } catch (_) {}
  };
  if (vid.readyState >= 1) {
    applySeek();
  } else {
    vid.addEventListener("loadedmetadata", applySeek, { once: true });
  }
}

function selectClip(clipId) {
  state.selectedClipId = clipId;
  renderClipsList();
  const clip = getSelectedClip();
  if (!clip) return;

  const s = clip.scores || {};
  el("active-clip-title").textContent = clip.title;
  el("active-score-badge").textContent = `${clip.viral_score}/100`;
  el("active-clip-metrics").textContent =
    `Audio ${s.audio || 0} · Hook ${s.hook || 0} · Pace ${s.pacing || 0} · Motion ${s.visual || 0}`;

  const vid = el("clip-video");
  const ytStage = el("yt-stage");
  const demoCanvas = el("demo-canvas");
  const transport = el("cloud-transport");
  const phoneFrame = el("phone-frame");
  const expNote = el("export-note");
  phoneFrame.className = `phone-frame mode-${clip.crop_mode || "smart"}`;
  expNote.classList.add("hidden");
  el("yt-mute-btn").classList.add("hidden");

  if (state.rafId) cancelAnimationFrame(state.rafId);
  state.demoPlaying = false;
  state.demoTime = 0;

  if (clip.source_type !== "youtube" && state.ytPlayer && state.ytReady) {
    try { state.ytPlayer.pauseVideo(); } catch (_) {}
  }

  if (clip.source_type === "youtube" && clip.youtube_id) {
    vid.pause();
    vid.classList.add("hidden");
    demoCanvas.classList.add("hidden");
    ytStage.classList.remove("hidden");
    transport.classList.remove("hidden");
    el("cloud-seek").max = clip.duration;
    el("cloud-seek").value = 0;
    el("cloud-time").textContent = `00:00 / ${fmtTime(clip.duration)}`;
    loadYouTubeClip(clip);
    state.rafId = requestAnimationFrame(syncLoop);
  } else if (clip.source_type === "browser_demo") {
    vid.pause();
    vid.classList.add("hidden");
    ytStage.classList.add("hidden");
    demoCanvas.classList.remove("hidden");
    transport.classList.remove("hidden");
    el("cloud-seek").max = clip.duration;
    el("cloud-seek").value = 0;
    el("cloud-time").textContent = `00:00 / ${fmtTime(clip.duration)}`;
    state.demoPlaying = true;
    state.demoLastTs = performance.now();
    el("cloud-play-btn").textContent = "Pause";
    drawDemoFrame(clip, 0);
    state.rafId = requestAnimationFrame(syncLoop);
  } else if (clip.source_type === "browser_file") {
    ytStage.classList.add("hidden");
    demoCanvas.classList.add("hidden");
    transport.classList.add("hidden");
    vid.classList.remove("hidden");
    if (vid.src !== clip.preview_url) {
      vid.src = clip.preview_url;
      vid.load();
    }
    setVideoStartSafely(vid, clip.start);
  } else {
    ytStage.classList.add("hidden");
    demoCanvas.classList.add("hidden");
    transport.classList.add("hidden");
    vid.classList.remove("hidden");
    vid.src = `${clip.preview_url}?t=${Date.now()}`;
    vid.load();
  }

  el("trim-start").value = clip.start;
  el("trim-end").value = clip.end;
  el("clip-crop-mode").value = clip.crop_mode || "smart";

  const st = clip.style || {
    preset: "viral_bold",
    font_size: 68,
    primary_color: "#FFFFFF",
    highlight_color: "#FFE59A",
    position: "bottom",
    uppercase: true,
  };
  clip.style = st;

  el("cap-preset").value = st.preset;
  el("cap-position").value = st.position;
  el("cap-size").value = st.font_size;
  el("cap-size-val").textContent = st.font_size;
  el("cap-highlight").value = st.highlight_color || "#FFE59A";
  el("cap-uppercase").checked = st.uppercase;

  const expSpan = el("export-clip-btn").querySelector("span");
  if (expSpan) {
    if (state.localMedia) {
      expSpan.textContent = "Export 1080p Vertical MP4";
    } else if (clip.source_type === "youtube") {
      expSpan.textContent = "Export .SRT + FFmpeg Recipe";
    } else {
      expSpan.textContent = "Export 9:16 Burned Video";
    }
  }

  el("download-srt-link").href = `/api/jobs/${state.jobId}/clips/${clip.clip_id}/captions.srt`;
  renderCueEditor();
  updateLiveOverlay();
}

function renderCueEditor() {
  const clip = getSelectedClip();
  const container = el("cue-list");
  container.innerHTML = "";
  if (!clip) return;

  if (clip.captions.length === 0) {
    container.innerHTML = `<p class="muted">No spoken captions auto-detected in this window. Click "+ Cue at Playhead" to add custom captions.</p>`;
    return;
  }

  clip.captions.forEach((cue, idx) => {
    const row = document.createElement("div");
    row.className = "cue-row";
    row.dataset.cueId = cue.id;
    row.innerHTML = `
      <div class="cue-times">
        <button class="cue-icon-btn seek-btn" type="button" title="Jump to cue">▶</button>
        <input class="cue-start" type="number" step="0.1" min="0" value="${cue.start}" />
        <span class="muted">→</span>
        <input class="cue-end" type="number" step="0.1" min="0.1" value="${cue.end}" />
        <button class="cue-icon-btn split-btn" type="button" title="Split cue">Split</button>
        <button class="cue-icon-btn del del-btn" type="button" title="Delete cue">×</button>
      </div>
      <textarea class="cue-text">${escapeHtml(cue.text)}</textarea>
    `;

    row.querySelector(".seek-btn").onclick = () => {
      seekClipRelative(cue.start, true);
    };
    row.querySelector(".cue-start").oninput = (e) => {
      cue.start = Math.max(0, parseFloat(e.target.value) || 0);
      updateLiveOverlay();
      markDirtyAndSync();
    };
    row.querySelector(".cue-end").oninput = (e) => {
      cue.end = Math.max(cue.start + 0.1, parseFloat(e.target.value) || 0.2);
      updateLiveOverlay();
      markDirtyAndSync();
    };
    row.querySelector(".cue-text").oninput = (e) => {
      cue.text = e.target.value;
      updateLiveOverlay();
      markDirtyAndSync();
    };
    row.querySelector(".split-btn").onclick = () => {
      const words = cue.text.trim().split(/\s+/);
      if (words.length < 2) return;
      const mid = Math.ceil(words.length / 2);
      const midTime = Number(((cue.start + cue.end) / 2).toFixed(2));
      const second = {
        id: `cue-${Date.now()}`,
        start: midTime,
        end: cue.end,
        text: words.slice(mid).join(" "),
      };
      cue.end = midTime;
      cue.text = words.slice(0, mid).join(" ");
      clip.captions.splice(idx + 1, 0, second);
      renderCueEditor();
      updateLiveOverlay();
      saveCaptions();
    };
    row.querySelector(".del-btn").onclick = () => {
      clip.captions.splice(idx, 1);
      renderCueEditor();
      updateLiveOverlay();
      saveCaptions();
    };

    container.appendChild(row);
  });
}

function seekClipRelative(relSec, autoPlay = false) {
  const clip = getSelectedClip();
  if (!clip) return;
  const clamped = Math.max(0, Math.min(clip.duration, relSec));
  if (clip.source_type === "youtube" && state.ytPlayer && state.ytReady) {
    state.ytPlayer.seekTo(clip.start + clamped, true);
    if (autoPlay) state.ytPlayer.playVideo();
  } else if (clip.source_type === "browser_demo") {
    state.demoTime = clamped;
    drawDemoFrame(clip, state.demoTime);
    el("cloud-seek").value = state.demoTime.toFixed(1);
    el("cloud-time").textContent = `${fmtTime(state.demoTime)} / ${fmtTime(clip.duration)}`;
    if (autoPlay) {
      state.demoPlaying = true;
      state.demoLastTs = performance.now();
      el("cloud-play-btn").textContent = "Pause";
    }
  } else if (clip.source_type === "browser_file") {
    el("clip-video").currentTime = clip.start + clamped;
    if (autoPlay) el("clip-video").play().catch(() => {});
  } else {
    el("clip-video").currentTime = clamped;
    if (autoPlay) el("clip-video").play().catch(() => {});
  }
  updateLiveOverlay();
}

function updateLiveOverlay() {
  const clip = getSelectedClip();
  const overlay = el("live-caption-overlay");
  if (!clip) {
    overlay.innerHTML = "";
    return;
  }

  const st = clip.style || {};
  overlay.className = `caption-overlay pos-${st.position || "bottom"} preset-${st.preset || "viral_bold"}`;
  overlay.style.fontSize = `${Math.max(14, Math.round((st.font_size || 68) * 0.34))}px`;
  overlay.style.color = st.primary_color || "#FFFFFF";

  const t = getActivePlaybackTime();
  const active = clip.captions.find((c) => t >= c.start && t <= c.end) || null;

  document.querySelectorAll(".cue-row").forEach((r) => {
    r.classList.toggle("is-active", Boolean(active && r.dataset.cueId === active.id));
  });

  if (!active || !active.text.trim()) {
    overlay.innerHTML = "";
    return;
  }

  const rawText = st.uppercase ? active.text.toUpperCase() : active.text;
  const colored = rawText
    .split(/\s+/)
    .map((tok) => {
      const clean = tok.toLowerCase().replace(/[^a-z0-9!?]/g, "");
      if (HOOK_WORDS.has(clean) || /\d|[!?]/.test(tok)) {
        return `<span style="color:${st.highlight_color || "#FFE59A"}">${escapeHtml(tok)}</span>`;
      }
      return escapeHtml(tok);
    })
    .join(" ");

  overlay.innerHTML = `<span class="cue-box">${colored}</span>`;
}

function syncLoop(now) {
  const clip = getSelectedClip();
  if (!clip) return;

  if (clip.source_type === "youtube" && state.ytPlayer && state.ytReady) {
    const absT = state.ytPlayer.getCurrentTime ? state.ytPlayer.getCurrentTime() : clip.start;
    if (absT >= clip.end) {
      state.ytPlayer.seekTo(clip.start, true);
    }
    const rel = Math.max(0, Math.min(clip.duration, absT - clip.start));
    el("cloud-seek").value = rel.toFixed(1);
    el("cloud-time").textContent = `${fmtTime(rel)} / ${fmtTime(clip.duration)}`;
    updateLiveOverlay();
    state.rafId = requestAnimationFrame(syncLoop);
    return;
  }

  if (clip.source_type === "browser_demo") {
    if (state.demoPlaying) {
      const dt = Math.min(0.1, (now - (state.demoLastTs || now)) / 1000);
      state.demoLastTs = now;
      state.demoTime += dt;
      if (state.demoTime >= clip.duration) state.demoTime = 0;
      drawDemoFrame(clip, state.demoTime);
      el("cloud-seek").value = state.demoTime.toFixed(1);
      el("cloud-time").textContent = `${fmtTime(state.demoTime)} / ${fmtTime(clip.duration)}`;
    }
    updateLiveOverlay();
    state.rafId = requestAnimationFrame(syncLoop);
    return;
  }

  if (clip.source_type === "browser_file") {
    const vid = el("clip-video");
    if (vid.currentTime >= clip.end) {
      vid.currentTime = clip.start;
    }
  }

  updateLiveOverlay();
  if (!el("clip-video").paused && !el("clip-video").ended) {
    state.rafId = requestAnimationFrame(syncLoop);
  }
}

function markDirtyAndSync() {
  el("save-status").textContent = "Saving...";
  persistLocalJob();
  if (state.saveTimer) clearTimeout(state.saveTimer);
  state.saveTimer = setTimeout(saveCaptions, 450);
}

async function saveCaptions() {
  const clip = getSelectedClip();
  if (!clip || !state.jobId) return;
  persistLocalJob();
  if (clip.source_type === "browser_file") {
    el("save-status").textContent = "Saved ✓";
    return;
  }
  try {
    const res = await fetch(`/api/jobs/${state.jobId}/clips/${clip.clip_id}/captions`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        captions: clip.captions,
        style: clip.style,
      }),
    });
    el("save-status").textContent = res.ok ? "Saved ✓" : "Save failed";
  } catch (_) {
    el("save-status").textContent = "Save failed";
  }
}

function readStyleControls() {
  const clip = getSelectedClip();
  if (!clip) return;
  clip.style = {
    preset: el("cap-preset").value,
    position: el("cap-position").value,
    font_size: parseInt(el("cap-size").value, 10),
    primary_color: "#FFFFFF",
    highlight_color: el("cap-highlight").value,
    uppercase: el("cap-uppercase").checked,
  };
  el("cap-size-val").textContent = clip.style.font_size;
  updateLiveOverlay();
  markDirtyAndSync();
}

function escapeHtml(str) {
  return String(str || "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

function showCaptionStatus(msg, autoHideMs = 0) {
  const box = el("caption-gen-status");
  if (!box) return;
  if (!msg) {
    box.classList.add("hidden");
    return;
  }
  box.textContent = msg;
  box.classList.remove("hidden");
  if (autoHideMs > 0) {
    setTimeout(() => box.classList.add("hidden"), autoHideMs);
  }
}

function resampleTo16kMono(audioBuffer) {
  const ch0 = audioBuffer.getChannelData(0);
  const srcSr = audioBuffer.sampleRate;
  if (srcSr === 16000) return new Float32Array(ch0);
  const outLen = Math.max(1, Math.floor((ch0.length * 16000) / srcSr));
  const out = new Float32Array(outLen);
  const ratio = srcSr / 16000;
  for (let i = 0; i < outLen; i++) {
    const pos = i * ratio;
    const i0 = Math.floor(pos);
    const i1 = Math.min(ch0.length - 1, i0 + 1);
    const frac = pos - i0;
    out[i] = ch0[i0] * (1 - frac) + ch0[i1] * frac;
  }
  return out;
}

function detectSpeechSlots(samples16k, clipStart, clipEnd) {
  const dur = Math.max(1, clipEnd - clipStart);
  if (!samples16k || samples16k.length < 16000) {
    return [{ id: "cue-1", start: 0.2, end: Number(Math.min(dur, 2.8).toFixed(2)), text: "Type or auto-detect caption" }];
  }
  const win = 8000; // 0.5s bins
  const i0 = Math.max(0, Math.floor(clipStart * 16000));
  const i1 = Math.min(samples16k.length, Math.floor(clipEnd * 16000));
  const bins = [];
  for (let p = i0; p < i1; p += win) {
    const e = Math.min(i1, p + win);
    let sum = 0;
    for (let k = p; k < e; k++) sum += samples16k[k] * samples16k[k];
    bins.push(Math.sqrt(sum / Math.max(1, e - p)));
  }
  const sorted = [...bins].sort((a, b) => a - b);
  const thresh = Math.max(0.012, (sorted[Math.floor(sorted.length * 0.35)] || 0.01) * 1.45);
  const cues = [];
  let segStart = null;
  for (let b = 0; b < bins.length; b++) {
    const t = b * 0.5;
    if (bins[b] >= thresh && segStart === null) {
      segStart = t;
    } else if ((bins[b] < thresh || t - segStart >= 2.6) && segStart !== null) {
      const en = Math.min(dur, Math.max(segStart + 0.7, t));
      cues.push({ id: `cue-${cues.length + 1}`, start: Number(segStart.toFixed(2)), end: Number(en.toFixed(2)), text: "Transcribing speech..." });
      segStart = bins[b] >= thresh ? t : null;
    }
  }
  if (segStart !== null) {
    cues.push({ id: `cue-${cues.length + 1}`, start: Number(segStart.toFixed(2)), end: Number(dur.toFixed(2)), text: "Transcribing speech..." });
  }
  return cues.length ? cues : [{ id: "cue-1", start: 0.2, end: Number(Math.min(dur, 2.8).toFixed(2)), text: "Transcribing speech..." }];
}

async function getBrowserWhisper() {
  if (state.browserAsr) return state.browserAsr;
  if (state.browserAsrLoading) {
    while (state.browserAsrLoading) await new Promise((r) => setTimeout(r, 150));
    return state.browserAsr;
  }
  state.browserAsrLoading = true;
  try {
    showCaptionStatus("Loading browser Whisper model (~40MB first run)...");
    const { pipeline } = await import("https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.5.0");
    state.browserAsr = await pipeline("automatic-speech-recognition", "Xenova/whisper-tiny", { dtype: "q8" });
    return state.browserAsr;
  } finally {
    state.browserAsrLoading = false;
  }
}

function chunksToCaptionCues(chunks, clipDuration) {
  const cues = [];
  let buf = [];
  let curStart = null;
  for (const ch of chunks || []) {
    const text = (ch.text || "").trim();
    if (!text) continue;
    const ts = Array.isArray(ch.timestamp) ? ch.timestamp : [0, 0];
    const s0 = Math.max(0, Number(ts[0] ?? 0));
    const s1 = Math.min(clipDuration, Number(ts[1] ?? s0 + 0.6));
    if (curStart === null) curStart = s0;
    buf.push(text);
    const joined = buf.join(" ").replace(/\s+/g, " ").trim();
    if (buf.length >= 4 || joined.length >= 26 || /[.!?]$/.test(text)) {
      cues.push({ id: `cue-${cues.length + 1}`, start: Number(curStart.toFixed(2)), end: Number(Math.max(curStart + 0.35, s1).toFixed(2)), text: joined });
      buf = [];
      curStart = null;
    }
  }
  if (buf.length && curStart !== null) {
    cues.push({ id: `cue-${cues.length + 1}`, start: Number(curStart.toFixed(2)), end: Number(Math.min(clipDuration, curStart + 2.0).toFixed(2)), text: buf.join(" ").trim() });
  }
  return cues;
}

async function transcribeBrowserClip(clip, asr) {
  if (!state.browserAudio16k) return false;
  const i0 = Math.max(0, Math.floor(clip.start * 16000));
  const i1 = Math.min(state.browserAudio16k.length, Math.floor(clip.end * 16000));
  if (i1 - i0 < 8000) return false;
  const slice = state.browserAudio16k.slice(i0, i1);
  const res = await asr(slice, { return_timestamps: "word", chunk_length_s: 30 });
  let cues = chunksToCaptionCues(res.chunks, clip.duration);
  if (!cues.length && res.text && res.text.trim()) {
    cues = [{ id: "cue-1", start: 0.2, end: Number(Math.min(clip.duration, 3.5).toFixed(2)), text: res.text.trim() }];
  }
  if (cues.length) {
    clip.captions = cues;
    clip.hook_text = cues[0].text;
    clip.title = `#${clip.rank} · ${cues[0].text.slice(0, 40)}`;
    return true;
  }
  return false;
}

async function autoTranscribeUploadedClips(clips) {
  try {
    const asr = await getBrowserWhisper();
    if (!asr) return;
    for (let i = 0; i < clips.length; i++) {
      showCaptionStatus(`Auto-captioning clip ${i + 1}/${clips.length}...`);
      const ok = await transcribeBrowserClip(clips[i], asr);
      if (ok && state.selectedClipId === clips[i].clip_id) {
        el("active-clip-title").textContent = clips[i].title;
        renderCueEditor();
        updateLiveOverlay();
      }
      renderClipsList();
    }
    persistLocalJob();
    showCaptionStatus("Auto-captions ready ✓", 3000);
  } catch (_) {
    for (const c of clips) {
      c.captions = c.captions.map((q) => (q.text === "Transcribing speech..." ? { ...q, text: "Edit spoken caption" } : q));
    }
    renderCueEditor();
    showCaptionStatus("Timed cues ready (click Auto-Detect or edit below)", 4000);
  }
}

async function analyzeFileInBrowser(file, targetClips, cropMode) {
  if (state.localBlobUrl) URL.revokeObjectURL(state.localBlobUrl);
  const blobUrl = URL.createObjectURL(file);
  state.localBlobUrl = blobUrl;

  showBanner("Reading video metadata in browser...", 0.25);
  const probeVid = document.createElement("video");
  probeVid.preload = "metadata";
  probeVid.src = blobUrl;
  await new Promise((resolve, reject) => {
    probeVid.onloadedmetadata = resolve;
    probeVid.onerror = () => reject(new Error("Unsupported or unreadable video file in browser."));
  });
  const duration = Math.max(4, probeVid.duration || 30);

  showBanner("Analyzing audio energy peaks in browser...", 0.55);
  const nSec = Math.max(1, Math.ceil(duration));
  const energy = new Float32Array(nSec);
  state.browserAudio16k = null;
  try {
    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    const ctx = new AudioCtx();
    const buf = await ctx.decodeAudioData(await file.arrayBuffer());
    state.browserAudio16k = resampleTo16kMono(buf);
    const ch = buf.getChannelData(0);
    const sr = buf.sampleRate;
    for (let s = 0; s < nSec; s++) {
      const i0 = s * sr;
      const i1 = Math.min(ch.length, (s + 1) * sr);
      let sum = 0;
      for (let i = i0; i < i1; i += 4) sum += ch[i] * ch[i];
      energy[s] = Math.sqrt(sum / Math.max(1, (i1 - i0) / 4));
    }
    ctx.close();
  } catch (_) {
    for (let s = 0; s < nSec; s++) energy[s] = 0.5 + 0.3 * Math.sin(s * 0.7);
  }

  const maxE = Math.max(1e-5, ...energy);
  const minLen = duration >= 70 ? 9 : Math.max(3.5, duration * 0.16);
  const targetLen = duration >= 160 ? 18 : duration >= 70 ? 12 : Math.max(5, duration * 0.28);

  const cands = [];
  const stride = Math.max(2, duration / Math.max(30, targetClips * 4));
  for (let st = 0; st <= Math.max(0, duration - minLen); st += stride) {
    const en = Math.min(duration, st + targetLen);
    const s0 = Math.floor(st);
    const s1 = Math.min(nSec, Math.ceil(en));
    let avg = 0;
    let peak = 0;
    for (let s = s0; s < s1; s++) {
      const v = energy[s] / maxE;
      avg += v;
      if (v > peak) peak = v;
    }
    avg /= Math.max(1, s1 - s0);
    const score = Math.round(54 + Math.min(44, (avg * 0.6 + peak * 0.4) * 44));
    cands.push({ st: Number(st.toFixed(2)), en: Number(en.toFixed(2)), score, audio: Math.round(50 + peak * 48) });
  }
  cands.sort((a, b) => b.score - a.score);

  const picked = [];
  for (const maxOv of [0.2, 0.5, 0.85]) {
    for (const c of cands) {
      if (picked.length >= targetClips) break;
      const ok = picked.every((p) => {
        const inter = Math.max(0, Math.min(c.en, p.en) - Math.max(c.st, p.st));
        const md = Math.max(0.5, Math.min(c.en - c.st, p.en - p.st));
        return inter / md <= maxOv;
      });
      if (ok) picked.push(c);
    }
  }
  while (picked.length < targetClips) {
    const i = picked.length;
    const span = Math.min(targetLen, duration * 0.45);
    const st = Number(((Math.max(0, duration - span) * i) / Math.max(1, targetClips - 1)).toFixed(2));
    picked.push({ st, en: Number(Math.min(duration, st + span).toFixed(2)), score: 62, audio: 65 });
  }

  picked.sort((a, b) => b.score - a.score);
  const clips = picked.slice(0, targetClips).map((p, idx) => {
    const dur = Number((p.en - p.st).toFixed(2));
    return {
      clip_id: `clip-${String(idx + 1).padStart(2, "0")}`,
      rank: idx + 1,
      title: `#${idx + 1} · Peak @ ${fmtTime(p.st)}`,
      start: p.st,
      end: p.en,
      duration: dur,
      viral_score: p.score,
      scores: { audio: p.audio, hook: 72, pacing: 74, visual: 70 },
      reasons: [p.audio >= 78 ? "Audio Energy Peak" : "Highlight Segment"],
      hook_text: "",
      face_center_x: 0.5,
      crop_mode: cropMode,
      source_type: "browser_file",
      preview_url: blobUrl,
      captions: detectSpeechSlots(state.browserAudio16k, p.st, p.en),
      style: { preset: "viral_bold", font_size: 68, primary_color: "#FFFFFF", highlight_color: "#FFE59A", position: "bottom", uppercase: true },
    };
  });

  openReadyJob({
    job_id: `local-${Date.now()}`,
    status: "ready",
    stage: "Ready",
    progress: 1.0,
    cloud_mode: true,
    video: { title: file.name, duration },
    clips,
  });
  autoTranscribeUploadedClips(clips);
}

function drawCaptionOnCanvas(ctx, w, h, clip, relT) {
  const active = clip.captions.find((c) => relT >= c.start && relT <= c.end);
  if (!active || !active.text.trim()) return;
  const st = clip.style || {};
  const txt = st.uppercase ? active.text.toUpperCase() : active.text;
  const fontSize = Math.max(24, Math.round((st.font_size || 68) * 0.58));
  ctx.font = `800 ${fontSize}px system-ui, sans-serif`;
  ctx.textAlign = "center";

  const y = st.position === "top" ? h * 0.14 : st.position === "middle" ? h * 0.52 : h * 0.84;
  const words = txt.split(/\s+/);
  const lines = [];
  let cur = "";
  for (const wTok of words) {
    const test = cur ? `${cur} ${wTok}` : wTok;
    if (ctx.measureText(test).width > w * 0.84 && cur) {
      lines.push(cur);
      cur = wTok;
    } else {
      cur = test;
    }
  }
  if (cur) lines.push(cur);

  lines.forEach((line, idx) => {
    const ly = y + idx * (fontSize * 1.22);
    if (st.preset === "boxed_neon") {
      const mw = ctx.measureText(line).width + 32;
      ctx.fillStyle = "rgba(17,17,17,0.85)";
      ctx.fillRect(w / 2 - mw / 2, ly - fontSize * 0.88, mw, fontSize * 1.15);
    } else {
      ctx.lineWidth = 7;
      ctx.strokeStyle = "#111111";
      ctx.strokeText(line, w / 2, ly);
    }
    ctx.fillStyle = st.highlight_color || "#FFE59A";
    ctx.fillText(line, w / 2, ly);
  });
}

async function exportBrowserBurnedVideo(clip) {
  const btn = el("export-clip-btn");
  const label = btn.querySelector("span") || btn;
  btn.disabled = true;
  label.textContent = "Rendering 9:16 Video...";

  try {
    const canvas = document.createElement("canvas");
    canvas.width = 720;
    canvas.height = 1280;
    const ctx = canvas.getContext("2d");

    const mime =
      ["video/mp4;codecs=avc1", "video/webm;codecs=vp9", "video/webm;codecs=vp8", "video/webm"].find((t) =>
        MediaRecorder.isTypeSupported(t)
      ) || "";
    const ext = mime.startsWith("video/mp4") ? "mp4" : "webm";
    const stream = canvas.captureStream(25);
    try {
      if (clip.source_type === "browser_file") {
        const vidStream = el("clip-video").captureStream ? el("clip-video").captureStream() : null;
        if (vidStream) {
          vidStream.getAudioTracks().forEach((tr) => stream.addTrack(tr));
        }
      }
    } catch (_) {}
    const rec = mime
      ? new MediaRecorder(stream, { mimeType: mime, videoBitsPerSecond: 3500000 })
      : new MediaRecorder(stream);
    const chunks = [];
    rec.ondataavailable = (e) => {
      if (e.data && e.data.size > 0) chunks.push(e.data);
    };

    const donePromise = new Promise((resolve) => {
      rec.onstop = resolve;
    });

    if (clip.source_type === "browser_file") {
      const srcVid = el("clip-video");
      srcVid.pause();
      if (Math.abs(srcVid.currentTime - clip.start) > 0.05) {
        await new Promise((resolve) => {
          const timer = setTimeout(resolve, 600);
          srcVid.addEventListener(
            "seeked",
            () => {
              clearTimeout(timer);
              resolve();
            },
            { once: true }
          );
          srcVid.currentTime = clip.start;
        });
      }
      rec.start();
      await srcVid.play();
      await new Promise((resolve) => {
        const step = () => {
          const rel = srcVid.currentTime - clip.start;
          if (srcVid.currentTime >= clip.end || srcVid.ended || srcVid.paused) {
            srcVid.pause();
            rec.stop();
            resolve();
            return;
          }
          ctx.fillStyle = "#111111";
          ctx.fillRect(0, 0, canvas.width, canvas.height);
          const vw = srcVid.videoWidth || 1280;
          const vh = srcVid.videoHeight || 720;
          if (clip.crop_mode === "blur_fit") {
            const s = Math.min(canvas.width / vw, canvas.height / vh);
            const dw = vw * s;
            const dh = vh * s;
            ctx.drawImage(srcVid, (canvas.width - dw) / 2, (canvas.height - dh) / 2, dw, dh);
          } else {
            const s = Math.max(canvas.width / vw, canvas.height / vh);
            const dw = vw * s;
            const dh = vh * s;
            ctx.drawImage(srcVid, (canvas.width - dw) / 2, (canvas.height - dh) / 2, dw, dh);
          }
          drawCaptionOnCanvas(ctx, canvas.width, canvas.height, clip, rel);
          requestAnimationFrame(step);
        };
        requestAnimationFrame(step);
      });
    } else {
      rec.start();
      const totalMs = Math.min(15000, Math.max(2500, clip.duration * 1000));
      const tStart = performance.now();
      await new Promise((resolve) => {
        const step = (now) => {
          const elapsed = now - tStart;
          if (elapsed >= totalMs) {
            rec.stop();
            resolve();
            return;
          }
          const rel = elapsed / 1000;
          const demoC = el("demo-canvas");
          drawDemoFrame(clip, rel);
          ctx.drawImage(demoC, 0, 0, canvas.width, canvas.height);
          drawCaptionOnCanvas(ctx, canvas.width, canvas.height, clip, rel);
          requestAnimationFrame(step);
        };
        requestAnimationFrame(step);
      });
    }

    await donePromise;
    const blob = new Blob(chunks, { type: mime || "video/webm" });
    const dlUrl = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = dlUrl;
    a.download = `${clip.clip_id}_viral_9x16.${ext}`;
    a.click();
    setTimeout(() => URL.revokeObjectURL(dlUrl), 4000);
  } catch (err) {
    showTrimStatus(err.message || "Export failed", true);
  } finally {
    btn.disabled = false;
    label.textContent = "Export 9:16 Burned Video";
  }
}

function downloadClientSrt(clip) {
  const fmt = (sec) => {
    const ms = Math.max(0, Math.round(sec * 1000));
    const h = String(Math.floor(ms / 3600000)).padStart(2, "0");
    const m = String(Math.floor((ms % 3600000) / 60000)).padStart(2, "0");
    const s = String(Math.floor((ms % 60000) / 1000)).padStart(2, "0");
    const r = String(ms % 1000).padStart(3, "0");
    return `${h}:${m}:${s},${r}`;
  };
  const body = (clip.captions || [])
    .filter((c) => c.end > c.start && c.text.trim())
    .map((c, i) => `${i + 1}\n${fmt(c.start)} --> ${fmt(c.end)}\n${c.text.trim()}\n`)
    .join("\n");
  const blob = new Blob([body], { type: "application/x-subrip" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = `${clip.clip_id}.srt`;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 2000);
}

// Event bindings
el("url-form").onsubmit = async (e) => {
  e.preventDefault();
  const url = el("url-input").value.trim();
  if (!url) return;
  el("analyze-btn").disabled = true;
  showBanner("Analyzing link & extracting highlights...", 0.25);
  try {
    const res = await fetch("/api/jobs", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        url,
        target_clips: Math.max(10, parseInt(el("clip-count").value, 10) || 10),
        live_seconds: Math.min(120, Math.max(30, parseInt(el("live-seconds").value, 10) || 120)),
        model_name: el("whisper-model").value,
        crop_mode: el("crop-mode").value,
      }),
    });
    const data = await res.json();
    if (!res.ok) {
      el("analyze-btn").disabled = false;
      showBanner("Invalid Request", 1, data.detail || "Failed to start job");
      return;
    }
    if (data.status === "ready") {
      openReadyJob(data);
    } else {
      pollJob(data.job_id);
    }
  } catch (err) {
    el("analyze-btn").disabled = false;
    showBanner("Request Failed", 1, err.message || "Network error");
  }
};

el("demo-btn").onclick = async () => {
  el("analyze-btn").disabled = true;
  showBanner("Starting 2 min demo stream...", 0.25);
  try {
    const res = await fetch(
      `/api/jobs/demo?target_clips=${Math.max(10, parseInt(el("clip-count").value, 10) || 10)}&model_name=${el("whisper-model").value}&crop_mode=${el("crop-mode").value}`,
      { method: "POST" }
    );
    const data = await res.json();
    if (!res.ok) {
      el("analyze-btn").disabled = false;
      showBanner("Demo Error", 1, data.detail || "Failed to start demo");
      return;
    }
    if (data.status === "ready") {
      openReadyJob(data);
    } else {
      pollJob(data.job_id);
    }
  } catch (err) {
    el("analyze-btn").disabled = false;
    showBanner("Demo Error", 1, err.message || "Network error");
  }
};

el("upload-input").onchange = async (e) => {
  const file = e.target.files[0];
  if (!file) return;
  const targetClips = Math.max(10, parseInt(el("clip-count").value, 10) || 10);
  const cropMode = el("crop-mode").value;

  if (!state.localMedia) {
    try {
      el("analyze-btn").disabled = true;
      await analyzeFileInBrowser(file, targetClips, cropMode);
    } catch (err) {
      el("analyze-btn").disabled = false;
      showBanner("Browser Analysis Failed", 1, err.message);
    }
    return;
  }

  el("analyze-btn").disabled = true;
  showBanner(`Uploading ${file.name}...`, 0.05);
  try {
    const fd = new FormData();
    fd.append("file", file);
    fd.append("target_clips", String(targetClips));
    fd.append("model_name", el("whisper-model").value);
    fd.append("crop_mode", cropMode);
    const res = await fetch("/api/jobs/upload", { method: "POST", body: fd });
    const data = await res.json();
    if (!res.ok) {
      el("analyze-btn").disabled = false;
      showBanner("Upload Error", 1, data.detail || "Upload failed");
      return;
    }
    pollJob(data.job_id);
  } catch (err) {
    el("analyze-btn").disabled = false;
    showBanner("Upload Error", 1, err.message || "Upload failed");
  }
};

el("recent-jobs").onchange = (e) => {
  if (e.target.value) pollJob(e.target.value);
};

el("cloud-play-btn").onclick = () => {
  const clip = getSelectedClip();
  if (!clip) return;
  if (clip.source_type === "youtube" && state.ytPlayer && state.ytReady) {
    const st = state.ytPlayer.getPlayerState();
    if (st === window.YT.PlayerState.PLAYING) {
      state.ytPlayer.pauseVideo();
    } else {
      state.ytPlayer.playVideo();
    }
  } else if (clip.source_type === "browser_demo") {
    state.demoPlaying = !state.demoPlaying;
    state.demoLastTs = performance.now();
    el("cloud-play-btn").textContent = state.demoPlaying ? "Pause" : "Play";
  }
};

el("yt-mute-btn").onclick = () => {
  if (!state.ytPlayer || !state.ytReady) return;
  if (state.ytMuted) {
    state.ytPlayer.unMute();
    state.ytMuted = false;
    el("yt-mute-btn").textContent = "Mute";
  } else {
    state.ytPlayer.mute();
    state.ytMuted = true;
    el("yt-mute-btn").textContent = "Unmute";
  }
};

el("cloud-seek").oninput = (e) => {
  seekClipRelative(parseFloat(e.target.value) || 0, false);
};

el("clip-video").ontimeupdate = updateLiveOverlay;
el("clip-video").onseeked = updateLiveOverlay;
el("clip-video").onplay = () => {
  if (state.rafId) cancelAnimationFrame(state.rafId);
  state.rafId = requestAnimationFrame(syncLoop);
};
el("clip-video").onpause = () => {
  if (state.rafId) cancelAnimationFrame(state.rafId);
  updateLiveOverlay();
};

["cap-preset", "cap-position", "cap-size", "cap-highlight", "cap-uppercase"].forEach((id) => {
  el(id).oninput = readStyleControls;
});

el("add-cue-btn").onclick = () => {
  const clip = getSelectedClip();
  if (!clip) return;
  const now = Number(getActivePlaybackTime().toFixed(2));
  clip.captions.push({
    id: `cue-${Date.now()}`,
    start: now,
    end: Number((now + 2.2).toFixed(2)),
    text: "New viral caption line",
  });
  clip.captions.sort((a, b) => a.start - b.start);
  renderCueEditor();
  updateLiveOverlay();
  saveCaptions();
};

el("save-captions-btn").onclick = saveCaptions;

el("auto-caption-btn").onclick = async () => {
  const clip = getSelectedClip();
  if (!clip) return;
  const btn = el("auto-caption-btn");
  btn.disabled = true;
  btn.textContent = "Detecting...";
  try {
    if (clip.source_type === "browser_file") {
      const asr = await getBrowserWhisper();
      const ok = asr ? await transcribeBrowserClip(clip, asr) : false;
      if (ok) {
        el("active-clip-title").textContent = clip.title;
        renderClipsList();
        renderCueEditor();
        updateLiveOverlay();
        persistLocalJob();
        showCaptionStatus("Auto-captions detected ✓", 2500);
      } else {
        showCaptionStatus("No speech detected in clip window", 3000);
      }
    } else {
      showCaptionStatus("Running Whisper caption detection...");
      const res = await fetch(`/api/jobs/${state.jobId}/clips/${clip.clip_id}/transcribe`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          model_name: el("whisper-model").value || "tiny",
          source_url: (state.job && state.job.source_url) || "",
          start: clip.start,
          end: clip.end,
        }),
      });
      const data = await res.json();
      if (!res.ok) {
        showCaptionStatus(data.detail || "Auto-detect unavailable for this clip", 3500);
      } else {
        clip.captions = data.captions || [];
        renderClipsList();
        renderCueEditor();
        updateLiveOverlay();
        persistLocalJob();
        showCaptionStatus(`Detected ${clip.captions.length} cues ✓`, 2500);
      }
    }
  } catch (err) {
    showCaptionStatus(err.message || "Caption detection failed", 3500);
  } finally {
    btn.disabled = false;
    btn.textContent = "Auto-Detect";
  }
};

el("set-in-btn").onclick = () => {
  const clip = getSelectedClip();
  if (!clip) return;
  const rel = getActivePlaybackTime();
  const absStart = Number((clip.start + rel).toFixed(1));
  const currentEnd = parseFloat(el("trim-end").value) || clip.end;
  if (absStart >= currentEnd - 1.0) {
    showTrimStatus("Start must stay 1s before End", true);
    return;
  }
  el("trim-start").value = absStart;
  showTrimStatus("In point marked");
};

el("set-out-btn").onclick = () => {
  const clip = getSelectedClip();
  if (!clip) return;
  const rel = getActivePlaybackTime();
  const absEnd = Number((clip.start + rel).toFixed(1));
  const currentStart = parseFloat(el("trim-start").value) || clip.start;
  if (absEnd <= currentStart + 1.0) {
    showTrimStatus("End must be >= 1s after Start", true);
    return;
  }
  el("trim-end").value = absEnd;
  showTrimStatus("Out point marked");
};

el("apply-trim-btn").onclick = async () => {
  const clip = getSelectedClip();
  if (!clip) return;
  const st = parseFloat(el("trim-start").value);
  const en = parseFloat(el("trim-end").value);
  const crop = el("clip-crop-mode").value;
  const maxSrcDur = (state.job && state.job.video && state.job.video.duration) || 3600;

  if (!Number.isFinite(st) || !Number.isFinite(en) || st < 0) {
    showTrimStatus("Enter valid start/end times", true);
    return;
  }
  if (en <= st + 1.0 || en - st > 120.0) {
    showTrimStatus("Duration must be 1s–120s", true);
    return;
  }
  const clampedEn = Math.min(en, maxSrcDur > 2 ? maxSrcDur : en);
  if (clampedEn <= st + 1.0) {
    showTrimStatus("End exceeds video duration", true);
    return;
  }

  if (!state.localMedia) {
    const delta = st - clip.start;
    const newDur = Number((clampedEn - st).toFixed(2));
    if (Math.abs(delta) > 0.01) {
      clip.captions = (clip.captions || [])
        .map((c) => ({
          ...c,
          start: Number(Math.max(0, c.start - delta).toFixed(2)),
          end: Number(Math.min(newDur, c.end - delta).toFixed(2)),
        }))
        .filter((c) => c.end > c.start + 0.05);
    }
    clip.start = Number(st.toFixed(2));
    clip.end = Number(clampedEn.toFixed(2));
    clip.duration = newDur;
    clip.crop_mode = crop;
    persistLocalJob();
    selectClip(clip.clip_id);
    if (clip.source_type !== "browser_file") {
      try {
        await fetch(`/api/jobs/${state.jobId}/clips/${clip.clip_id}/trim`, {
          method: "PUT",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ start: clip.start, end: clip.end, crop_mode: crop }),
        });
      } catch (_) {}
    }
    showTrimStatus("Updated ✓");
    return;
  }

  el("apply-trim-btn").disabled = true;
  el("apply-trim-btn").textContent = "Applying...";
  try {
    const res = await fetch(`/api/jobs/${state.jobId}/clips/${clip.clip_id}/trim`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ start: st, end: clampedEn, crop_mode: crop }),
    });
    const payload = await res.json();
    if (!res.ok) {
      showTrimStatus(payload.detail || "Trim failed", true);
      return;
    }
    const idx = state.job.clips.findIndex((c) => c.clip_id === payload.clip_id);
    if (idx >= 0) state.job.clips[idx] = payload;
    selectClip(payload.clip_id);
    showTrimStatus("Updated ✓");
  } catch (err) {
    showTrimStatus(err.message || "Trim failed", true);
  } finally {
    el("apply-trim-btn").disabled = false;
    el("apply-trim-btn").textContent = "Apply";
  }
};

el("download-srt-link").onclick = (e) => {
  const clip = getSelectedClip();
  if (!clip) return;
  if (!state.localMedia) {
    e.preventDefault();
    downloadClientSrt(clip);
  }
};

el("export-clip-btn").onclick = async () => {
  const clip = getSelectedClip();
  if (!clip) return;
  await saveCaptions();

  if (!state.localMedia) {
    if (clip.source_type === "youtube") {
      downloadClientSrt(clip);
      const note = el("export-note");
      note.textContent = `Downloaded ${clip.clip_id}.srt! Run locally with FFmpeg to burn YouTube video to MP4.`;
      note.classList.remove("hidden");
      return;
    }
    await exportBrowserBurnedVideo(clip);
    return;
  }

  const btn = el("export-clip-btn");
  const label = btn.querySelector("span") || btn;
  btn.disabled = true;
  label.textContent = "Encoding 1080p MP4...";
  try {
    const res = await fetch(`/api/jobs/${state.jobId}/clips/${clip.clip_id}/export`, { method: "POST" });
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      showTrimStatus(err.detail || "Export failed", true);
      return;
    }
    window.location.href = `/api/jobs/${state.jobId}/clips/${clip.clip_id}/download`;
  } catch (err) {
    showTrimStatus(err.message || "Export failed", true);
  } finally {
    btn.disabled = false;
    label.textContent = "Export 1080p Vertical MP4";
  }
};

el("export-all-btn").onclick = async () => {
  if (!state.jobId) return;
  if (!state.localMedia) {
    for (const c of state.job.clips) downloadClientSrt(c);
    alert(`Downloaded .SRT caption tracks for all ${state.job.clips.length} clips. Select any uploaded/demo clip to export video, or run locally for batch 1080p MP4.`);
    return;
  }
  const btn = el("export-all-btn");
  btn.disabled = true;
  btn.textContent = "Exporting...";
  try {
    const res = await fetch(`/api/jobs/${state.jobId}/export-all`, { method: "POST" });
    if (res.ok) {
      const data = await res.json();
      alert(`Exported ${data.exported_count} vertical 1080x1920 MP4 clips into jobs/${state.jobId}/exports/`);
    } else {
      const err = await res.json().catch(() => ({}));
      alert(err.detail || "Batch export failed");
    }
  } catch (err) {
    alert(err.message || "Batch export failed");
  } finally {
    btn.disabled = false;
    btn.textContent = "Export All";
  }
};

if (el("hero-demo-btn")) {
  el("hero-demo-btn").onclick = () => el("demo-btn").click();
}

initCapabilities();
