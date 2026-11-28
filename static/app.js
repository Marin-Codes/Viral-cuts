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

async function refreshRecentJobs() {
  try {
    const res = await fetch("/api/jobs");
    const jobs = await res.json();
    const sel = el("recent-jobs");
    sel.innerHTML = `<option value="">Recent Jobs (${jobs.length})</option>`;
    for (const j of jobs) {
      const opt = document.createElement("option");
      opt.value = j.job_id;
      opt.textContent = `${j.title.slice(0, 26)} (${j.clip_count} clips)`;
      sel.appendChild(opt);
    }
  } catch (_) {}
}

async function pollJob(jobId) {
  state.jobId = jobId;
  if (state.pollTimer) clearInterval(state.pollTimer);

  const tick = async () => {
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
    el("analyze-btn").disabled = false;
    el("progress-banner").classList.add("hidden");
    el("empty-state").classList.add("hidden");
    el("studio").classList.remove("hidden");
    renderStudio();
    refreshRecentJobs();
  };

  await tick();
  state.pollTimer = setInterval(tick, 1100);
}

function renderStudio() {
  const job = state.job;
  if (!job) return;
  const video = job.video || {};
  el("source-title").textContent = video.title || "Extracted Viral Clips";
  el("source-meta").textContent = `${job.clips.length} vertical 9:16 clips · Source ${fmtTime(video.duration || 0)}`;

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
    const s = clip.scores || {};
    card.innerHTML = `
      <div class="clip-top">
        <div class="clip-title">${escapeHtml(clip.title)}</div>
        <span class="viral-pill">${clip.viral_score}/100</span>
      </div>
      <div class="clip-meta">
        <span>${fmtTime(clip.start)} - ${fmtTime(clip.end)} (${clip.duration}s)</span>
        <span>${clip.captions.length} cues · ${clip.crop_mode}</span>
      </div>
      <div class="mini-bars">
        <div>Audio<div class="mini-bar-track"><div class="mini-bar-fill" style="width:${s.audio || 50}%"></div></div></div>
        <div>Hook<div class="mini-bar-track"><div class="mini-bar-fill" style="width:${s.hook || 50}%"></div></div></div>
        <div>Pace<div class="mini-bar-track"><div class="mini-bar-fill" style="width:${s.pacing || 50}%"></div></div></div>
        <div>Motion<div class="mini-bar-track"><div class="mini-bar-fill" style="width:${s.visual || 50}%"></div></div></div>
      </div>
      <div class="tag-row">
        ${(clip.reasons || []).map((r) => `<span class="tag">${escapeHtml(r)}</span>`).join("")}
      </div>
    `;
    list.appendChild(card);
  }
}

function selectClip(clipId) {
  state.selectedClipId = clipId;
  renderClipsList();
  const clip = getSelectedClip();
  if (!clip) return;

  el("active-clip-title").textContent = clip.title;
  el("active-score-badge").textContent = `${clip.viral_score}`;
  el("active-clip-reasons").innerHTML = (clip.reasons || [])
    .map((r) => `<span class="tag">${escapeHtml(r)}</span>`)
    .join("");

  const vid = el("clip-video");
  vid.src = `${clip.preview_url}?t=${Date.now()}`;
  vid.load();

  el("trim-start").value = clip.start;
  el("trim-end").value = clip.end;
  el("clip-crop-mode").value = clip.crop_mode || "smart";

  const st = clip.style || {
    preset: "viral_bold",
    font_size: 68,
    primary_color: "#FFFFFF",
    highlight_color: "#FFD426",
    position: "bottom",
    uppercase: true,
  };
  clip.style = st;

  el("cap-preset").value = st.preset;
  el("cap-position").value = st.position;
  el("cap-size").value = st.font_size;
  el("cap-size-val").textContent = st.font_size;
  el("cap-highlight").value = st.highlight_color;
  el("cap-uppercase").checked = st.uppercase;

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
    container.innerHTML = `<p class="muted">No spoken captions auto-detected in this window. Click "+ Add Cue at Playhead" to add custom captions.</p>`;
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
      el("clip-video").currentTime = cue.start;
      el("clip-video").play();
    };
    row.querySelector(".cue-start").oninput = (e) => {
      cue.start = parseFloat(e.target.value) || 0;
      markDirtyAndSync();
    };
    row.querySelector(".cue-end").oninput = (e) => {
      cue.end = parseFloat(e.target.value) || 0.2;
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

  const t = el("clip-video").currentTime || 0;
  const active = clip.captions.find((c) => t >= c.start && t <= c.end) || null;

  document.querySelectorAll(".cue-row").forEach((r) => {
    r.classList.toggle("is-active", active && r.dataset.cueId === active.id);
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
        return `<span style="color:${st.highlight_color || "#FFD426"}">${escapeHtml(tok)}</span>`;
      }
      return escapeHtml(tok);
    })
    .join(" ");

  overlay.innerHTML = `<span class="cue-box">${colored}</span>`;
}

function markDirtyAndSync() {
  el("save-status").textContent = "Saving...";
  if (state.saveTimer) clearTimeout(state.saveTimer);
  state.saveTimer = setTimeout(saveCaptions, 450);
}

async function saveCaptions() {
  const clip = getSelectedClip();
  if (!clip || !state.jobId) return;
  const res = await fetch(`/api/jobs/${state.jobId}/clips/${clip.clip_id}/captions`, {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      captions: clip.captions,
      style: clip.style,
    }),
  });
  if (res.ok) {
    el("save-status").textContent = "Saved ✓";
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

// Event bindings
el("url-form").onsubmit = async (e) => {
  e.preventDefault();
  const url = el("url-input").value.trim();
  if (!url) return;
  el("analyze-btn").disabled = true;
  showBanner("Submitting link to ViralCuts pipeline...", 0.03);
  const res = await fetch("/api/jobs", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      url,
      target_clips: Math.max(10, parseInt(el("clip-count").value, 10) || 10),
      live_seconds: parseInt(el("live-seconds").value, 10) || 240,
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
  pollJob(data.job_id);
};

el("demo-btn").onclick = async () => {
  el("analyze-btn").disabled = true;
  showBanner("Starting offline demo live stream...", 0.04);
  const res = await fetch(
    `/api/jobs/demo?target_clips=${Math.max(10, parseInt(el("clip-count").value, 10) || 10)}&model_name=${el("whisper-model").value}&crop_mode=${el("crop-mode").value}`,
    { method: "POST" }
  );
  const data = await res.json();
  pollJob(data.job_id);
};

el("upload-input").onchange = async (e) => {
  const file = e.target.files[0];
  if (!file) return;
  el("analyze-btn").disabled = true;
  showBanner(`Uploading ${file.name}...`, 0.05);
  const fd = new FormData();
  fd.append("file", file);
  fd.append("target_clips", String(Math.max(10, parseInt(el("clip-count").value, 10) || 10)));
  fd.append("model_name", el("whisper-model").value);
  fd.append("crop_mode", el("crop-mode").value);
  const res = await fetch("/api/jobs/upload", { method: "POST", body: fd });
  const data = await res.json();
  if (!res.ok) {
    el("analyze-btn").disabled = false;
    showBanner("Upload Error", 1, data.detail || "Upload failed");
    return;
  }
  pollJob(data.job_id);
};

el("recent-jobs").onchange = (e) => {
  if (e.target.value) pollJob(e.target.value);
};

el("clip-video").ontimeupdate = updateLiveOverlay;
el("clip-video").onseeked = updateLiveOverlay;

["cap-preset", "cap-position", "cap-size", "cap-highlight", "cap-uppercase"].forEach((id) => {
  el(id).oninput = readStyleControls;
});

el("add-cue-btn").onclick = () => {
  const clip = getSelectedClip();
  if (!clip) return;
  const now = Number((el("clip-video").currentTime || 0).toFixed(2));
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

el("apply-trim-btn").onclick = async () => {
  const clip = getSelectedClip();
  if (!clip) return;
  el("apply-trim-btn").disabled = true;
  el("apply-trim-btn").textContent = "Re-rendering...";
  const res = await fetch(`/api/jobs/${state.jobId}/clips/${clip.clip_id}/trim`, {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      start: parseFloat(el("trim-start").value),
      end: parseFloat(el("trim-end").value),
      crop_mode: el("clip-crop-mode").value,
    }),
  });
  el("apply-trim-btn").disabled = false;
  el("apply-trim-btn").textContent = "Apply Trim / Crop";
  if (res.ok) {
    const updated = await res.json();
    const idx = state.job.clips.findIndex((c) => c.clip_id === updated.clip_id);
    if (idx >= 0) state.job.clips[idx] = updated;
    selectClip(updated.clip_id);
  }
};

el("export-clip-btn").onclick = async () => {
  const clip = getSelectedClip();
  if (!clip) return;
  await saveCaptions();
  const btn = el("export-clip-btn");
  btn.disabled = true;
  btn.textContent = "Burning Captions & Encoding 1080p MP4...";
  const res = await fetch(`/api/jobs/${state.jobId}/clips/${clip.clip_id}/export`, { method: "POST" });
  btn.disabled = false;
  btn.textContent = "Export 1080p Vertical MP4 (Burned Captions)";
  if (res.ok) {
    window.location.href = `/api/jobs/${state.jobId}/clips/${clip.clip_id}/download`;
  }
};

el("export-all-btn").onclick = async () => {
  if (!state.jobId) return;
  const btn = el("export-all-btn");
  btn.disabled = true;
  btn.textContent = "Exporting 10+ Clips...";
  const res = await fetch(`/api/jobs/${state.jobId}/export-all`, { method: "POST" });
  btn.disabled = false;
  btn.textContent = "Export All 1080p";
  if (res.ok) {
    const data = await res.json();
    alert(`Exported ${data.exported_count} vertical 1080x1920 MP4 clips with burned-in captions into jobs/${state.jobId}/exports/`);
  }
};

refreshRecentJobs();
