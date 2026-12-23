// Persistent acoustic monitor: 25 Hz waveform envelope history, event markers,
// live right-anchored oscilloscope, and centered-playhead DAW replay scrubber.

const SAMPLE_STEP_MS = 40; // 25 Hz envelope history (~1500 samples/min)
const WINDOW_BARS = 96;    // ~3.84 s visible on canvas at once

export function formatTimelineMs(ms) {
  const totalSec = Math.max(0, ms / 1000);
  const m = String(Math.floor(totalSec / 60)).padStart(2, "0");
  const s = (totalSec % 60).toFixed(1).padStart(4, "0");
  return `${m}:${s}`;
}

function sampleRMS(analyser, buf) {
  if (!analyser) return 0;
  analyser.getByteTimeDomainData(buf);
  let sum = 0;
  for (let i = 0; i < buf.length; i++) {
    const v = (buf[i] - 128) / 128;
    sum += v * v;
  }
  return Math.min(1, Math.sqrt(sum / buf.length) * 3.4);
}

function getWavePalette() {
  const light = typeof document !== "undefined" && document.documentElement.dataset.theme === "light";
  if (light) {
    return {
      light: true,
      baseline: "rgba(15, 23, 42, 0.14)",
      gridLine: "rgba(15, 23, 42, 0.08)",
      gridText: "rgba(71, 85, 105, 0.76)",
      pastTint: "rgba(8, 145, 178, 0.08)",
      playhead: "#0891b2",
      playheadGlow: "rgba(8, 145, 178, 0.28)",
      playheadBand: "rgba(8, 145, 178, 0.1)",
      pillBg: "#ffffff",
      pillText: "#0891b2",
      markerText: "#ffffff",
      agentBar: "#7c3aed",
      scopeAgent: "rgba(124, 58, 237, 0.78)",
      scopeMic: "rgba(15, 23, 42, 0.45)",
      stages: {
        speaking: "#059669",
        evaluating: "#d97706",
        barge_pending: "#e11d48",
        thinking: "#7c3aed",
        agent: "#0284c7",
        listening: "#0891b2",
        idle: "#64748b",
      },
    };
  }
  return {
    light: false,
    baseline: "rgba(148, 163, 184, 0.16)",
    gridLine: "rgba(148, 163, 184, 0.11)",
    gridText: "rgba(148, 163, 184, 0.48)",
    pastTint: "rgba(34, 211, 238, 0.07)",
    playhead: "#22d3ee",
    playheadGlow: "rgba(34, 211, 238, 0.85)",
    playheadBand: "rgba(34, 211, 238, 0.16)",
    pillBg: "#070a10",
    pillText: "#22d3ee",
    markerText: "#070a10",
    agentBar: "#a78bfa",
    scopeAgent: "rgba(196, 181, 253, 0.85)",
    scopeMic: "rgba(226, 232, 240, 0.5)",
    stages: {
      speaking: "#10b981",
      evaluating: "#f59e0b",
      barge_pending: "#fb7185",
      thinking: "#a78bfa",
      agent: "#38bdf8",
      listening: "#22d3ee",
      idle: "#475569",
    },
  };
}

function stageColor(stage, pal) {
  return pal.stages[stage] || pal.stages.idle;
}

export class WaveformMonitor {
  constructor({ canvas, scrubEl, scrubTimeEl, silenceBarEl, silenceValEl, getSnapshot, onSelectTime }) {
    this.canvas = canvas;
    this.c2d = canvas.getContext("2d");
    this.scrubEl = scrubEl;
    this.scrubTimeEl = scrubTimeEl;
    this.silenceBarEl = silenceBarEl;
    this.silenceValEl = silenceValEl;
    this.getSnapshot = getSnapshot;
    this.onSelectTime = onSelectTime;

    this.micTimeBuf = new Uint8Array(256);
    this.agentTimeBuf = new Uint8Array(256);
    this.history = []; // { tMs, u, a, stage }
    this.markers = []; // { tMs, short, color, label, traceId }
    this.timelineBaseMs = 0;
    this.followLive = true;
    this.viewEndIdx = 0;
    this.selectedMs = null;
    this.lastSamplePerf = 0;
    this.rafId = 0;

    this._dragging = false;
    this._dragStartX = 0;
    this._dragStartMs = 0;

    this._onResize = () => this.resize();
    window.addEventListener("resize", this._onResize);
    this.resize();

    this.scrubEl.addEventListener("input", () => {
      const idx = Number(this.scrubEl.value);
      const maxIdx = Math.max(0, this.history.length - 1);
      const snap = this.getSnapshot();
      this.viewEndIdx = idx;
      this.followLive = Boolean(snap.live) && idx >= maxIdx - 2;
      const curMs = this.history.length ? this.history[Math.min(idx, maxIdx)].tMs : null;
      this.selectedMs = this.followLive ? null : curMs;
      this.syncScrubber();
      if (!this.followLive && curMs !== null && this.onSelectTime) {
        this.onSelectTime(curMs, null);
      }
    });

    this._bindCanvasPointerEvents();
  }

  _bindCanvasPointerEvents() {
    this.canvas.addEventListener("pointerdown", (ev) => {
      if (!this.history.length) return;
      this._dragging = true;
      this._dragStartX = ev.clientX;
      this._dragStartMs = this._activeCursorMs();
      this.canvas.setPointerCapture(ev.pointerId);
    });

    this.canvas.addEventListener("pointermove", (ev) => {
      if (!this._dragging || !this.history.length) return;
      const dx = ev.clientX - this._dragStartX;
      if (Math.abs(dx) < 3) return;
      const rect = this.canvas.getBoundingClientRect();
      if (rect.width <= 0) return;
      const { pxPerMs } = this._centeredMetrics(rect.width);
      const total = this.getTotalDurationMs();
      const targetMs = Math.max(0, Math.min(total, this._dragStartMs - dx / pxPerMs));
      this.setPlaybackTime(targetMs);
      if (this.onSelectTime) this.onSelectTime(targetMs, null);
    });

    this.canvas.addEventListener("pointerup", (ev) => {
      if (!this._dragging) return;
      this._dragging = false;
      const moved = Math.abs(ev.clientX - this._dragStartX);
      if (moved < 5) {
        this._handleCanvasClick(ev);
      }
    });

    this.canvas.addEventListener("pointercancel", () => {
      this._dragging = false;
    });
  }

  start() {
    if (this.rafId) return;
    const loop = (nowMs) => {
      this._draw(nowMs);
      this.rafId = requestAnimationFrame(loop);
    };
    this.rafId = requestAnimationFrame(loop);
  }

  resize() {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const rect = this.canvas.getBoundingClientRect();
    if (rect.width > 0 && rect.height > 0) {
      this.canvas.width = Math.round(rect.width * dpr);
      this.canvas.height = Math.round(rect.height * dpr);
      this.c2d.setTransform(dpr, 0, 0, dpr, 0, 0);
    }
  }

  beginNextCall() {
    this.timelineBaseMs = this.history.length ? this.history[this.history.length - 1].tMs + 1000 : 0;
  }

  setFollowLive(follow) {
    this.followLive = Boolean(follow);
    if (this.followLive) {
      this.selectedMs = null;
    } else if (this.selectedMs === null && this.history.length) {
      this.selectedMs = this.history[this.history.length - 1].tMs;
    }
    this.syncScrubber();
  }

  setSelectedTime(tMs) {
    this.selectedMs = typeof tMs === "number" ? tMs : null;
    if (this.selectedMs !== null && this.history.length) {
      this.viewEndIdx = this._indexForTime(this.selectedMs);
      this.syncScrubber();
    }
  }

  currentTimelineMs() {
    const snap = this.getSnapshot();
    if (!snap.callStartedAt) {
      return this.history.length ? this.history[this.history.length - 1].tMs : 0;
    }
    return this.timelineBaseMs + Math.max(0, performance.now() - snap.callStartedAt);
  }

  _activeCursorMs() {
    if (typeof this.selectedMs === "number") return this.selectedMs;
    return this.history.length ? this.history[this.history.length - 1].tMs : 0;
  }

  _indexForTime(tMs) {
    if (!this.history.length) return 0;
    let lo = 0;
    let hi = this.history.length - 1;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (this.history[mid].tMs < tMs) lo = mid + 1;
      else hi = mid;
    }
    return lo;
  }

  syncScrubber() {
    const maxIdx = Math.max(0, this.history.length - 1);
    this.scrubEl.max = String(maxIdx);
    this.scrubEl.disabled = this.history.length === 0;
    this.canvas.classList.toggle("interactive", this.history.length > 0);
    if (this.followLive) {
      this.viewEndIdx = maxIdx;
      this.scrubEl.value = String(maxIdx);
    } else {
      this.viewEndIdx = Math.min(this.viewEndIdx, maxIdx);
      this.scrubEl.value = String(this.viewEndIdx);
    }
    const curMs = this.followLive
      ? (this.history.length ? this.history[maxIdx].tMs : 0)
      : this._activeCursorMs();
    const totalMs = this.history.length ? this.history[maxIdx].tMs : 0;
    this.scrubTimeEl.textContent = `${formatTimelineMs(curMs)} / ${formatTimelineMs(totalMs)}`;
  }

  getTotalDurationMs() {
    return this.history.length ? this.history[this.history.length - 1].tMs : 0;
  }

  setPlaybackTime(tMs) {
    if (!this.history.length) return;
    const clamped = Math.max(0, Math.min(this.getTotalDurationMs(), tMs));
    this.selectedMs = clamped;
    this.viewEndIdx = this._indexForTime(clamped);
    this.followLive = false;
    this.syncScrubber();
  }

  jumpTo(tMs) {
    this.setPlaybackTime(tMs);
  }

  recordMarker(short, color, label, traceId = null) {
    const tMs = this.currentTimelineMs();
    this.markers.push({ tMs, short, color, label, traceId });
    return tMs;
  }

  _centeredMetrics(w) {
    const padX = 8;
    const gap = 2;
    const barW = Math.max(2, (w - padX * 2 - (WINDOW_BARS - 1) * gap) / WINDOW_BARS);
    const pxPerMs = (barW + gap) / SAMPLE_STEP_MS;
    return { padX, gap, barW, pxPerMs };
  }

  _liveLayout(w) {
    const padX = 10;
    const gap = 2;
    const barW = Math.max(2, (w - padX * 2 - (WINDOW_BARS - 1) * gap) / WINDOW_BARS);
    const endIdx = this.history.length ? Math.min(this.viewEndIdx, this.history.length - 1) : -1;
    const startIdx = endIdx - WINDOW_BARS + 1;
    return { padX, gap, barW, startIdx, endIdx };
  }

  _handleCanvasClick(ev) {
    if (!this.history.length) return;
    const rect = this.canvas.getBoundingClientRect();
    if (rect.width <= 0) return;
    const clickX = ev.clientX - rect.left;
    const total = this.getTotalDurationMs();

    let targetMs;
    let bestMarker = null;

    if (!this.followLive) {
      const { pxPerMs } = this._centeredMetrics(rect.width);
      const centerX = rect.width * 0.5;
      const curMs = this._activeCursorMs();
      let bestDist = 18;
      for (const mk of this.markers) {
        const mx = centerX + (mk.tMs - curMs) * pxPerMs;
        if (mx < -20 || mx > rect.width + 20) continue;
        const dist = Math.abs(mx - clickX);
        if (dist <= bestDist) {
          bestDist = dist;
          bestMarker = mk;
        }
      }
      targetMs = bestMarker
        ? bestMarker.tMs
        : Math.max(0, Math.min(total, curMs + (clickX - centerX) / pxPerMs));
    } else {
      const { padX, gap, barW, startIdx, endIdx } = this._liveLayout(rect.width);
      if (endIdx < 0) return;
      const firstValidIdx = Math.max(0, startIdx);
      const slot = Math.round((clickX - padX - barW * 0.5) / (barW + gap));
      const idx = Math.max(firstValidIdx, Math.min(endIdx, startIdx + slot));
      targetMs = this.history[idx].tMs;
    }

    this.setPlaybackTime(targetMs);
    if (this.onSelectTime) {
      this.onSelectTime(targetMs, bestMarker);
    }
  }

  _updateSilenceBar(snap) {
    if (!this.silenceBarEl || !this.silenceValEl) return;
    if (!snap.live || snap.stage !== "evaluating" || snap.speechEndedAt <= 0) return;
    const elapsed = Math.max(0, Math.round(performance.now() - snap.speechEndedAt));
    const target = Math.max(1, Math.round(snap.targetWindowMs || 500));
    const pct = Math.min(100, (elapsed / target) * 100);
    this.silenceBarEl.style.width = pct.toFixed(1) + "%";
    this.silenceBarEl.style.background = pct >= 90 ? "var(--amber)" : "var(--cyan)";
    this.silenceValEl.textContent = `${elapsed} / ${target} ms`;
  }

  _drawLiveBars(w, h, midY, padX, gap, barW, startIdx, pal) {
    const maxAmp = h * 0.32;
    const c2d = this.c2d;
    for (let slot = 0; slot < WINDOW_BARS; slot++) {
      const idx = startIdx + slot;
      if (idx < 0 || idx >= this.history.length) continue;
      const s = this.history[idx];
      const x = padX + slot * (barW + gap);
      const uH = Math.max(2, s.u * maxAmp);
      const aH = s.a * maxAmp;

      c2d.fillStyle = stageColor(s.stage === "agent" ? "idle" : s.stage, pal);
      c2d.globalAlpha = s.stage === "agent" ? 0.28 : 0.86;
      c2d.fillRect(x, midY - uH, barW, uH * 2);

      if (aH > 1.5) {
        c2d.fillStyle = pal.agentBar;
        c2d.globalAlpha = 0.88;
        c2d.fillRect(x, midY - aH, barW, aH * 2);
      }
    }
    c2d.globalAlpha = 1;
  }

  _drawLiveMarkers(w, h, padX, gap, barW, startIdx, endIdx, pal) {
    if (endIdx < 0 || !this.markers.length) return;
    const c2d = this.c2d;
    const firstValidIdx = Math.max(0, startIdx);
    const minT = this.history[firstValidIdx].tMs;
    const maxT = this.history[endIdx].tMs;
    let lastLabelX = -100;

    c2d.font = "600 10px ui-monospace, SFMono-Regular, Menlo, monospace";
    for (const mk of this.markers) {
      if (mk.tMs < minT || mk.tMs > maxT + SAMPLE_STEP_MS) continue;
      let slot = WINDOW_BARS - 1;
      for (let s = firstValidIdx; s <= endIdx; s++) {
        if (this.history[s].tMs >= mk.tMs) {
          slot = s - startIdx;
          break;
        }
      }
      const x = padX + slot * (barW + gap) + barW * 0.5;
      c2d.strokeStyle = mk.color;
      c2d.globalAlpha = 0.55;
      c2d.lineWidth = 1;
      c2d.beginPath();
      c2d.moveTo(x, 18);
      c2d.lineTo(x, h - 4);
      c2d.stroke();

      if (x - lastLabelX >= 36) {
        c2d.globalAlpha = 0.95;
        const tw = c2d.measureText(mk.short).width + 8;
        const bx = Math.max(4, Math.min(w - tw - 4, x - tw * 0.5));
        c2d.fillStyle = mk.color;
        c2d.fillRect(bx, 3, tw, 14);
        c2d.fillStyle = pal.markerText;
        c2d.fillText(mk.short, bx + 4, 13);
        lastLabelX = bx + tw;
      }
    }
    c2d.globalAlpha = 1;
  }

  _drawCenteredReplay(w, h, midY, pal) {
    const c2d = this.c2d;
    const centerX = w * 0.5;
    const cursorMs = this._activeCursorMs();
    const { barW, pxPerMs } = this._centeredMetrics(w);
    const maxAmp = h * 0.29;

    // Subtle past backdrop tint on the left half
    const pastGrad = c2d.createLinearGradient(0, 0, centerX, 0);
    pastGrad.addColorStop(0, "rgba(0, 0, 0, 0)");
    pastGrad.addColorStop(1, pal.pastTint);
    c2d.fillStyle = pastGrad;
    c2d.fillRect(0, 0, centerX, h);

    // Scrolling 1-second time grid ticks
    const halfSpanMs = (w * 0.5) / pxPerMs;
    const totalMs = this.getTotalDurationMs();
    const firstSec = Math.max(0, Math.floor((cursorMs - halfSpanMs) / 1000));
    const lastSec = Math.min(Math.ceil(totalMs / 1000), Math.ceil((cursorMs + halfSpanMs) / 1000));
    c2d.font = "500 9.5px ui-monospace, SFMono-Regular, Menlo, monospace";
    for (let sec = firstSec; sec <= lastSec; sec++) {
      const tx = centerX + (sec * 1000 - cursorMs) * pxPerMs;
      c2d.strokeStyle = pal.gridLine;
      c2d.lineWidth = 1;
      c2d.beginPath();
      c2d.moveTo(tx, 20);
      c2d.lineTo(tx, h - 15);
      c2d.stroke();
      c2d.fillStyle = pal.gridText;
      const label = `${String(Math.floor(sec / 60)).padStart(2, "0")}:${String(sec % 60).padStart(2, "0")}`;
      c2d.fillText(label, tx + 3, h - 4);
    }

    // Bars: past (<= cursorMs) vivid, future (> cursorMs) dimmed look-ahead
    for (let i = 0; i < this.history.length; i++) {
      const s = this.history[i];
      const x = centerX + (s.tMs - cursorMs) * pxPerMs - barW * 0.5;
      if (x + barW < 0 || x > w) continue;

      const isFuture = s.tMs > cursorMs;
      const uH = Math.max(2, s.u * maxAmp);
      const aH = s.a * maxAmp;

      c2d.fillStyle = stageColor(s.stage === "agent" ? "idle" : s.stage, pal);
      const uBase = s.stage === "agent" ? 0.25 : 0.88;
      c2d.globalAlpha = isFuture ? uBase * 0.42 : uBase;
      c2d.fillRect(x, midY - uH, barW, uH * 2);

      if (aH > 1.5) {
        c2d.fillStyle = pal.agentBar;
        c2d.globalAlpha = isFuture ? 0.38 : 0.9;
        c2d.fillRect(x, midY - aH, barW, aH * 2);
      }
    }
    c2d.globalAlpha = 1;

    // Event markers gliding across top track
    let lastLabelRight = -100;
    c2d.font = "600 10px ui-monospace, SFMono-Regular, Menlo, monospace";
    for (const mk of this.markers) {
      const x = centerX + (mk.tMs - cursorMs) * pxPerMs;
      if (x < -30 || x > w + 30) continue;
      const isFuture = mk.tMs > cursorMs;
      const isAtHead = Math.abs(mk.tMs - cursorMs) < 160;
      c2d.strokeStyle = mk.color;
      c2d.globalAlpha = isAtHead ? 0.95 : (isFuture ? 0.32 : 0.62);
      c2d.lineWidth = isAtHead ? 1.8 : 1;
      c2d.beginPath();
      c2d.moveTo(x, 19);
      c2d.lineTo(x, h - 16);
      c2d.stroke();

      const tw = c2d.measureText(mk.short).width + 10;
      const bx = x - tw * 0.5;
      if (bx > lastLabelRight + 4) {
        c2d.globalAlpha = isAtHead ? 1.0 : (isFuture ? 0.52 : 0.94);
        c2d.fillStyle = mk.color;
        if (typeof c2d.roundRect === "function") {
          c2d.beginPath();
          c2d.roundRect(bx, 3, tw, 15, 4);
          c2d.fill();
        } else {
          c2d.fillRect(bx, 3, tw, 15);
        }
        c2d.fillStyle = pal.markerText;
        c2d.fillText(mk.short, bx + 5, 13.5);
        lastLabelRight = bx + tw;
      }
    }
    c2d.globalAlpha = 1;

    this._drawCenterPlayhead(w, h, centerX, cursorMs, pal);
  }

  _drawCenterPlayhead(w, h, centerX, cursorMs, pal) {
    const c2d = this.c2d;
    c2d.save();

    const glowGrad = c2d.createLinearGradient(centerX - 18, 0, centerX + 18, 0);
    glowGrad.addColorStop(0, "rgba(0, 0, 0, 0)");
    glowGrad.addColorStop(0.5, pal.playheadBand);
    glowGrad.addColorStop(1, "rgba(0, 0, 0, 0)");
    c2d.fillStyle = glowGrad;
    c2d.fillRect(centerX - 18, 0, 36, h);

    c2d.strokeStyle = pal.playhead;
    c2d.lineWidth = 2.2;
    c2d.shadowColor = pal.playheadGlow;
    c2d.shadowBlur = pal.light ? 5 : 8;
    c2d.beginPath();
    c2d.moveTo(centerX, 20);
    c2d.lineTo(centerX, h - 18);
    c2d.stroke();

    c2d.fillStyle = pal.playhead;
    c2d.beginPath();
    c2d.moveTo(centerX, 25);
    c2d.lineTo(centerX - 5, 18);
    c2d.lineTo(centerX + 5, 18);
    c2d.closePath();
    c2d.fill();

    // Bottom centered timestamp pill (never collides with top event marker pills)
    c2d.shadowBlur = 0;
    const tsStr = formatTimelineMs(cursorMs);
    c2d.font = "700 10px ui-monospace, SFMono-Regular, Menlo, monospace";
    const pillW = c2d.measureText(tsStr).width + 12;
    c2d.fillStyle = pal.pillBg;
    c2d.strokeStyle = pal.playhead;
    c2d.lineWidth = 1.2;
    if (typeof c2d.roundRect === "function") {
      c2d.beginPath();
      c2d.roundRect(centerX - pillW / 2, h - 17, pillW, 15, 7);
      c2d.fill();
      c2d.stroke();
    } else {
      c2d.fillRect(centerX - pillW / 2, h - 17, pillW, 15);
      c2d.strokeRect(centerX - pillW / 2, h - 17, pillW, 15);
    }
    c2d.fillStyle = pal.pillText;
    c2d.textAlign = "center";
    c2d.fillText(tsStr, centerX, h - 6);
    c2d.restore();
  }

  _drawLiveScope(snap, w, h, midY, pal) {
    if (!snap.live || !this.followLive) return;
    const activeAnalyser = snap.stage === "agent" ? snap.agentAnalyser : snap.micAnalyser;
    const activeBuf = snap.stage === "agent" ? this.agentTimeBuf : this.micTimeBuf;
    if (!activeAnalyser) return;
    const c2d = this.c2d;
    activeAnalyser.getByteTimeDomainData(activeBuf);
    c2d.strokeStyle = snap.stage === "agent" ? pal.scopeAgent : pal.scopeMic;
    c2d.lineWidth = 1.4;
    c2d.beginPath();
    const step = w / activeBuf.length;
    for (let i = 0; i < activeBuf.length; i++) {
      const y = midY + ((activeBuf[i] - 128) / 128) * (h * 0.28);
      if (i === 0) c2d.moveTo(0, y);
      else c2d.lineTo(i * step, y);
    }
    c2d.stroke();
  }

  _draw(nowMs) {
    const w = this.canvas.clientWidth;
    const h = this.canvas.clientHeight;
    if (w <= 0 || h <= 0) return;

    const snap = this.getSnapshot();
    if (snap.live && nowMs - this.lastSamplePerf >= SAMPLE_STEP_MS) {
      this.lastSamplePerf = nowMs;
      const uRms = sampleRMS(snap.micAnalyser, this.micTimeBuf);
      const aRms = sampleRMS(snap.agentAnalyser, this.agentTimeBuf);
      this.history.push({
        tMs: this.currentTimelineMs(),
        u: snap.stage === "agent" ? uRms * 0.25 : uRms,
        a: aRms,
        stage: snap.stage,
      });
      this.syncScrubber();
    }

    this._updateSilenceBar(snap);

    const pal = getWavePalette();
    const c2d = this.c2d;
    c2d.clearRect(0, 0, w, h);

    const midY = h * 0.56;
    c2d.strokeStyle = pal.baseline;
    c2d.lineWidth = 1;
    c2d.beginPath();
    c2d.moveTo(0, midY);
    c2d.lineTo(w, midY);
    c2d.stroke();

    if (!this.history.length) return;

    if (!this.followLive) {
      this._drawCenteredReplay(w, h, midY, pal);
    } else {
      const { padX, gap, barW, startIdx, endIdx } = this._liveLayout(w);
      this._drawLiveBars(w, h, midY, padX, gap, barW, startIdx, pal);
      this._drawLiveMarkers(w, h, padX, gap, barW, startIdx, endIdx, pal);
      this._drawLiveScope(snap, w, h, midY, pal);
    }
  }
}
