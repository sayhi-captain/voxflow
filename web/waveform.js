// Persistent acoustic monitor: 25 Hz waveform envelope history, event markers,
// timeline scrubber, and live oscilloscope overlay.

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

function stageColor(stage) {
  switch (stage) {
    case "speaking": return "#10b981";
    case "evaluating": return "#f59e0b";
    case "barge_pending": return "#fb7185";
    case "thinking": return "#a78bfa";
    case "agent": return "#38bdf8";
    case "listening": return "#22d3ee";
    default: return "#475569";
  }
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

    this.canvas.addEventListener("click", (ev) => this._handleCanvasClick(ev));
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
    }
    this.syncScrubber();
  }

  setSelectedTime(tMs) {
    this.selectedMs = typeof tMs === "number" ? tMs : null;
  }

  currentTimelineMs() {
    const snap = this.getSnapshot();
    if (!snap.callStartedAt) {
      return this.history.length ? this.history[this.history.length - 1].tMs : 0;
    }
    return this.timelineBaseMs + Math.max(0, performance.now() - snap.callStartedAt);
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
    const curMs = this.history.length ? this.history[this.viewEndIdx].tMs : 0;
    const totalMs = this.history.length ? this.history[maxIdx].tMs : 0;
    this.scrubTimeEl.textContent = `${formatTimelineMs(curMs)} / ${formatTimelineMs(totalMs)}`;
  }

  jumpTo(tMs) {
    if (!this.history.length) return;
    let best = this.history.length - 1;
    for (let i = 0; i < this.history.length; i++) {
      if (this.history[i].tMs >= tMs) {
        best = i;
        break;
      }
    }
    const maxIdx = this.history.length - 1;
    this.viewEndIdx = Math.min(
      maxIdx,
      Math.max(Math.min(WINDOW_BARS - 1, maxIdx), best + Math.floor(WINDOW_BARS * 0.25))
    );
    this.selectedMs = tMs;
    this.followLive = false;
    this.syncScrubber();
  }

  recordMarker(short, color, label, traceId = null) {
    const tMs = this.currentTimelineMs();
    this.markers.push({ tMs, short, color, label, traceId });
    return tMs;
  }

  _layout(w) {
    const padX = 10;
    const gap = 2;
    const barW = Math.max(2, (w - padX * 2 - (WINDOW_BARS - 1) * gap) / WINDOW_BARS);
    const endIdx = this.history.length ? Math.min(this.viewEndIdx, this.history.length - 1) : -1;
    const startIdx = endIdx - WINDOW_BARS + 1;
    return { padX, gap, barW, startIdx, endIdx };
  }

  _xForTime(tMs, padX, gap, barW, startIdx, endIdx) {
    const firstValidIdx = Math.max(0, startIdx);
    if (endIdx < firstValidIdx) return null;
    let slot = WINDOW_BARS - 1;
    for (let s = firstValidIdx; s <= endIdx; s++) {
      if (this.history[s].tMs >= tMs) {
        slot = s - startIdx;
        break;
      }
    }
    return padX + slot * (barW + gap) + barW * 0.5;
  }

  _handleCanvasClick(ev) {
    if (!this.history.length) return;
    const rect = this.canvas.getBoundingClientRect();
    if (rect.width <= 0) return;
    const clickX = ev.clientX - rect.left;
    const { padX, gap, barW, startIdx, endIdx } = this._layout(rect.width);
    if (endIdx < 0) return;
    const firstValidIdx = Math.max(0, startIdx);
    const minT = this.history[firstValidIdx].tMs;
    const maxT = this.history[endIdx].tMs;

    // 1. Prefer snapping to a visible decision marker if clicked nearby.
    let bestMarker = null;
    let bestDist = 18;
    for (let i = 0; i < this.markers.length; i++) {
      const mk = this.markers[i];
      if (mk.tMs < minT || mk.tMs > maxT + SAMPLE_STEP_MS) continue;
      const mx = this._xForTime(mk.tMs, padX, gap, barW, startIdx, endIdx);
      if (mx === null) continue;
      const dist = Math.abs(mx - clickX);
      if (dist <= bestDist) {
        bestDist = dist;
        bestMarker = mk;
      }
    }

    let targetMs;
    if (bestMarker) {
      targetMs = bestMarker.tMs;
    } else {
      const slot = Math.round((clickX - padX - barW * 0.5) / (barW + gap));
      const idx = Math.max(firstValidIdx, Math.min(endIdx, startIdx + slot));
      targetMs = this.history[idx].tMs;
    }

    this.selectedMs = targetMs;
    this.followLive = false;
    this.syncScrubber();
    if (this.onSelectTime) {
      this.onSelectTime(targetMs, bestMarker);
    }
  }

  _updateSilenceBar(snap) {
    if (!snap.live || snap.stage !== "evaluating" || snap.speechEndedAt <= 0) return;
    const elapsed = Math.max(0, Math.round(performance.now() - snap.speechEndedAt));
    const target = Math.max(1, Math.round(snap.targetWindowMs || 500));
    const pct = Math.min(100, (elapsed / target) * 100);
    this.silenceBarEl.style.width = pct.toFixed(1) + "%";
    this.silenceBarEl.style.background = pct >= 90 ? "var(--amber)" : "var(--cyan)";
    this.silenceValEl.textContent = `${elapsed} / ${target} ms`;
  }

  _drawBars(w, h, midY, padX, gap, barW, startIdx) {
    const maxAmp = h * 0.34;
    const c2d = this.c2d;
    for (let slot = 0; slot < WINDOW_BARS; slot++) {
      const idx = startIdx + slot;
      if (idx < 0 || idx >= this.history.length) continue;
      const s = this.history[idx];
      const x = padX + slot * (barW + gap);
      const uH = Math.max(2, s.u * maxAmp);
      const aH = s.a * maxAmp;

      c2d.fillStyle = stageColor(s.stage === "agent" ? "idle" : s.stage);
      c2d.globalAlpha = s.stage === "agent" ? 0.28 : 0.86;
      c2d.fillRect(x, midY - uH, barW, uH * 2);

      if (aH > 1.5) {
        c2d.fillStyle = "#a78bfa";
        c2d.globalAlpha = 0.88;
        c2d.fillRect(x, midY - aH, barW, aH * 2);
      }
    }
    c2d.globalAlpha = 1;
  }

  _drawMarkers(w, h, padX, gap, barW, startIdx, endIdx) {
    if (endIdx < 0 || !this.markers.length) return;
    const c2d = this.c2d;
    const firstValidIdx = Math.max(0, startIdx);
    const minT = this.history[firstValidIdx].tMs;
    const maxT = this.history[endIdx].tMs;
    let lastLabelX = -100;

    c2d.font = "600 10px ui-monospace, SFMono-Regular, Menlo, monospace";
    for (let i = 0; i < this.markers.length; i++) {
      const mk = this.markers[i];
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
        c2d.fillStyle = "#0b0f17";
        c2d.fillText(mk.short, bx + 4, 13);
        lastLabelX = bx + tw;
      }
    }
    c2d.globalAlpha = 1;
  }

  _drawSelection(w, h, padX, gap, barW, startIdx, endIdx) {
    if (this.selectedMs === null || endIdx < 0) return;
    const firstValidIdx = Math.max(0, startIdx);
    const minT = this.history[firstValidIdx].tMs;
    const maxT = this.history[endIdx].tMs;
    if (this.selectedMs < minT - SAMPLE_STEP_MS || this.selectedMs > maxT + SAMPLE_STEP_MS) return;
    const x = this._xForTime(this.selectedMs, padX, gap, barW, startIdx, endIdx);
    if (x === null) return;

    const c2d = this.c2d;
    c2d.save();
    c2d.strokeStyle = "#22d3ee";
    c2d.lineWidth = 2;
    c2d.shadowColor = "rgba(34, 211, 238, 0.7)";
    c2d.shadowBlur = 6;
    c2d.beginPath();
    c2d.moveTo(x, 2);
    c2d.lineTo(x, h - 2);
    c2d.stroke();

    c2d.fillStyle = "#22d3ee";
    c2d.beginPath();
    c2d.arc(x, 6, 3.5, 0, Math.PI * 2);
    c2d.fill();
    c2d.restore();
  }

  _drawLiveScope(snap, w, h, midY) {
    if (!snap.live || !this.followLive) return;
    const activeAnalyser = snap.stage === "agent" ? snap.agentAnalyser : snap.micAnalyser;
    const activeBuf = snap.stage === "agent" ? this.agentTimeBuf : this.micTimeBuf;
    if (!activeAnalyser) return;
    const c2d = this.c2d;
    activeAnalyser.getByteTimeDomainData(activeBuf);
    c2d.strokeStyle = snap.stage === "agent" ? "rgba(196, 181, 253, 0.85)" : "rgba(226, 232, 240, 0.5)";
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

    const c2d = this.c2d;
    c2d.clearRect(0, 0, w, h);

    const midY = h * 0.56;
    c2d.strokeStyle = "rgba(148, 163, 184, 0.16)";
    c2d.lineWidth = 1;
    c2d.beginPath();
    c2d.moveTo(0, midY);
    c2d.lineTo(w, midY);
    c2d.stroke();

    const { padX, gap, barW, startIdx, endIdx } = this._layout(w);

    this._drawBars(w, h, midY, padX, gap, barW, startIdx);
    this._drawMarkers(w, h, padX, gap, barW, startIdx, endIdx);
    this._drawSelection(w, h, padX, gap, barW, startIdx, endIdx);
    this._drawLiveScope(snap, w, h, midY);
  }
}
