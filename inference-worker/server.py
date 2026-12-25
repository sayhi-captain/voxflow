#!/usr/bin/env python3
"""voxflow Inference Worker (HTTP/1.1 + JSON / binary UDS/TCP contract).

Serves PredictTurn, ListModels, and Health over a Unix domain socket
(default /run/voice/infer.sock) or TCP HTTP port.

Backends (selected via INFER_BACKEND):
  - smart_turn_onnx: runs a Smart Turn ONNX model via onnxruntime + numpy
                     when SMART_TURN_MODEL_PATH points to a valid .onnx file.
  - heuristic (default): zero-weight bilingual (ZH/EN) + acoustic baseline
                     so dynamic_prob can be verified end-to-end before ONNX
                     weights are mounted.
"""

from __future__ import annotations

import base64
from concurrent.futures import ThreadPoolExecutor
import contextlib
from dataclasses import dataclass
import hashlib
import http.server
import json
import math
import multiprocessing
import os
import re
import selectors
import signal
import socket
import socketserver
import struct
import sys
import threading
import time
import unicodedata
from typing import Any, Dict, List, Optional, Tuple


PUNCT_STRIP_RE = re.compile(r"[\s.,!?;:。，！？；：、…~～\"'()（）؟।॥،؛]+")
MAX_BODY_BYTES = 2 * 1024 * 1024


def _is_compact_script_char(ch: str) -> bool:
    cp = ord(ch)
    return (
        0x4E00 <= cp <= 0x9FFF
        or 0x3400 <= cp <= 0x4DBF
        or 0x3040 <= cp <= 0x30FF
        or 0xAC00 <= cp <= 0xD7AF
        or 0x0E00 <= cp <= 0x0E7F
    )


def _has_trailing_digits(text: str) -> bool:
    digits = 0
    for ch in reversed(text.strip()):
        if ch.isspace() or unicodedata.category(ch).startswith("P"):
            continue
        if ch.isdigit():
            digits += 1
            if digits >= 2:
                return True
        else:
            break
    return False


def _measure_utterance_units(text: str) -> Tuple[int, int, int]:
    """Language-agnostic phonetic/lexical complexity estimator across any Unicode script."""
    out: List[str] = []
    last_space = True
    last_compact = False
    for ch in text.strip().lower():
        cat = unicodedata.category(ch)
        if cat[0] in ("L", "N") or ch in ("-", "'"):
            comp = _is_compact_script_char(ch)
            if not last_space and comp != last_compact:
                out.append(" ")
            out.append(ch)
            last_space = False
            last_compact = comp
        elif not last_space:
            out.append(" ")
            last_space = True
    spaced = "".join(out).strip()
    units = 0
    compact_runes = 0
    total_runes = 0
    for field in spaced.split():
        n = len(field)
        if n == 0:
            continue
        total_runes += n
        if _is_compact_script_char(field[0]):
            compact_runes += n
            units += (n + 1) // 2
        else:
            units += 2 if n > 8 else 1
    return units, compact_runes, total_runes


@dataclass(frozen=True)
class PredictResult:
    """Immutable per-request EOU inference output with per-model timings."""

    eou_prob: float
    audio_prob: float
    text_prob: float
    audio_infer_ms: int = 0
    text_infer_ms: int = 0
    lock_wait_ms: float = 0.0
    batch_size: int = 1


_LOCK_WAIT_TLS = threading.local()
_BATCH_SIZE_TLS = threading.local()


def _record_lock_wait_ms(waited_ms: float) -> None:
    acc = getattr(_LOCK_WAIT_TLS, "acc", None)
    if acc is not None:
        acc.append(waited_ms)


def _record_batch_size(batch_size: int) -> None:
    if batch_size > 1:
        prev = getattr(_BATCH_SIZE_TLS, "size", 1)
        if batch_size > prev:
            _BATCH_SIZE_TLS.size = batch_size


@contextlib.contextmanager
def _timed_lock(lock: Any):
    t0 = time.monotonic()
    lock.acquire()
    _record_lock_wait_ms((time.monotonic() - t0) * 1000.0)
    try:
        yield
    finally:
        lock.release()


def _run_tracking_lock_wait(fn):
    prev = getattr(_LOCK_WAIT_TLS, "acc", None)
    acc: List[float] = []
    _LOCK_WAIT_TLS.acc = acc
    try:
        res = fn()
        return res, sum(acc)
    finally:
        _LOCK_WAIT_TLS.acc = prev


class BasePredictor:
    name: str = "base"
    version: str = "0.0.0"
    sha256: str = ""
    license_note: str = "internal"
    languages: List[str] = ["multi"]

    def predict(
        self,
        pcm16: bytes,
        agent_text: str,
        user_text: str,
        language: str,
        asr_confidence: Optional[float] = None,
        text_unfinalized: bool = False,
    ) -> Tuple[float, float, float]:
        raise NotImplementedError


class HeuristicPredictor(BasePredictor):
    """Language-agnostic acoustic + structural EOU fallback when no ONNX model is mounted."""

    name = "voxflow-eou-universal"
    version = "universal-v2"
    license_note = "Apache-2.0 (internal)"

    def predict(
        self,
        pcm16: bytes,
        agent_text: str,
        user_text: str,
        language: str,
        asr_confidence: Optional[float] = None,
        text_unfinalized: bool = False,
    ) -> Tuple[float, float, float]:
        audio_prob = self._score_audio(pcm16)
        text_prob = self._score_text(user_text)
        if user_text.strip():
            w_text = 0.65
            if asr_confidence is not None:
                w_text *= max(0.0, min(1.0, float(asr_confidence)))
            eou_prob = w_text * text_prob + (1.0 - w_text) * audio_prob
        else:
            eou_prob = audio_prob
        eou_prob = max(0.01, min(0.99, eou_prob))
        return eou_prob, audio_prob, text_prob

    def _score_audio(self, pcm16: bytes) -> float:
        n_samples = len(pcm16) // 2
        if n_samples < 320:
            return 0.5
        samples = struct.unpack(f"<{n_samples}h", pcm16[: n_samples * 2])
        tail_n = min(n_samples, 2560)  # 160 ms
        body_start = max(0, n_samples - 7680)  # prior 320 ms
        body_end = max(body_start + 1, n_samples - tail_n)

        def rms(seq) -> float:
            if not seq:
                return 0.0
            return math.sqrt(sum(x * x for x in seq) / len(seq)) / 32768.0

        tail_rms = rms(samples[-tail_n:])
        body_rms = rms(samples[body_start:body_end])
        dur_s = n_samples / 16000.0
        decay_bonus = 0.15 if (body_rms > 0.01 and tail_rms < body_rms * 0.4) else -0.05
        dur_score = 0.45 + min(0.25, dur_s * 0.08) + decay_bonus
        return max(0.05, min(0.95, dur_score))

    def _score_text(self, text: str) -> float:
        t = text.strip()
        if not t:
            return 0.5
        if _has_trailing_digits(t):
            return 0.15
        if t.endswith(("?", "？", "؟", "!", "！", "。", ".", "।", "॥")):
            units, compact_runes, total_runes = _measure_utterance_units(t)
            if units <= 1 and compact_runes <= 1 and total_runes <= 3:
                return 0.35
            return 0.85
        units, _, _ = _measure_utterance_units(t)
        if units <= 1:
            return 0.25
        return 0.55


def _sigmoid(x: float) -> float:
    clamped = max(-60.0, min(60.0, x))
    return 1.0 / (1.0 + math.exp(-clamped))


def _trim_even_pcm16(pcm16: bytes) -> bytes:
    return pcm16[: (len(pcm16) // 2) * 2]


def _mel_filterbank_whisper(np: Any, sr: int = 16000, n_fft: int = 400, n_mels: int = 80) -> Any:
    """Compute Slaney-normalized mel filterbank matching WhisperFeatureExtractor."""
    f_min = 0.0
    f_max = sr / 2.0
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = (min_log_hz - f_min) / f_sp
    logstep = math.log(6.4) / 27.0

    def hz_to_mel(f: float) -> float:
        if f >= min_log_hz:
            return min_log_mel + math.log(f / min_log_hz) / logstep
        return (f - f_min) / f_sp

    def mel_to_hz(m: Any) -> Any:
        hz = f_min + f_sp * m
        return np.where(m >= min_log_mel, min_log_hz * np.exp(logstep * (m - min_log_mel)), hz)

    mels = np.linspace(hz_to_mel(f_min), hz_to_mel(f_max), n_mels + 2, dtype=np.float64)
    hz_pts = mel_to_hz(mels)
    fftfreqs = np.linspace(0.0, f_max, n_fft // 2 + 1, dtype=np.float64)
    fdiff = np.diff(hz_pts)
    ramps = hz_pts[:, None] - fftfreqs[None, :]

    weights = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float64)
    for i in range(n_mels):
        lower = -ramps[i] / fdiff[i]
        upper = ramps[i + 2] / fdiff[i + 1]
        weights[i] = np.maximum(0.0, np.minimum(lower, upper))

    enorm = 2.0 / (hz_pts[2 : n_mels + 2] - hz_pts[:n_mels])
    weights *= enorm[:, None]
    return weights.astype(np.float32)


try:
    from scipy.fft import rfft as _SCIPY_RFFT  # type: ignore
except Exception:
    _SCIPY_RFFT = None


def _rfft_mag_sq(np: Any, windowed_frames: Any) -> Any:
    """Compute power spectrum |rfft|^2 as float32, preferring float32 scipy.fft when available."""
    if _SCIPY_RFFT is not None:
        spec = _SCIPY_RFFT(windowed_frames, axis=1, overwrite_x=False)
        return (spec.real * spec.real + spec.imag * spec.imag).astype(np.float32, copy=False)
    spec = np.fft.rfft(windowed_frames, axis=1)
    return (spec.real * spec.real + spec.imag * spec.imag).astype(np.float32)


def _whisper_log_mel(
    np: Any,
    audio: Any,
    mel_filters: Any,
    target_frames: int = 800,
    window: Any = None,
) -> Any:
    """Compute Whisper-compatible [1, 80, target_frames] log-Mel spectrogram.

    Skips STFT and Mel projection on leading zero-padded frames while preserving
    exact numerical equivalence with the full 8-second window.
    """
    n_fft = 400
    hop = 160
    pad = n_fft // 2
    max_len = target_frames * hop
    if window is None:
        window = (0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(n_fft, dtype=np.float32) / n_fft)).astype(np.float32)

    if audio.size == 0:
        val = np.float32((-10.0 + 4.0) / 4.0)
        return np.full((1, mel_filters.shape[0], target_frames), val, dtype=np.float32)

    if audio.size >= max_len:
        wav = audio[-max_len:]
        wav_pad = np.pad(wav, (pad, pad), mode="reflect")
        strides = (wav_pad.strides[0] * hop, wav_pad.strides[0])
        frames = np.lib.stride_tricks.as_strided(wav_pad, shape=(target_frames, n_fft), strides=strides)
        mag_sq = _rfft_mag_sq(np, frames * window[None, :]).T
        mel_spec = mel_filters @ mag_sq
        log_spec = np.log10(np.maximum(mel_spec, np.float32(1e-10)))
        log_spec = np.maximum(log_spec, log_spec.max() - np.float32(8.0))
        log_spec = (log_spec + np.float32(4.0)) * np.float32(0.25)
        return log_spec.astype(np.float32, copy=False)[None, :, :]

    lead_zeros = max_len - audio.size
    if lead_zeros <= pad:
        wav = np.pad(audio, (lead_zeros, 0), mode="constant")
        wav_pad = np.pad(wav, (pad, pad), mode="reflect")
        strides = (wav_pad.strides[0] * hop, wav_pad.strides[0])
        frames = np.lib.stride_tricks.as_strided(wav_pad, shape=(target_frames, n_fft), strides=strides)
        mag_sq = _rfft_mag_sq(np, frames * window[None, :]).T
        mel_spec = mel_filters @ mag_sq
        log_spec = np.log10(np.maximum(mel_spec, np.float32(1e-10)))
        log_spec = np.maximum(log_spec, log_spec.max() - np.float32(8.0))
        log_spec = (log_spec + np.float32(4.0)) * np.float32(0.25)
        return log_spec.astype(np.float32, copy=False)[None, :, :]

    first_active = max(0, (pad + lead_zeros - n_fft) // hop + 1)
    max_first_for_reflect = max(0, (max_len - pad - 1) // hop)
    if first_active > max_first_for_reflect:
        first_active = max_first_for_reflect

    n_active = target_frames - first_active
    start_in_padded = first_active * hop
    tail_start_unpadded = start_in_padded - pad
    if tail_start_unpadded < 0:
        unpadded_tail = np.pad(audio, (lead_zeros, 0), mode="constant")
        wav_tail = np.pad(unpadded_tail, (pad, pad), mode="reflect")[start_in_padded:]
    else:
        zeros_before_audio = max(0, lead_zeros - tail_start_unpadded)
        audio_offset = max(0, tail_start_unpadded - lead_zeros)
        unpadded_tail = np.pad(audio[audio_offset:], (zeros_before_audio, 0), mode="constant")
        wav_tail = np.pad(unpadded_tail, (0, pad), mode="reflect")

    strides = (wav_tail.strides[0] * hop, wav_tail.strides[0])
    frames = np.lib.stride_tricks.as_strided(wav_tail, shape=(n_active, n_fft), strides=strides)
    mag_sq = _rfft_mag_sq(np, frames * window[None, :]).T
    mel_spec = mel_filters @ mag_sq
    active_log = np.log10(np.maximum(mel_spec, np.float32(1e-10)))
    global_max = float(active_log.max())
    floor = np.float32(global_max - 8.0)
    active_log = (np.maximum(active_log, floor) + np.float32(4.0)) * np.float32(0.25)
    silent_val = np.float32((max(-10.0, global_max - 8.0) + 4.0) * 0.25)

    out = np.empty((1, mel_filters.shape[0], target_frames), dtype=np.float32)
    if first_active > 0:
        out[0, :, :first_active] = silent_val
    out[0, :, first_active:] = active_log
    return out


def _detect_cpu_cores() -> int:
    """Detect effective CPU core budget (respecting Linux cgroup v2/v1 quotas)."""
    host = os.cpu_count() or 2
    quota_cores: Optional[int] = None
    try:
        with open("/sys/fs/cgroup/cpu.max", "r", encoding="utf-8") as f:
            parts = f.read().strip().split()
        if len(parts) == 2 and parts[0] != "max":
            q, p = int(parts[0]), int(parts[1])
            if q > 0 and p > 0:
                quota_cores = max(1, math.ceil(q / p))
    except OSError:
        pass
    if quota_cores is None:
        try:
            with open("/sys/fs/cgroup/cpu/cpu.cfs_quota_us", "r", encoding="utf-8") as fq:
                q = int(fq.read().strip())
            with open("/sys/fs/cgroup/cpu/cpu.cfs_period_us", "r", encoding="utf-8") as fp:
                p = int(fp.read().strip())
            if q > 0 and p > 0:
                quota_cores = max(1, math.ceil(q / p))
        except OSError:
            pass
    eff = min(host, quota_cores) if quota_cores is not None else host
    return max(1, min(64, eff))


def _parse_worker_count(raw: Optional[str] = None) -> int:
    """Parse INFER_WORKERS env var (default 1, minimum 1)."""
    val = (os.environ.get("INFER_WORKERS", "1") if raw is None else raw).strip()
    if not val:
        return 1
    try:
        n = int(val)
        return max(1, n)
    except ValueError:
        return 1


def _resolve_threads(env_var: str, parallel_models: int = 1, workers: int = 1) -> int:
    """Resolve ONNX intra-op thread count from env or auto-detected CPU budget."""
    raw = os.environ.get(env_var, "").strip().lower()
    if raw and raw != "auto":
        try:
            val = int(raw)
            if val > 0:
                return val
        except ValueError:
            pass
    cores = _detect_cpu_cores()
    denom = max(1, parallel_models * max(1, workers))
    return max(1, min(4, cores // denom))


def _make_ort_session_options(
    ort: Any,
    env_var: str,
    parallel_models: int = 1,
    workers: int = 1,
    default_arena: bool = False,
    arena_env_var: str = "",
) -> Any:
    """Create bounded-memory ONNX Runtime SessionOptions for CPU inference."""
    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = _resolve_threads(env_var, parallel_models=parallel_models, workers=workers)
    sess_opts.inter_op_num_threads = 1
    if hasattr(ort, "GraphOptimizationLevel"):
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    raw = os.environ.get(arena_env_var, "").strip().lower() if arena_env_var else ""
    if not raw:
        raw = os.environ.get("INFER_ORT_CPU_MEM_ARENA", "").strip().lower()
    if raw:
        sess_opts.enable_cpu_mem_arena = raw in ("1", "true", "yes", "on")
    else:
        sess_opts.enable_cpu_mem_arena = default_arena
    return sess_opts


def _parse_positive_int_env(name: str, default: int, max_val: int = 64) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        val = int(raw)
        if val > 0:
            return min(max_val, val)
    except ValueError:
        pass
    return default


class _BatchItem:
    __slots__ = ("tensor", "event", "enqueued_at", "result", "error", "batch_size", "wait_ms")

    def __init__(self, tensor: Any, enqueued_at: float) -> None:
        self.tensor = tensor
        self.event = threading.Event()
        self.enqueued_at = enqueued_at
        self.result: float = 0.0
        self.error: Optional[BaseException] = None
        self.batch_size: int = 1
        self.wait_ms: float = 0.0


class _IdleImmediateBatcher:
    """Zero-wait-when-idle dynamic micro-batcher for fixed-shape ONNX sessions.

    When the session is idle, the arriving thread executes immediately with
    batch_size=1 (0 ms artificial coalescing delay). While an execution is
    in-flight, concurrent arrivals queue up and are drained together into a
    single batched ORT call (up to max_batch) as soon as the active call finishes.
    """

    def __init__(self, run_batch_fn: Any, np_mod: Any, max_batch: int = 8) -> None:
        self._run_batch = run_batch_fn
        self._np = np_mod
        self._max_batch = max(1, int(max_batch))
        self._mu = threading.Lock()
        self._running = False
        self._pending: List[_BatchItem] = []

    def submit(self, tensor: Any) -> Tuple[float, int, float]:
        now = time.monotonic()
        item = _BatchItem(tensor, now)
        with self._mu:
            if not self._running:
                self._running = True
                batch = [item]
            else:
                self._pending.append(item)
                batch = []

        if not batch:
            item.event.wait()
            if item.error is not None:
                raise item.error
            return item.result, item.batch_size, item.wait_ms

        self._drain_loop(batch)
        if item.error is not None:
            raise item.error
        return item.result, item.batch_size, item.wait_ms

    def _drain_loop(self, initial_batch: List[_BatchItem]) -> None:
        batch = initial_batch
        while batch:
            run_start = time.monotonic()
            bsz = len(batch)
            try:
                stacked = batch[0].tensor if bsz == 1 else self._np.concatenate([it.tensor for it in batch], axis=0)
                outs = self._run_batch(stacked)
                flat = self._np.reshape(outs, (-1,))
                for idx, it in enumerate(batch):
                    it.result = float(flat[idx])
                    it.batch_size = bsz
                    it.wait_ms = max(0.0, (run_start - it.enqueued_at) * 1000.0)
                    it.event.set()
            except BaseException as exc:
                for it in batch:
                    it.error = exc
                    it.batch_size = bsz
                    it.wait_ms = max(0.0, (run_start - it.enqueued_at) * 1000.0)
                    it.event.set()
            with self._mu:
                if self._pending:
                    batch = self._pending[: self._max_batch]
                    del self._pending[: self._max_batch]
                else:
                    self._running = False
                    batch = []


class SmartTurnONNXPredictor(BasePredictor):
    """ONNX Runtime Smart Turn predictor loaded when SMART_TURN_MODEL_PATH is set.

    Automatically detects whether the ONNX checkpoint expects:
      - Smart Turn v3.x Whisper log-Mel features [B, 80, 800] (e.g. smart-turn-v3.2-cpu.onnx)
      - Legacy raw PCM waveform [B, 128000]
    """

    name = "smart-turn-onnx"
    license_note = "see model card"

    def __init__(self, model_path: str, output_logits: Optional[bool] = None, parallel_models: int = 1, workers: int = 1) -> None:
        import numpy as np  # type: ignore
        import onnxruntime as ort  # type: ignore

        self._np = np
        slots = _resolve_session_concurrency("SMART_TURN_CONCURRENCY", workers)
        self._lock: Any = threading.BoundedSemaphore(slots) if slots > 1 else threading.Lock()
        sess_opts = _make_ort_session_options(
            ort,
            "SMART_TURN_THREADS",
            parallel_models=parallel_models * slots,
            workers=workers,
            default_arena=True,
            arena_env_var="SMART_TURN_ORT_CPU_MEM_ARENA",
        )
        self._sess = ort.InferenceSession(model_path, sess_options=sess_opts, providers=["CPUExecutionProvider"])
        inp0 = self._sess.get_inputs()[0]
        self._input_name = inp0.name
        self._input_shape = list(inp0.shape)
        self._is_mel = len(self._input_shape) == 3 and (self._input_shape[1] == 80 or self._input_name == "input_features")
        self._target_frames = int(self._input_shape[2]) if (self._is_mel and isinstance(self._input_shape[2], int)) else 800
        self._mel_filters = _mel_filterbank_whisper(np) if self._is_mel else None
        self._hann_window = (
            (0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(400, dtype=np.float32) / 400)).astype(np.float32)
            if self._is_mel
            else None
        )
        batch_dim_dynamic = not isinstance(self._input_shape[0], int) or self._input_shape[0] != 1
        max_batch = _parse_positive_int_env("SMART_TURN_BATCH_MAX", 1, max_val=32)
        self._batcher: Optional[_IdleImmediateBatcher] = (
            _IdleImmediateBatcher(self._run_session_batch, np, max_batch=max_batch)
            if (batch_dim_dynamic and max_batch > 1)
            else None
        )

        if output_logits is None:
            output_logits = os.environ.get("SMART_TURN_OUTPUT_LOGITS", "0").strip() in ("1", "true", "TRUE")
        self._output_logits = output_logits
        self.version = os.path.basename(model_path)
        h = hashlib.sha256()
        with open(model_path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        self.sha256 = h.hexdigest()
        # Warm up ONNX Runtime once at startup so the first live turn does not timeout.
        try:
            self.predict(b"\x00" * (16000 * 2), "", "", "en-US")
        except Exception:
            pass

    def _run_session_batch(self, batch_tensor: Any) -> Any:
        with self._lock:
            return self._sess.run(None, {self._input_name: batch_tensor})[0]

    def predict(
        self,
        pcm16: bytes,
        agent_text: str,
        user_text: str,
        language: str,
        asr_confidence: Optional[float] = None,
        text_unfinalized: bool = False,
    ) -> Tuple[float, float, float]:
        np = self._np
        aligned = _trim_even_pcm16(pcm16)
        arr = np.frombuffer(aligned, dtype=np.int16).astype(np.float32) / 32768.0
        if self._is_mel:
            inp = _whisper_log_mel(
                np,
                arr,
                self._mel_filters,
                target_frames=self._target_frames,
                window=self._hann_window,
            )
        else:
            max_len = 16000 * 8
            if arr.size >= max_len:
                arr = arr[-max_len:]
            else:
                arr = np.pad(arr, (max_len - arr.size, 0), mode="constant")
            inp = arr.reshape(1, -1)
        if self._batcher is not None:
            raw, bsz, wait_ms = self._batcher.submit(inp)
            _record_lock_wait_ms(wait_ms)
            _record_batch_size(bsz)
        else:
            with _timed_lock(self._lock):
                outputs = self._sess.run(None, {self._input_name: inp})
            raw = float(np.squeeze(outputs[0]))
        prob = _sigmoid(raw) if self._output_logits else max(0.0, min(1.0, raw))
        return prob, prob, 0.0

    def predict_with_cached_audio(
        self,
        cached_audio_prob: float,
        agent_text: str,
        user_text: str,
        language: str,
        asr_confidence: Optional[float] = None,
        text_unfinalized: bool = False,
    ) -> Tuple[float, float, float]:
        """Reuse cached acoustic probability on text-only re-evals instead of scoring empty PCM."""
        ap = max(0.0, min(1.0, float(cached_audio_prob)))
        return ap, ap, 0.0


def _normalize_eou_text(text: str) -> str:
    """Normalize ASR text for text EOU models (strip synthetic interruption
    annotations and trailing punctuation so premature ASR periods mid-sentence
    do not look like finished turns)."""
    s = (text or "").strip().lower()
    s = re.sub(r"\[interrupted\]", " ", s)
    s = re.sub(r"[.,!?;:。，！？；：、…~～\"'()（）]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def _normalize_unified_eou_text(text: str) -> str:
    """NFKC + punctuation-stripped normalization for the compact unified encoder."""
    return _normalize_eou_text(unicodedata.normalize("NFKC", text or ""))


def _logits_to_prob(np_mod: Any, raw_logits: Any) -> float:
    """Convert scalar or 2-class ONNX logits into a probability in [0, 1]."""
    logits = np_mod.squeeze(raw_logits)
    if logits.ndim == 0:
        return _sigmoid(float(logits))
    vals = logits.astype(np_mod.float64)
    if vals.size < 2:
        return _sigmoid(float(vals.reshape(-1)[0]))
    m = float(np_mod.max(vals))
    exps = np_mod.exp(vals - m)
    probs = exps / max(float(np_mod.sum(exps)), 1e-12)
    return float(probs[1])


def _calibrate_eou_prob(raw_p: float, threshold: float, slope: float = 1.2) -> float:
    """Map raw <|im_end|> softmax probability centered at language threshold into (0, 1)."""
    th = max(1e-5, min(0.99, float(threshold)))
    p = max(1e-7, min(1.0 - 1e-7, float(raw_p)))
    return _sigmoid(slope * math.log(p / th))


def _calibrate_binary_prob(raw_p: float, threshold: float) -> float:
    """Recenter a binary classifier probability so raw_p == threshold maps to 0.5
    while preserving the full (0, 1) dynamic range via log-odds shift."""
    th = max(1e-5, min(1.0 - 1e-5, float(threshold)))
    p = max(1e-7, min(1.0 - 1e-7, float(raw_p)))
    return _sigmoid(math.log(p / (1.0 - p)) - math.log(th / (1.0 - th)))


@dataclass(frozen=True)
class EOUFusionOptions:
    """Optional ASR quality and policy parameters for hybrid EOU fusion."""

    asr_confidence: Optional[float] = None
    text_supported: bool = True
    text_unfinalized: bool = False
    trailing_ellipsis: bool = False
    base_text_weight: float = 0.45
    veto_threshold: float = 0.25


_DEFAULT_EOU_FUSION_OPTIONS = EOUFusionOptions()


def _has_trailing_ellipsis(text: str) -> bool:
    s = (text or "").strip()
    return s.endswith(("...", "…"))


def _effective_asr_confidence(asr_confidence: Optional[float], text_unfinalized: bool) -> float:
    if asr_confidence is None:
        return 0.55 if text_unfinalized else 1.0
    conf = max(0.0, min(1.0, float(asr_confidence)))
    return min(conf, 0.55) if text_unfinalized else conf


def _compute_text_weight(
    conf: float,
    text_prob: float,
    base_text_weight: float,
    text_unfinalized: bool,
    trailing_ellipsis: bool = False,
) -> float:
    base_w = max(0.0, min(1.0, float(base_text_weight)))
    w_text = min(0.20, base_w) * (conf / 0.35) if conf < 0.35 else base_w * conf
    if not text_unfinalized and not trailing_ellipsis and text_prob >= 0.90:
        if conf >= 0.60:
            return max(w_text, base_w, 0.70)
        if conf >= 0.40:
            return max(w_text, base_w)
    return w_text


def fuse_eou_probs(
    audio_prob: float,
    text_prob: float,
    has_text: bool,
    options: Optional[EOUFusionOptions] = None,
) -> float:
    """Combine acoustic and semantic EOU probabilities with language-support,
    transcript finality, and ASR-confidence weighting plus symmetric incomplete guards."""
    opts = _DEFAULT_EOU_FUSION_OPTIONS if options is None else options
    if not has_text or not opts.text_supported:
        return max(0.01, min(0.99, audio_prob))
    conf = _effective_asr_confidence(opts.asr_confidence, opts.text_unfinalized)
    w_text = _compute_text_weight(
        conf, text_prob, opts.base_text_weight, opts.text_unfinalized, opts.trailing_ellipsis
    )
    fused = w_text * text_prob + (1.0 - w_text) * audio_prob
    veto_hi = max(0.0, min(0.95, float(opts.veto_threshold)))
    veto_lo = max(0.0, min(veto_hi, 0.15))
    if (conf >= 0.50 and text_prob < veto_hi) or (conf >= 0.30 and text_prob < veto_lo):
        fused = min(fused, 0.25)
    # Symmetric acoustic-incomplete guard: when raw audio strongly indicates
    # mid-sentence prosody and streaming ASR has not finalized the utterance,
    # prevent a prematurely punctuated partial from forcing an early commit.
    if opts.text_unfinalized and audio_prob < 0.30:
        fused = min(fused, 0.45)
    return max(0.01, min(0.99, fused))


def _median_threshold(values: List[float], fallback: float = 0.011) -> float:
    """Return the median of loaded per-language thresholds, or fallback if empty."""
    cleaned = sorted(float(v) for v in values if isinstance(v, (int, float)) and math.isfinite(v) and v > 0)
    if not cleaned:
        return fallback
    mid = len(cleaned) // 2
    if len(cleaned) % 2 == 1:
        return cleaned[mid]
    return 0.5 * (cleaned[mid - 1] + cleaned[mid])


def _load_lang_thresholds(model_dir: str, fallback: float = 0.011) -> Tuple[Dict[str, float], float]:
    """Load per-language thresholds from languages.json and derive a data-driven median fallback."""
    thresholds: Dict[str, float] = {}
    lang_path = os.path.join(model_dir, "languages.json")
    if os.path.isfile(lang_path):
        with open(lang_path, "r", encoding="utf-8") as f:
            langs = json.load(f)
        for k, v in langs.items():
            if isinstance(v, dict) and isinstance(v.get("threshold"), (int, float)):
                thresholds[k.lower()] = float(v["threshold"])
    if not thresholds:
        thresholds = {"en": 0.011, "zh": 0.0066}
        return thresholds, fallback
    return thresholds, _median_threshold(list(thresholds.values()), fallback=fallback)


def _is_tokenizer_onnx_dir(path: str) -> bool:
    if not path or not os.path.isdir(path):
        return False
    if not os.path.isfile(os.path.join(path, "tokenizer.json")):
        return False
    return any(
        os.path.isfile(os.path.join(path, name))
        for name in ("model_q8.onnx", "model_quantized.onnx", "model.onnx")
    )


def _discover_model_dir(
    explicit: str,
    candidates: Tuple[str, ...],
    search_roots: Tuple[str, ...] = (),
    exclude_prefixes: Tuple[str, ...] = (),
) -> str:
    """Resolve an ONNX tokenizer model directory from env or standard local locations."""
    explicit = (explicit or "").strip()
    if explicit:
        return explicit if os.path.isdir(explicit) else ""
    for cand in candidates:
        if _is_tokenizer_onnx_dir(cand):
            return cand
    for root in search_roots:
        if not root or not os.path.isdir(root):
            continue
        for entry in sorted(os.listdir(root)):
            low = entry.lower()
            if any(low.startswith(pref) for pref in exclude_prefixes):
                continue
            sub = os.path.join(root, entry)
            if _is_tokenizer_onnx_dir(sub):
                return sub
    return ""


class TextEOUONNXPredictor(BasePredictor):
    """LiveKit Turn Detector INT8 ONNX predictor (pure onnxruntime + tokenizers)."""

    name = "livekit-turn-detector-onnx"
    license_note = "LiveKit Model License"

    def __init__(self, model_dir: str, parallel_models: int = 1, workers: int = 1) -> None:
        import numpy as np  # type: ignore
        import onnxruntime as ort  # type: ignore
        from tokenizers import Tokenizer  # type: ignore

        self._np = np
        self._lock = threading.Lock()
        model_path = ""
        for cand in ("model_q8.onnx", "model_quantized.onnx", "model.onnx"):
            p = os.path.join(model_dir, cand)
            if os.path.isfile(p):
                model_path = p
                break
        if not model_path:
            raise RuntimeError(f"No ONNX model found in TEXT_EOU_MODEL_DIR: {model_dir!r}")

        tok_path = os.path.join(model_dir, "tokenizer.json")
        if not os.path.isfile(tok_path):
            raise RuntimeError(f"tokenizer.json not found in TEXT_EOU_MODEL_DIR: {model_dir!r}")
        tok = Tokenizer.from_file(tok_path)
        self._tokenizer = tok.compile() if hasattr(tok, "compile") else tok

        self._eos_id = 151645
        cfg_path = os.path.join(model_dir, "config.json")
        if os.path.isfile(cfg_path):
            with open(cfg_path, "r", encoding="utf-8") as f:
                cfg = json.load(f)
            eos = cfg.get("eos_token_id")
            if isinstance(eos, list) and eos:
                self._eos_id = int(eos[0])
            elif isinstance(eos, int):
                self._eos_id = eos
        tok_to_id = getattr(self._tokenizer, "token_to_id", None)
        im_end_id = tok_to_id("<|im_end|>") if callable(tok_to_id) else None
        if im_end_id is not None:
            self._eos_id = int(im_end_id)

        self._lang_thresholds, self._default_threshold = _load_lang_thresholds(model_dir)
        raw_scale = os.environ.get("INFER_TEXT_EOU_THRESH_SCALE", "3.0").strip()
        try:
            scale = float(raw_scale) if raw_scale else 3.0
            self._threshold_scale = scale if (math.isfinite(scale) and scale > 0.0) else 3.0
        except ValueError:
            self._threshold_scale = 3.0
        self.languages = sorted(self._lang_thresholds.keys())

        sess_opts = _make_ort_session_options(
            ort, "TEXT_EOU_THREADS", parallel_models=parallel_models, workers=workers
        )
        self._sess = ort.InferenceSession(model_path, sess_options=sess_opts, providers=["CPUExecutionProvider"])
        self._input_names = [inp.name for inp in self._sess.get_inputs()]
        self.version = f"{os.path.basename(model_dir)}/{os.path.basename(model_path)}"
        self.sha256 = ""
        # Warm up once at startup.
        try:
            self.predict_text("Hello, how can I help?", "I want to talk about", "en-US")
        except Exception as exc:
            sys.stderr.write(f"[infer-worker] text_eou warmup failed: {exc}\n")

    def supports_language(self, language: str) -> bool:
        raw = (language or "").strip().lower()
        if not raw or raw == "multi" or "," in raw:
            return True
        base = raw.split("-")[0]
        return base in self._lang_thresholds

    def _threshold_for(self, language: str) -> float:
        base = (language or "").split("-")[0].strip().lower()
        if not base or base == "multi":
            th = self._default_threshold
        else:
            th = self._lang_thresholds.get(base, self._default_threshold)
        return max(1e-5, min(0.95, th * self._threshold_scale))

    def predict_text(self, agent_text: str, user_text: str, language: str) -> float:
        np = self._np
        u = _normalize_eou_text(user_text)
        if not u:
            return 0.5
        a = _normalize_eou_text(agent_text)[-200:]
        parts: List[str] = []
        if a:
            parts.append(f"<|im_start|>assistant\n{a}<|im_end|>\n")
        parts.append(f"<|im_start|>user\n{u}")
        prompt = "".join(parts)

        enc = self._tokenizer.encode(prompt)
        ids = enc.ids[-128:]
        if not ids:
            return 0.5
        input_ids = np.array([ids], dtype=np.int64)
        feeds: Dict[str, Any] = {"input_ids": input_ids}
        if "attention_mask" in self._input_names:
            feeds["attention_mask"] = np.ones_like(input_ids, dtype=np.int64)
        if "position_ids" in self._input_names:
            feeds["position_ids"] = np.arange(len(ids), dtype=np.int64).reshape(1, -1)

        with _timed_lock(self._lock):
            outputs = self._sess.run(None, feeds)
        out0 = outputs[0]
        if out0.ndim == 2:
            raw_p = float(out0[0, -1])
        elif out0.ndim == 3:
            logits = out0[0, -1, :].astype(np.float64)
            max_l = float(np.max(logits))
            exp_sum = float(np.sum(np.exp(logits - max_l)))
            raw_p = math.exp(float(logits[self._eos_id]) - max_l) / max(exp_sum, 1e-12)
        else:
            raw_p = float(np.squeeze(out0))
        return _calibrate_eou_prob(raw_p, self._threshold_for(language))

    def predict(
        self,
        pcm16: bytes,
        agent_text: str,
        user_text: str,
        language: str,
    ) -> Tuple[float, float, float]:
        tp = self.predict_text(agent_text, user_text, language)
        return tp, 0.0, tp


def _text_eou_on_partial() -> bool:
    """Whether HybridEOUPredictor should invoke the 0.5B Text EOU model on
    unfinalized streaming ASR partials (default False: skip Text EOU until
    ASR Final so each turn runs Text EOU at most once on CPU)."""
    return os.environ.get("INFER_TEXT_EOU_ON_PARTIAL", "0").strip().lower() in ("1", "true", "yes")


def _parse_prob_env(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        val = float(raw)
        if math.isfinite(val):
            return max(0.0, min(1.0, val))
    except ValueError:
        pass
    return default


class HybridEOUPredictor(BasePredictor):
    """Combines acoustic Smart Turn and semantic Text EOU with confidence short-circuit gating."""

    name = "voxflow-hybrid-eou"
    license_note = "BSD-2-Clause + LiveKit Model License"

    def __init__(
        self,
        audio_pred: BasePredictor,
        text_pred: TextEOUONNXPredictor,
        text_on_partial: Optional[bool] = None,
        skip_low: Optional[float] = None,
        skip_high: Optional[float] = None,
    ) -> None:
        self._audio = audio_pred
        self._text = text_pred
        is_unified = isinstance(text_pred, UnifiedSemanticONNXAdapter)
        default_skip_low = 0.0 if is_unified else 0.15
        default_veto_thresh = 0.15 if is_unified else 0.25
        self._text_on_partial = _text_eou_on_partial() if text_on_partial is None else bool(text_on_partial)
        self._skip_low = _parse_prob_env("INFER_TEXT_EOU_SKIP_LOW", default_skip_low) if skip_low is None else max(0.0, min(1.0, float(skip_low)))
        self._skip_high = _parse_prob_env("INFER_TEXT_EOU_SKIP_HIGH", 1.0) if skip_high is None else max(0.0, min(1.0, float(skip_high)))
        self._text_weight = _parse_prob_env("INFER_TEXT_EOU_WEIGHT", 0.45)
        self._veto_thresh = _parse_prob_env("INFER_TEXT_EOU_VETO_THRESH", default_veto_thresh)
        self._pool = ThreadPoolExecutor(max_workers=max(8, _detect_cpu_cores() * 2))
        self.version = f"{audio_pred.version}+{text_pred.version}"
        self.sha256 = audio_pred.sha256
        if getattr(text_pred, "languages", None):
            self.languages = list(text_pred.languages)

    def _gating_enabled(self) -> bool:
        return self._skip_low > 0.0 or self._skip_high < 1.0

    def _should_short_circuit(self, audio_prob: float, user_text: str) -> bool:
        if self._skip_low > 0.0 and audio_prob <= self._skip_low:
            return True
        if self._skip_high < 1.0 and audio_prob >= self._skip_high and not _has_trailing_digits(user_text):
            return True
        return False

    def _run_audio_timed(
        self, pcm16: bytes, agent_text: str, user_text: str, language: str, asr_confidence: Optional[float]
    ) -> Tuple[float, float, float, int, float, int]:
        t0 = time.monotonic()
        prev_bsz = getattr(_BATCH_SIZE_TLS, "size", 1)
        _BATCH_SIZE_TLS.size = 1
        try:
            (eou_p, audio_p, text_p), wait_ms = _run_tracking_lock_wait(
                lambda: self._audio.predict(pcm16, agent_text, user_text, language, asr_confidence)
            )
            bsz = getattr(_BATCH_SIZE_TLS, "size", 1)
        finally:
            _BATCH_SIZE_TLS.size = prev_bsz
        audio_ms = max(0, int((time.monotonic() - t0) * 1000 - wait_ms))
        return eou_p, audio_p, text_p, audio_ms, wait_ms, bsz

    def _run_text_timed(self, agent_text: str, user_text: str, language: str) -> Tuple[float, int, float]:
        t0 = time.monotonic()
        tp, wait_ms = _run_tracking_lock_wait(
            lambda: self._text.predict_text(agent_text, user_text, language)
        )
        return tp, max(0, int((time.monotonic() - t0) * 1000 - wait_ms)), wait_ms

    def predict_detailed(
        self,
        pcm16: bytes,
        agent_text: str,
        user_text: str,
        language: str,
        asr_confidence: Optional[float] = None,
        text_unfinalized: bool = False,
    ) -> PredictResult:
        has_text = bool((user_text or "").strip())
        text_supported = self._text.supports_language(language) if hasattr(self._text, "supports_language") else True
        skip_text = (not has_text) or (not text_supported) or (text_unfinalized and not self._text_on_partial)
        if skip_text:
            eou_p, audio_p, text_p, audio_ms, wait_ms, bsz = self._run_audio_timed(
                pcm16, agent_text, user_text, language, asr_confidence
            )
            if text_unfinalized and not self._text_on_partial:
                return PredictResult(audio_p, audio_p, 0.0, audio_infer_ms=audio_ms, lock_wait_ms=wait_ms, batch_size=bsz)
            return PredictResult(eou_p, audio_p, text_p, audio_infer_ms=audio_ms, lock_wait_ms=wait_ms, batch_size=bsz)

        # Confidence short-circuit gating: run lightweight acoustic Smart Turn first
        # and skip the 0.5B Text EOU model when audio_prob is outside the gray zone.
        if self._gating_enabled():
            _, audio_prob, _, audio_ms, audio_wait_ms, bsz = self._run_audio_timed(
                pcm16, agent_text, user_text, language, asr_confidence
            )
            if self._should_short_circuit(audio_prob, user_text):
                return PredictResult(
                    eou_prob=fuse_eou_probs(audio_prob, 0.0, False),
                    audio_prob=audio_prob,
                    text_prob=0.0,
                    audio_infer_ms=audio_ms,
                    lock_wait_ms=audio_wait_ms,
                    batch_size=bsz,
                )
            try:
                text_prob, text_ms, text_wait_ms = self._run_text_timed(agent_text, user_text, language)
            except Exception as exc:
                sys.stderr.write(f"[infer-worker] text_eou error (degrading to audio-only): {exc}\n")
                return PredictResult(
                    audio_prob, audio_prob, 0.0, audio_infer_ms=audio_ms, lock_wait_ms=audio_wait_ms, batch_size=bsz
                )
            eou_prob = fuse_eou_probs(
                audio_prob,
                text_prob,
                True,
                EOUFusionOptions(
                    asr_confidence=asr_confidence,
                    text_supported=text_supported,
                    text_unfinalized=text_unfinalized,
                    trailing_ellipsis=_has_trailing_ellipsis(user_text),
                    base_text_weight=self._text_weight,
                    veto_threshold=self._veto_thresh,
                ),
            )
            return PredictResult(
                eou_prob=eou_prob,
                audio_prob=audio_prob,
                text_prob=text_prob,
                audio_infer_ms=audio_ms,
                text_infer_ms=text_ms,
                lock_wait_ms=audio_wait_ms + text_wait_ms,
                batch_size=bsz,
            )

        fut_audio = self._pool.submit(self._run_audio_timed, pcm16, agent_text, user_text, language, asr_confidence)
        fut_text = self._pool.submit(self._run_text_timed, agent_text, user_text, language)

        _, audio_prob, _, audio_ms, audio_wait_ms, bsz = fut_audio.result()
        try:
            text_prob, text_ms, text_wait_ms = fut_text.result()
        except Exception as exc:
            sys.stderr.write(f"[infer-worker] text_eou error (degrading to audio-only): {exc}\n")
            return PredictResult(
                audio_prob, audio_prob, 0.0, audio_infer_ms=audio_ms, lock_wait_ms=audio_wait_ms, batch_size=bsz
            )
        eou_prob = fuse_eou_probs(
            audio_prob,
            text_prob,
            True,
            EOUFusionOptions(
                asr_confidence=asr_confidence,
                text_supported=text_supported,
                text_unfinalized=text_unfinalized,
                trailing_ellipsis=_has_trailing_ellipsis(user_text),
                base_text_weight=self._text_weight,
                veto_threshold=self._veto_thresh,
            ),
        )
        return PredictResult(
            eou_prob=eou_prob,
            audio_prob=audio_prob,
            text_prob=text_prob,
            audio_infer_ms=audio_ms,
            text_infer_ms=text_ms,
            lock_wait_ms=max(audio_wait_ms, text_wait_ms),
            batch_size=bsz,
        )

    def predict(
        self,
        pcm16: bytes,
        agent_text: str,
        user_text: str,
        language: str,
        asr_confidence: Optional[float] = None,
        text_unfinalized: bool = False,
    ) -> Tuple[float, float, float]:
        res = self.predict_detailed(pcm16, agent_text, user_text, language, asr_confidence, text_unfinalized)
        return res.eou_prob, res.audio_prob, res.text_prob

    def predict_with_cached_audio_detailed(
        self,
        cached_audio_prob: float,
        agent_text: str,
        user_text: str,
        language: str,
        asr_confidence: Optional[float] = None,
        text_unfinalized: bool = False,
    ) -> PredictResult:
        """Run semantic Text EOU only when cached audio_prob falls in the ambiguous gray zone."""
        ap = max(0.0, min(1.0, float(cached_audio_prob)))
        has_text = bool((user_text or "").strip())
        text_supported = self._text.supports_language(language) if hasattr(self._text, "supports_language") else True
        if (
            not has_text
            or not text_supported
            or (text_unfinalized and not self._text_on_partial)
            or self._should_short_circuit(ap, user_text)
        ):
            return PredictResult(fuse_eou_probs(ap, 0.0, False), ap, 0.0)
        try:
            text_prob, text_ms, wait_ms = self._run_text_timed(agent_text, user_text, language)
        except Exception as exc:
            sys.stderr.write(f"[infer-worker] text_eou error (degrading to audio-only): {exc}\n")
            return PredictResult(fuse_eou_probs(ap, 0.0, False), ap, 0.0)
        eou_prob = fuse_eou_probs(
            ap,
            text_prob,
            True,
            EOUFusionOptions(
                asr_confidence=asr_confidence,
                text_supported=text_supported,
                text_unfinalized=text_unfinalized,
                trailing_ellipsis=_has_trailing_ellipsis(user_text),
                base_text_weight=self._text_weight,
                veto_threshold=self._veto_thresh,
            ),
        )
        return PredictResult(eou_prob, ap, text_prob, text_infer_ms=text_ms, lock_wait_ms=wait_ms)

    def predict_with_cached_audio(
        self,
        cached_audio_prob: float,
        agent_text: str,
        user_text: str,
        language: str,
        asr_confidence: Optional[float] = None,
        text_unfinalized: bool = False,
    ) -> Tuple[float, float, float]:
        res = self.predict_with_cached_audio_detailed(
            cached_audio_prob, agent_text, user_text, language, asr_confidence, text_unfinalized
        )
        return res.eou_prob, res.audio_prob, res.text_prob


class BaseBackchannelClassifier:
    name: str = "voxflow-bc-base"
    version: str = "0.0.0"
    sha256: str = ""
    license_note: str = "Apache-2.0 (internal)"
    languages: List[str] = ["multi"]

    def classify(
        self,
        text: str,
        speech_ms: int,
        acoustic_features: List[float],
        language: str,
        agent_text: str = "",
    ) -> Tuple[bool, float, str]:
        raise NotImplementedError


def _compile_escape_phrases(phrases: Tuple[str, ...]) -> Tuple[Tuple[bool, str], ...]:
    compiled: List[Tuple[bool, str]] = []
    for phrase in phrases:
        p_compact = PUNCT_STRIP_RE.sub("", phrase)
        if not p_compact:
            continue
        if any(_is_compact_script_char(ch) for ch in p_compact):
            compiled.append((True, p_compact))
            continue
        p_norm = PUNCT_STRIP_RE.sub(" ", phrase).strip()
        if p_norm:
            compiled.append((False, f" {p_norm} "))
    return tuple(compiled)


def _classify_empty_backchannel(speech_ms: int) -> Tuple[bool, float, str]:
    if speech_ms <= 350:
        return True, 0.82, "noise"
    if speech_ms <= 550:
        return True, 0.65, "short_vocal"
    return False, 0.78, "interruption"


def _classify_brief_backchannel(raw: str, speech_ms: int) -> Tuple[bool, float, str]:
    units, compact_runes, total_runes = _measure_utterance_units(raw)
    is_brief = compact_runes <= 4 and total_runes <= 10 and (units <= 2 or (units <= 3 and speech_ms <= 400))
    if not is_brief:
        return False, 0.90, "interruption"
    if speech_ms <= 650:
        if units == 1 and speech_ms <= 450:
            conf = 0.92
        elif speech_ms > 500:
            conf = 0.80
        else:
            conf = 0.88
        return True, conf, "backchannel"
    if speech_ms <= 850:
        return True, 0.68, "backchannel"
    return False, 0.90, "interruption"


class UniversalBackchannelClassifier(BaseBackchannelClassifier):
    """Language-agnostic acoustic + Unicode structural backchannel classifier.

    Uses zero hardcoded language dictionaries; supports optional domain-specific
    escape phrases injected via INFER_ESCAPE_PHRASES.
    """

    name = "voxflow-bc-universal"
    version = "bc-universal-v2"

    def __init__(self, escape_phrases: Optional[List[str]] = None) -> None:
        raw_phrases = escape_phrases
        if raw_phrases is None:
            env_raw = os.environ.get("INFER_ESCAPE_PHRASES", "").strip()
            raw_phrases = [p.strip().lower() for p in env_raw.split(",") if p.strip()] if env_raw else []
        self._escape_phrases = tuple(p.lower() for p in raw_phrases if p)
        self._compiled_escape = _compile_escape_phrases(self._escape_phrases)

    def _matches_escape(self, raw_lower: str, compact: str) -> bool:
        if not compact or not self._compiled_escape:
            return False
        norm = PUNCT_STRIP_RE.sub(" ", raw_lower).strip()
        padded = f" {norm} "
        for is_compact, needle in self._compiled_escape:
            haystack = compact if is_compact else padded
            if needle in haystack:
                return True
        return False

    def classify(
        self,
        text: str,
        speech_ms: int,
        acoustic_features: List[float],
        language: str,
        agent_text: str = "",
    ) -> Tuple[bool, float, str]:
        raw = (text or "").strip()
        raw_lower = raw.lower()
        compact = PUNCT_STRIP_RE.sub("", raw_lower)

        if self._matches_escape(raw_lower, compact):
            return False, 0.97, "escape_keyword"
        if not compact:
            return _classify_empty_backchannel(speech_ms)
        if raw.endswith(("?", "？", "؟", "!", "！")):
            return False, 0.92, "interruption"
        return _classify_brief_backchannel(raw, speech_ms)


class ONNXBackchannelClassifier(BaseBackchannelClassifier):
    """Multilingual ONNX sequence-classification backchannel/interruption model.

    Loaded when BACKCHANNEL_MODEL_DIR contains model_q8.onnx / model.onnx and
    tokenizer.json (e.g. distilled mDeBERTa-v3-xs or MiniLM).
    """

    name = "voxflow-bc-onnx"
    license_note = "see model card"

    def __init__(self, model_dir: str, parallel_models: int = 1, workers: int = 1) -> None:
        import numpy as np  # type: ignore
        import onnxruntime as ort  # type: ignore
        from tokenizers import Tokenizer  # type: ignore

        self._np = np
        self._lock = threading.Lock()
        model_path = ""
        for cand in ("model_q8.onnx", "model_quantized.onnx", "model.onnx"):
            p = os.path.join(model_dir, cand)
            if os.path.isfile(p):
                model_path = p
                break
        if not model_path:
            raise RuntimeError(f"No ONNX model found in BACKCHANNEL_MODEL_DIR: {model_dir!r}")
        tok_path = os.path.join(model_dir, "tokenizer.json")
        if not os.path.isfile(tok_path):
            raise RuntimeError(f"tokenizer.json not found in BACKCHANNEL_MODEL_DIR: {model_dir!r}")
        tok = Tokenizer.from_file(tok_path)
        if hasattr(tok, "no_truncation"):
            tok.no_truncation()
        self._tokenizer = tok.compile() if hasattr(tok, "compile") else tok
        sess_opts = _make_ort_session_options(
            ort, "BACKCHANNEL_THREADS", parallel_models=parallel_models, workers=workers
        )
        self._sess = ort.InferenceSession(model_path, sess_options=sess_opts, providers=["CPUExecutionProvider"])
        self._input_names = [inp.name for inp in self._sess.get_inputs()]
        self.version = f"{os.path.basename(model_dir)}/{os.path.basename(model_path)}"
        self._fallback = UniversalBackchannelClassifier()

    def classify(
        self,
        text: str,
        speech_ms: int,
        acoustic_features: List[float],
        language: str,
        agent_text: str = "",
    ) -> Tuple[bool, float, str]:
        raw = (text or "").strip()
        if not raw:
            return self._fallback.classify(text, speech_ms, acoustic_features, language, agent_text)
        # Bidirectional gray-zone gating: short-circuit only explicit escape
        # phrases, active ?/! punctuation, or clearly long substantive turns.
        # Brief and mid-length utterances (both heuristic backchannels and
        # heuristic interruptions) flow to ONNX so the model can overrule either way.
        fb_is_bc, fb_conf, fb_label = self._fallback.classify(text, speech_ms, acoustic_features, language, agent_text)
        if fb_label == "escape_keyword" or raw.endswith(("?", "？", "؟", "!", "！")):
            return fb_is_bc, fb_conf, fb_label
        units, _, _ = _measure_utterance_units(raw)
        if units >= 5 or speech_ms >= 1400:
            return False, 0.92, "interruption"
        np = self._np
        a = (agent_text or "").strip()[-120:]
        ids = _encode_pair_token_ids(self._tokenizer, a, raw, max_tokens=128)
        if not ids:
            return self._fallback.classify(text, speech_ms, acoustic_features, language, agent_text)
        input_ids = np.array([ids], dtype=np.int64)
        feeds: Dict[str, Any] = {"input_ids": input_ids}
        if "attention_mask" in self._input_names:
            feeds["attention_mask"] = np.ones_like(input_ids, dtype=np.int64)
        if "token_type_ids" in self._input_names:
            feeds["token_type_ids"] = np.zeros_like(input_ids, dtype=np.int64)
        with _timed_lock(self._lock):
            logits = np.squeeze(self._sess.run(None, feeds)[0])
        if logits.ndim == 0:
            bc_prob = _sigmoid(float(logits))
        else:
            vals = logits.astype(np.float64)
            m = float(np.max(vals))
            exps = np.exp(vals - m)
            probs = exps / max(float(np.sum(exps)), 1e-12)
            bc_prob = float(probs[1]) if probs.size >= 2 else float(probs[0])
        if bc_prob >= 0.5:
            return True, bc_prob, "backchannel"
        return False, 1.0 - bc_prob, "interruption"


def _find_onnx_model_file(model_dir: str, env_name: str) -> str:
    for cand in ("model_q8.onnx", "model_quantized.onnx", "model.onnx"):
        p = os.path.join(model_dir, cand)
        if os.path.isfile(p):
            return p
    raise RuntimeError(f"No ONNX model found in {env_name}: {model_dir!r}")


def _resolve_dual_output_indices(output_names: List[str]) -> Tuple[int, int]:
    eou_idx = 0
    bc_idx = 1 if len(output_names) >= 2 else 0
    for idx, name in enumerate(output_names):
        low = name.lower()
        if "eou" in low:
            eou_idx = idx
        elif "bc" in low or "backchannel" in low:
            bc_idx = idx
    return eou_idx, bc_idx


def _encode_ids(tokenizer: Any, text: str, add_special_tokens: bool = True) -> List[int]:
    if not add_special_tokens:
        try:
            return list(tokenizer.encode(text, add_special_tokens=False).ids)
        except TypeError:
            pass
    return list(tokenizer.encode(text).ids)


def _special_token_affixes(tokenizer: Any) -> Tuple[List[int], List[int]]:
    empty_with = _encode_ids(tokenizer, "", add_special_tokens=True)
    empty_raw = _encode_ids(tokenizer, "", add_special_tokens=False)
    if len(empty_raw) == 0:
        if len(empty_with) >= 2:
            return [empty_with[0]], [empty_with[-1]]
        if len(empty_with) == 1:
            return [empty_with[0]], []
    return [], []


def _encode_pair_token_ids(
    tokenizer: Any,
    agent_text: str,
    user_text: str,
    max_tokens: int,
) -> List[int]:
    """Encode `agent [SEP] user` within `max_tokens`, preserving user tokens by
    trimming `agent_text` from its start (keeping the most recent agent tail)."""
    if max_tokens <= 0:
        return []
    pair = f"{agent_text} [SEP] {user_text}" if agent_text else user_text
    full_ids = _encode_ids(tokenizer, pair, add_special_tokens=True)
    # Use strict `<` so tokenizers with a built-in max_length == max_tokens
    # cannot silently right-truncate user_text and bypass budget trimming.
    if len(full_ids) < max_tokens:
        return full_ids

    prefix, suffix = _special_token_affixes(tokenizer)
    body_budget = max(1, max_tokens - len(prefix) - len(suffix))
    if not agent_text:
        user_ids = _encode_ids(tokenizer, user_text, add_special_tokens=False)
        return prefix + user_ids[-body_budget:] + suffix

    sep_user_ids = _encode_ids(tokenizer, f" [SEP] {user_text}", add_special_tokens=False)
    if len(sep_user_ids) >= body_budget:
        user_ids = _encode_ids(tokenizer, user_text, add_special_tokens=False)
        return prefix + user_ids[-body_budget:] + suffix

    agent_budget = body_budget - len(sep_user_ids)
    agent_ids = _encode_ids(tokenizer, agent_text, add_special_tokens=False)
    kept_agent = agent_ids[-agent_budget:] if agent_budget > 0 else []
    return prefix + kept_agent + sep_user_ids + suffix


class UnifiedSemanticONNXAdapter(BasePredictor, BaseBackchannelClassifier):
    """Phase 6 compact dual-head multilingual encoder serving both EOU and Backchannel.

    Loads a single INT8/FP32 ONNX session from UNIFIED_SEMANTIC_MODEL_DIR with two
    output heads (`eou_logits` and `bc_logits`, or positional outputs [0] and [1]).
    """

    name = "voxflow-unified-semantic-onnx"
    license_note = "see model card"
    languages: List[str] = ["multi"]

    def __init__(self, model_dir: str, parallel_models: int = 1, workers: int = 1) -> None:
        import numpy as np  # type: ignore
        import onnxruntime as ort  # type: ignore
        from tokenizers import Tokenizer  # type: ignore

        self._np = np
        slots = _resolve_semantic_concurrency(workers)
        self._lock: Any = threading.BoundedSemaphore(slots) if slots > 1 else threading.Lock()
        model_path = _find_onnx_model_file(model_dir, "UNIFIED_SEMANTIC_MODEL_DIR")
        tok_path = os.path.join(model_dir, "tokenizer.json")
        if not os.path.isfile(tok_path):
            raise RuntimeError(f"tokenizer.json not found in UNIFIED_SEMANTIC_MODEL_DIR: {model_dir!r}")
        tok = Tokenizer.from_file(tok_path)
        if hasattr(tok, "no_truncation"):
            tok.no_truncation()
        self._tokenizer = tok.compile() if hasattr(tok, "compile") else tok

        sess_opts = _make_ort_session_options(
            ort, "UNIFIED_SEMANTIC_THREADS", parallel_models=parallel_models * slots, workers=workers
        )
        self._sess = ort.InferenceSession(model_path, sess_options=sess_opts, providers=["CPUExecutionProvider"])
        self._input_names = [inp.name for inp in self._sess.get_inputs()]
        output_names = [out.name for out in self._sess.get_outputs()]
        self._eou_out_idx, self._bc_out_idx = _resolve_dual_output_indices(output_names)

        lang_path = os.path.join(model_dir, "languages.json")
        if os.path.isfile(lang_path):
            self._lang_thresholds, self._default_threshold = _load_lang_thresholds(model_dir, fallback=0.5)
            self._use_calibration = True
            self.languages = sorted(self._lang_thresholds.keys())
        else:
            self._lang_thresholds = {}
            self._default_threshold = 0.5
            self._use_calibration = False
            self.languages = ["multi"]

        self._fallback = UniversalBackchannelClassifier()
        self.version = f"{os.path.basename(model_dir)}/{os.path.basename(model_path)}"
        self.sha256 = ""
        try:
            self.predict_text("Hello, how can I help?", "I want to talk about", "en-US")
        except Exception as exc:
            sys.stderr.write(f"[infer-worker] unified_semantic warmup failed: {exc}\n")

    def supports_language(self, language: str) -> bool:
        if not self._lang_thresholds:
            return True
        raw = (language or "").strip().lower()
        if not raw or raw == "multi" or "," in raw:
            return True
        return raw.split("-")[0] in self._lang_thresholds

    def _ids_to_feeds(self, ids: List[int]) -> Optional[Dict[str, Any]]:
        if not ids:
            return None
        np = self._np
        input_ids = np.array([ids], dtype=np.int64)
        feeds: Dict[str, Any] = {"input_ids": input_ids}
        if "attention_mask" in self._input_names:
            feeds["attention_mask"] = np.ones_like(input_ids, dtype=np.int64)
        if "token_type_ids" in self._input_names:
            feeds["token_type_ids"] = np.zeros_like(input_ids, dtype=np.int64)
        if "position_ids" in self._input_names:
            feeds["position_ids"] = np.arange(len(ids), dtype=np.int64).reshape(1, -1)
        return feeds

    def _encode_feeds(self, text: str, max_tokens: int) -> Optional[Dict[str, Any]]:
        ids = _encode_pair_token_ids(self._tokenizer, "", text, max_tokens)
        return self._ids_to_feeds(ids)

    def _encode_pair_feeds(self, agent_text: str, user_text: str, max_tokens: int) -> Optional[Dict[str, Any]]:
        ids = _encode_pair_token_ids(self._tokenizer, agent_text, user_text, max_tokens)
        return self._ids_to_feeds(ids)

    def _run_dual(self, text: str, max_tokens: int, agent_text: str = "") -> Optional[Tuple[Any, Any]]:
        feeds = self._encode_pair_feeds(agent_text, text, max_tokens) if agent_text else self._encode_feeds(text, max_tokens)
        if feeds is None:
            return None
        with _timed_lock(self._lock):
            outputs = self._sess.run(None, feeds)
        return outputs[self._eou_out_idx], outputs[self._bc_out_idx]

    def predict_text(self, agent_text: str, user_text: str, language: str) -> float:
        u = _normalize_unified_eou_text(user_text)
        if not u:
            return 0.5
        a = _normalize_unified_eou_text(agent_text)[-200:]
        dual = self._run_dual(u, max_tokens=128, agent_text=a)
        if dual is None:
            return 0.5
        prob = _logits_to_prob(self._np, dual[0])
        if not self._use_calibration:
            return prob
        base = (language or "").split("-")[0].strip().lower()
        th = self._lang_thresholds.get(base, self._default_threshold) if base and base != "multi" else self._default_threshold
        return _calibrate_binary_prob(prob, th)

    def predict(
        self,
        pcm16: bytes,
        agent_text: str,
        user_text: str,
        language: str,
        asr_confidence: Optional[float] = None,
        text_unfinalized: bool = False,
    ) -> Tuple[float, float, float]:
        tp = self.predict_text(agent_text, user_text, language)
        return tp, 0.0, tp

    def classify(
        self,
        text: str,
        speech_ms: int,
        acoustic_features: List[float],
        language: str,
        agent_text: str = "",
    ) -> Tuple[bool, float, str]:
        raw = (text or "").strip()
        if not raw:
            return self._fallback.classify(text, speech_ms, acoustic_features, language, agent_text)
        fb_is_bc, fb_conf, fb_label = self._fallback.classify(text, speech_ms, acoustic_features, language, agent_text)
        if fb_label == "escape_keyword" or raw.endswith(("?", "？", "؟", "!", "！")):
            return fb_is_bc, fb_conf, fb_label
        units, _, _ = _measure_utterance_units(raw)
        if units >= 5 or speech_ms >= 1400:
            return False, 0.92, "interruption"
        a = (agent_text or "").strip()[-120:]
        dual = self._run_dual(raw, max_tokens=64, agent_text=a)
        if dual is None:
            return fb_is_bc, fb_conf, fb_label
        bc_prob = _logits_to_prob(self._np, dual[1])
        if bc_prob >= 0.5:
            return True, bc_prob, "backchannel"
        return False, 1.0 - bc_prob, "interruption"


HeuristicBackchannelClassifier = UniversalBackchannelClassifier


def _is_disabled_env(val: str) -> bool:
    return val.strip().lower() in ("off", "none", "false", "disabled", "0")


def _discover_unified_model_dir(backend: str) -> str:
    explicit = os.environ.get("UNIFIED_SEMANTIC_MODEL_DIR", "").strip()
    if _is_disabled_env(explicit):
        return ""
    if explicit:
        return explicit if os.path.isdir(explicit) else ""
    if backend in ("auto", "smart_turn_onnx"):
        return _discover_model_dir(
            "",
            candidates=("/models/unified-semantic", "models/unified-semantic"),
        )
    return ""


def _build_audio_predictor(backend: str, parallel_models: int, workers: int) -> BasePredictor:
    model_path = os.environ.get("SMART_TURN_MODEL_PATH", "").strip()
    if backend == "smart_turn_onnx" or (backend == "auto" and model_path and os.path.isfile(model_path)):
        if not model_path or not os.path.isfile(model_path):
            raise RuntimeError(f"SMART_TURN_MODEL_PATH not found: {model_path!r}")
        return SmartTurnONNXPredictor(model_path, parallel_models=parallel_models, workers=workers)
    return HeuristicPredictor()


def build_predictor(workers: int = 1) -> BasePredictor:
    backend = os.environ.get("INFER_BACKEND", "heuristic").strip().lower()
    unified_dir = _discover_unified_model_dir(backend)
    if unified_dir:
        audio_pred = _build_audio_predictor(backend, parallel_models=2, workers=workers)
        unified = UnifiedSemanticONNXAdapter(unified_dir, parallel_models=2, workers=workers)
        return HybridEOUPredictor(audio_pred, unified)  # type: ignore[arg-type]

    explicit_text_dir = os.environ.get("TEXT_EOU_MODEL_DIR", "").strip()
    if _is_disabled_env(explicit_text_dir):
        text_dir = ""
    elif explicit_text_dir:
        text_dir = explicit_text_dir if os.path.isdir(explicit_text_dir) else ""
    elif backend in ("auto", "smart_turn_onnx"):
        text_dir = _discover_model_dir(
            "",
            candidates=("/models/turn-detector-v0.4.1-intl", "models/turn-detector-v0.4.1-intl"),
            search_roots=("/models", "models"),
            exclude_prefixes=("backchannel", "unified"),
        )
        if not text_dir:
            sys.stderr.write(
                "[infer-worker] text EOU model not found under /models or models/; "
                "running audio-only EOU (run ./scripts/fetch_models.sh --text-eou-intl to enable hybrid text+audio EOU)\n"
            )
    else:
        text_dir = ""
    has_text_model = bool(text_dir and os.path.isdir(text_dir))
    parallel_models = 2 if has_text_model else 1
    audio_pred = _build_audio_predictor(backend, parallel_models=parallel_models, workers=workers)
    if has_text_model:
        text_pred = TextEOUONNXPredictor(text_dir, parallel_models=parallel_models, workers=workers)
        return HybridEOUPredictor(audio_pred, text_pred)
    return audio_pred


def build_backchannel_classifier(workers: int = 1) -> BaseBackchannelClassifier:
    bc_dir = _discover_model_dir(
        os.environ.get("BACKCHANNEL_MODEL_DIR", ""),
        candidates=("/models/backchannel", "models/backchannel"),
    )
    if bc_dir and os.path.isdir(bc_dir):
        return ONNXBackchannelClassifier(bc_dir, workers=workers)
    return UniversalBackchannelClassifier()


def _resolve_session_concurrency(env_var: str, workers: int) -> int:
    """Concurrent ORT InferenceSession.run() slots inside one worker process.

    Allows a single process to share one copy of model weights and tokenizers
    across CPU cores instead of multiplying process memory linearly.
    """
    raw = os.environ.get(env_var, "").strip().lower()
    if raw and raw != "auto":
        try:
            val = int(raw)
            if val > 0:
                return min(16, val)
        except ValueError:
            pass
    if workers > 1:
        return 1
    return max(1, min(4, _detect_cpu_cores() // 2))


def _resolve_semantic_concurrency(workers: int) -> int:
    return _resolve_session_concurrency("UNIFIED_SEMANTIC_CONCURRENCY", workers)


def _resolve_infer_role() -> str:
    role = os.environ.get("INFER_ROLE", "all").strip().lower()
    if role in ("eou", "bc", "all"):
        return role
    return "all"


def build_worker_models(workers: int = 1) -> Tuple[BasePredictor, BaseBackchannelClassifier]:
    """Build predictor and backchannel classifier, honoring INFER_ROLE (all|eou|bc)
    and sharing one UnifiedSemanticONNXAdapter session when active."""
    role = _resolve_infer_role()
    backend = os.environ.get("INFER_BACKEND", "heuristic").strip().lower()
    unified_dir = _discover_unified_model_dir(backend)

    if role == "bc":
        explicit_bc = os.environ.get("BACKCHANNEL_MODEL_DIR", "").strip()
        if explicit_bc and not _is_disabled_env(explicit_bc) and os.path.isdir(explicit_bc):
            return HeuristicPredictor(), ONNXBackchannelClassifier(explicit_bc, workers=workers)
        if unified_dir:
            return HeuristicPredictor(), UnifiedSemanticONNXAdapter(unified_dir, parallel_models=1, workers=workers)
        return HeuristicPredictor(), build_backchannel_classifier(workers=workers)

    if unified_dir:
        audio_pred = _build_audio_predictor(backend, parallel_models=2, workers=workers)
        unified = UnifiedSemanticONNXAdapter(unified_dir, parallel_models=2, workers=workers)
        predictor: BasePredictor = HybridEOUPredictor(audio_pred, unified)  # type: ignore[arg-type]
        if role == "eou":
            return predictor, unified
        explicit_bc = os.environ.get("BACKCHANNEL_MODEL_DIR", "").strip()
        if explicit_bc and not _is_disabled_env(explicit_bc) and os.path.isdir(explicit_bc):
            return predictor, ONNXBackchannelClassifier(explicit_bc, workers=workers)
        return predictor, unified
    if role == "eou":
        return build_predictor(workers=workers), UniversalBackchannelClassifier()
    return build_predictor(workers=workers), build_backchannel_classifier(workers=workers)


PROM_CONTENT_TYPE = "text/plain; version=0.0.4; charset=utf-8"
DEFAULT_LATENCY_BUCKETS_MS: Tuple[float, ...] = (
    1.0,
    2.0,
    5.0,
    10.0,
    20.0,
    50.0,
    100.0,
    200.0,
    500.0,
    1000.0,
    2000.0,
    5000.0,
)


def _escape_prom_label(value: str) -> str:
    return value.replace("\\", "\\\\").replace("\n", "\\n").replace('"', '\\"')


def _format_prom_float(value: float) -> str:
    if value == int(value):
        return str(int(value))
    return f"{value:g}"


class _LabeledHistogram:
    """Thread-safe Prometheus histogram keyed by a single label value (endpoint)."""

    def __init__(self, buckets: Tuple[float, ...] = DEFAULT_LATENCY_BUCKETS_MS) -> None:
        self._bounds = tuple(sorted(set(float(b) for b in buckets)))
        self._counts: Dict[str, List[int]] = {}
        self._totals: Dict[str, int] = {}
        self._sums: Dict[str, float] = {}

    def observe(self, label: str, value: float) -> None:
        if not math.isfinite(value) or value < 0:
            value = 0.0
        buckets = self._counts.get(label)
        if buckets is None:
            buckets = [0] * len(self._bounds)
            self._counts[label] = buckets
            self._totals[label] = 0
            self._sums[label] = 0.0
        for i, bound in enumerate(self._bounds):
            if value <= bound:
                buckets[i] += 1
        self._totals[label] += 1
        self._sums[label] += value

    def render(self, name: str, help_text: str, label_name: str = "endpoint") -> List[str]:
        lines = [
            f"# HELP {name} {help_text}",
            f"# TYPE {name} histogram",
        ]
        for label in sorted(self._totals.keys()):
            esc = _escape_prom_label(label)
            buckets = self._counts[label]
            for bound, count in zip(self._bounds, buckets):
                lines.append(
                    f'{name}_bucket{{{label_name}="{esc}",le="{_format_prom_float(bound)}"}} {count}'
                )
            lines.append(f'{name}_bucket{{{label_name}="{esc}",le="+Inf"}} {self._totals[label]}')
            lines.append(f'{name}_sum{{{label_name}="{esc}"}} {_format_prom_float(self._sums[label])}')
            lines.append(f'{name}_count{{{label_name}="{esc}"}} {self._totals[label]}')
        return lines


class MetricsCollector:
    """Thread-safe Prometheus text-format metrics collector for inference-worker."""

    def __init__(self, buckets_ms: Tuple[float, ...] = DEFAULT_LATENCY_BUCKETS_MS) -> None:
        self._lock = threading.Lock()
        self._requests_total: Dict[Tuple[str, str], int] = {}
        self._infer_duration_ms = _LabeledHistogram(buckets_ms)
        self._queue_wait_ms = _LabeledHistogram(buckets_ms)
        self._inflight: int = 0

    def inc_inflight(self) -> None:
        with self._lock:
            self._inflight += 1

    def dec_inflight(self) -> None:
        with self._lock:
            self._inflight = max(0, self._inflight - 1)

    def record_request(self, endpoint: str, status: int) -> None:
        key = (endpoint, str(status))
        with self._lock:
            self._requests_total[key] = self._requests_total.get(key, 0) + 1

    def observe_inference(self, endpoint: str, duration_ms: float, queue_wait_ms: float = 0.0) -> None:
        with self._lock:
            self._infer_duration_ms.observe(endpoint, duration_ms)
            self._queue_wait_ms.observe(endpoint, queue_wait_ms)

    def render_prometheus(self) -> str:
        with self._lock:
            lines: List[str] = [
                "# HELP voxflow_infer_inflight_requests Current number of active in-flight inference requests.",
                "# TYPE voxflow_infer_inflight_requests gauge",
                f"voxflow_infer_inflight_requests {self._inflight}",
                "# HELP voxflow_infer_requests_total Total HTTP requests handled by endpoint and status code.",
                "# TYPE voxflow_infer_requests_total counter",
            ]
            for (endpoint, status), count in sorted(self._requests_total.items()):
                ep = _escape_prom_label(endpoint)
                st = _escape_prom_label(status)
                lines.append(f'voxflow_infer_requests_total{{endpoint="{ep}",status="{st}"}} {count}')

            lines.extend(
                self._infer_duration_ms.render(
                    "voxflow_infer_duration_ms",
                    "Inference execution duration in milliseconds.",
                )
            )
            lines.extend(
                self._queue_wait_ms.render(
                    "voxflow_infer_queue_wait_ms",
                    "Request queue wait time before inference execution in milliseconds.",
                )
            )
            return "\n".join(lines) + "\n"


class WorkerState:
    def __init__(
        self,
        predictor: BasePredictor,
        bc_classifier: Optional[BaseBackchannelClassifier] = None,
        metrics: Optional[MetricsCollector] = None,
    ) -> None:
        self.predictor = predictor
        self.bc_classifier = bc_classifier or HeuristicBackchannelClassifier()
        self.metrics = metrics or MetricsCollector()
        self.cpu_cores = _detect_cpu_cores()
        self.warmup_ms = 0
        try:
            t0 = time.monotonic()
            self.predictor.predict(b"\x00" * (16000 * 2 * 4), "Hello, how can I help?", "Hello, nice to meet you.", "en-US")
            self.warmup_ms = max(1, int((time.monotonic() - t0) * 1000))
        except Exception as exc:
            sys.stderr.write(f"[infer-worker] warmup failed: {exc}\n")
            self.warmup_ms = 0


class Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    state: WorkerState  # attached on subclass

    def log_message(self, fmt: str, *args: Any) -> None:
        if os.environ.get("INFER_LOG_REQUESTS", "0") == "1":
            sys.stderr.write(f"[infer-worker] {fmt % args}\n")

    def _send_json(
        self,
        status: int,
        payload: Dict[str, Any],
        endpoint: Optional[str] = None,
        close_connection: bool = False,
    ) -> None:
        self.state.metrics.record_request(endpoint or self.path, status)
        if close_connection:
            self.close_connection = True
        body = json.dumps(payload).encode("utf-8")
        try:
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            if close_connection:
                self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            # Client timed out and closed the socket before the response finished.
            return

    def _send_text(self, status: int, text: str, content_type: str = PROM_CONTENT_TYPE, endpoint: Optional[str] = None) -> None:
        self.state.metrics.record_request(endpoint or self.path, status)
        body = text.encode("utf-8")
        try:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            return

    def do_GET(self) -> None:
        if self.path == "/metrics":
            self._send_text(200, self.state.metrics.render_prometheus(), PROM_CONTENT_TYPE, endpoint="/metrics")
            return
        if self.path == "/healthz":
            self._send_json(
                200,
                {
                    "ok": True,
                    "detail": f"ready ({self.state.predictor.name})",
                    "warmup_ms": self.state.warmup_ms,
                    "cpu_cores": self.state.cpu_cores,
                },
            )
            return
        if self.path == "/v1/list_models":
            p = self.state.predictor
            bc = self.state.bc_classifier
            self._send_json(
                200,
                {
                    "models": [
                        {
                            "name": p.name,
                            "version": p.version,
                            "sha256": p.sha256,
                            "license_note": p.license_note,
                            "languages": p.languages,
                        },
                        {
                            "name": bc.name,
                            "version": bc.version,
                            "sha256": bc.sha256,
                            "license_note": bc.license_note,
                            "languages": bc.languages,
                        },
                    ]
                },
            )
            return
        self._send_json(404, {"error": "not found"})

    def do_POST(self) -> None:
        if self.path not in ("/v1/predict_turn", "/v1/predict_turn_bin", "/v1/classify_backchannel"):
            self._send_json(404, {"error": "not found"}, close_connection=True)
            return
        endpoint = self.path
        self.state.metrics.inc_inflight()
        try:
            self._handle_inference_post(endpoint)
        finally:
            self.state.metrics.dec_inflight()

    def _handle_inference_post(self, endpoint: str) -> None:
        t_recv = time.monotonic()
        if self.headers.get("Transfer-Encoding"):
            self._send_json(400, {"error": "transfer-encoding is not supported"}, endpoint=endpoint, close_connection=True)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError as exc:
            self._send_json(400, {"error": f"invalid content-length: {exc}"}, endpoint=endpoint, close_connection=True)
            return
        if length < 0:
            self._send_json(400, {"error": "negative content-length"}, endpoint=endpoint, close_connection=True)
            return
        if length > MAX_BODY_BYTES:
            self._send_json(413, {"error": f"request body exceeds {MAX_BODY_BYTES} bytes"}, endpoint=endpoint, close_connection=True)
            return
        try:
            raw = self.rfile.read(length)
        except Exception as exc:
            self._send_json(400, {"error": f"read request failed: {exc}"}, endpoint=endpoint, close_connection=True)
            return
        if len(raw) < length:
            self._send_json(400, {"error": "incomplete request body"}, endpoint=endpoint, close_connection=True)
            return

        pcm = b""
        if endpoint == "/v1/predict_turn_bin":
            # Binary framing: [4-byte big-endian uint32 header_len][UTF-8 JSON header][raw PCM16 LE bytes]
            if len(raw) < 4:
                self._send_json(400, {"error": "binary frame too short"}, endpoint=endpoint)
                return
            hdr_len = struct.unpack(">I", raw[:4])[0]
            if 4 + hdr_len > len(raw):
                self._send_json(400, {"error": "invalid binary header length"}, endpoint=endpoint)
                return
            try:
                req = json.loads(raw[4 : 4 + hdr_len].decode("utf-8"))
            except Exception as exc:
                self._send_json(400, {"error": f"bad binary header json: {exc}"}, endpoint=endpoint)
                return
            pcm = raw[4 + hdr_len :]
        else:
            try:
                req = json.loads(raw.decode("utf-8"))
            except Exception as exc:
                self._send_json(400, {"error": f"bad request: {exc}"}, endpoint=endpoint)
                return

        if endpoint == "/v1/classify_backchannel":
            text = req.get("text") or ""
            agent_text = req.get("agent_text") or ""
            speech_ms = int(req.get("speech_ms") or 0)
            features = req.get("acoustic_features") or []
            language = req.get("language") or ""
            t_start = time.monotonic()
            try:
                (is_bc, conf, label), lock_wait_ms = _run_tracking_lock_wait(
                    lambda: self.state.bc_classifier.classify(
                        text, speech_ms, features, language, agent_text
                    )
                )
            except Exception as exc:
                self._send_json(500, {"error": f"backchannel classification failed: {exc}"}, endpoint=endpoint)
                return
            queue_wait_ms = (t_start - t_recv) * 1000.0 + lock_wait_ms
            duration_ms = max(0.0, (time.monotonic() - t_start) * 1000.0 - lock_wait_ms)
            infer_ms = int(duration_ms)
            self.state.metrics.observe_inference(endpoint, duration_ms, queue_wait_ms)
            self._send_json(
                200,
                {
                    "is_backchannel": bool(is_bc),
                    "confidence": round(float(conf), 4),
                    "intent_label": label,
                    "model_version": self.state.bc_classifier.version,
                    "infer_ms": infer_ms,
                },
                endpoint=endpoint,
            )
            return

        if endpoint == "/v1/predict_turn":
            pcm_b64 = req.get("pcm16_16k") or ""
            try:
                pcm = base64.b64decode(pcm_b64) if pcm_b64 else b""
            except Exception as exc:
                self._send_json(400, {"error": f"bad pcm16_16k base64: {exc}"}, endpoint=endpoint)
                return

        agent_text = req.get("agent_text") or ""
        user_text = req.get("user_text") or ""
        language = req.get("language") or ""
        raw_conf = req.get("asr_confidence")
        asr_confidence: Optional[float] = None
        if isinstance(raw_conf, (int, float)) and math.isfinite(raw_conf) and raw_conf > 0:
            asr_confidence = max(0.0, min(1.0, float(raw_conf)))
        text_unfinalized = bool(req.get("text_unfinalized"))
        raw_cached_audio = req.get("cached_audio_prob")
        cached_audio_prob: Optional[float] = None
        if isinstance(raw_cached_audio, (int, float)) and math.isfinite(raw_cached_audio):
            cached_audio_prob = max(0.0, min(1.0, float(raw_cached_audio)))

        t_start = time.monotonic()
        audio_infer_ms = 0
        text_infer_ms = 0
        lock_wait_ms = 0.0
        batch_size = 1
        prev_bsz = getattr(_BATCH_SIZE_TLS, "size", 1)
        _BATCH_SIZE_TLS.size = 1
        try:
            if cached_audio_prob is not None and hasattr(self.state.predictor, "predict_with_cached_audio_detailed"):
                res = self.state.predictor.predict_with_cached_audio_detailed(
                    cached_audio_prob, agent_text, user_text, language, asr_confidence, text_unfinalized
                )
                eou_prob, audio_prob, text_prob = res.eou_prob, res.audio_prob, res.text_prob
                audio_infer_ms, text_infer_ms, lock_wait_ms = res.audio_infer_ms, res.text_infer_ms, res.lock_wait_ms
                batch_size = res.batch_size
            elif cached_audio_prob is not None and hasattr(self.state.predictor, "predict_with_cached_audio"):
                (eou_prob, audio_prob, text_prob), lock_wait_ms = _run_tracking_lock_wait(
                    lambda: self.state.predictor.predict_with_cached_audio(
                        cached_audio_prob, agent_text, user_text, language, asr_confidence, text_unfinalized
                    )
                )
            elif isinstance(self.state.predictor, HybridEOUPredictor):
                res = self.state.predictor.predict_detailed(
                    pcm, agent_text, user_text, language, asr_confidence, text_unfinalized
                )
                eou_prob, audio_prob, text_prob = res.eou_prob, res.audio_prob, res.text_prob
                audio_infer_ms, text_infer_ms, lock_wait_ms = res.audio_infer_ms, res.text_infer_ms, res.lock_wait_ms
                batch_size = res.batch_size
            else:
                (eou_prob, audio_prob, text_prob), lock_wait_ms = _run_tracking_lock_wait(
                    lambda: self.state.predictor.predict(
                        pcm, agent_text, user_text, language, asr_confidence
                    )
                )
                batch_size = getattr(_BATCH_SIZE_TLS, "size", 1)
        except Exception as exc:
            self._send_json(500, {"error": f"inference failed: {exc}"}, endpoint=endpoint)
            return
        finally:
            _BATCH_SIZE_TLS.size = prev_bsz
        queue_wait_ms = (t_start - t_recv) * 1000.0 + lock_wait_ms
        queue_ms = int(queue_wait_ms)
        duration_ms = max(0.0, (time.monotonic() - t_start) * 1000.0 - lock_wait_ms)
        infer_ms = int(duration_ms)

        self.state.metrics.observe_inference(endpoint, duration_ms, queue_wait_ms)
        resp: Dict[str, Any] = {
            "eou_prob": round(eou_prob, 4),
            "audio_prob": round(audio_prob, 4),
            "text_prob": round(text_prob, 4),
            "model_version": self.state.predictor.version,
            "infer_ms": infer_ms,
            "queue_ms": queue_ms,
            "batch_size": batch_size,
        }
        if audio_infer_ms > 0:
            resp["audio_infer_ms"] = audio_infer_ms
        if text_infer_ms > 0:
            resp["text_infer_ms"] = text_infer_ms
        self._send_json(200, resp, endpoint=endpoint)


class ThreadingUnixHTTPServer(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True
    allow_reuse_address = True


class ThreadingTCPHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


class ReusePortTCPHTTPServer(ThreadingTCPHTTPServer):
    """TCP HTTP server with SO_REUSEPORT enabled for multi-process worker scaling."""

    def server_bind(self) -> None:
        self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        if hasattr(socket, "SO_REUSEPORT"):
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEPORT, 1)
        super().server_bind()


def _resolve_http_idle_timeout() -> float:
    raw = os.environ.get("INFER_HTTP_IDLE_TIMEOUT_S", "60").strip()
    try:
        val = float(raw)
        if math.isfinite(val) and val > 0:
            return val
    except ValueError:
        sys.stderr.write(f"[infer-worker] invalid INFER_HTTP_IDLE_TIMEOUT_S={raw!r}, using 60s\n")
    return 60.0


def make_handler(state: WorkerState):
    class BoundHandler(Handler):
        pass

    BoundHandler.state = state
    BoundHandler.timeout = _resolve_http_idle_timeout()
    return BoundHandler


def _bind_http_server(tcp_addr: str, sock_path: str, handler_cls: Any, reuse_port: bool) -> Any:
    if tcp_addr:
        host, port_s = tcp_addr.rsplit(":", 1)
        server_cls = ReusePortTCPHTTPServer if reuse_port else ThreadingTCPHTTPServer
        return server_cls((host, int(port_s)), handler_cls)
    parent = os.path.dirname(sock_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    if os.path.exists(sock_path):
        os.unlink(sock_path)
    srv = ThreadingUnixHTTPServer(sock_path, handler_cls)
    os.chmod(sock_path, _resolve_socket_mode())
    return srv


def _serve_single_process(
    tcp_addr: str,
    sock_path: str,
    reuse_port: bool = False,
    worker_id: int = 0,
    total_workers: int = 1,
) -> int:
    predictor, bc_classifier = build_worker_models(workers=total_workers)
    state = WorkerState(predictor, bc_classifier)
    handler_cls = make_handler(state)
    tag = f"[infer-worker:{worker_id}]" if total_workers > 1 else "[infer-worker]"
    role = _resolve_infer_role()

    srv = _bind_http_server(tcp_addr, sock_path, handler_cls, reuse_port)
    endpoint_label = f"tcp://{tcp_addr}" if tcp_addr else f"unix://{sock_path}"
    sys.stderr.write(
        f"{tag} listening on {endpoint_label} role={role} backend={predictor.name} "
        f"version={predictor.version} cpu_cores={state.cpu_cores} warmup_ms={state.warmup_ms}\n"
    )

    bc_srv: Optional[Any] = None
    bc_tcp = os.environ.get("INFER_BC_TCP_ADDR", "").strip()
    bc_sock = os.environ.get("INFER_BC_SOCKET", "").strip()
    if (bc_tcp or bc_sock) and total_workers == 1:
        bc_srv = _bind_http_server(bc_tcp, bc_sock, handler_cls, reuse_port)
        bc_label = f"tcp://{bc_tcp}" if bc_tcp else f"unix://{bc_sock}"
        sys.stderr.write(f"{tag} dedicated backchannel listener on {bc_label}\n")
        threading.Thread(target=bc_srv.serve_forever, daemon=True).start()

    def shutdown_handler(_signum, _frame):
        threading.Thread(target=srv.shutdown, daemon=True).start()
        if bc_srv is not None:
            threading.Thread(target=bc_srv.shutdown, daemon=True).start()

    signal.signal(signal.SIGINT, shutdown_handler)
    signal.signal(signal.SIGTERM, shutdown_handler)
    try:
        srv.serve_forever()
    finally:
        srv.server_close()
        if bc_srv is not None:
            bc_srv.server_close()
            if not bc_tcp and bc_sock and os.path.exists(bc_sock):
                try:
                    os.unlink(bc_sock)
                except OSError:
                    pass
        if not tcp_addr and os.path.exists(sock_path):
            try:
                os.unlink(sock_path)
            except OSError:
                pass
    return 0


def _worker_entrypoint(
    tcp_addr: str,
    sock_path: str,
    reuse_port: bool,
    worker_id: int,
    total_workers: int,
) -> None:
    raise SystemExit(
        _serve_single_process(
            tcp_addr=tcp_addr,
            sock_path=sock_path,
            reuse_port=reuse_port,
            worker_id=worker_id,
            total_workers=total_workers,
        )
    )


def _splice_sockets(client_sock: socket.socket, backend_sock: socket.socket) -> None:
    """Bidirectionally proxy bytes between two connected sockets until EOF."""
    sel = selectors.DefaultSelector()
    try:
        sel.register(client_sock, selectors.EVENT_READ, backend_sock)
        sel.register(backend_sock, selectors.EVENT_READ, client_sock)
        active = {client_sock, backend_sock}
        while len(active) == 2:
            events = sel.select(timeout=5.0)
            for key, _ in events:
                src: socket.socket = key.fileobj  # type: ignore[assignment]
                dst: socket.socket = key.data
                try:
                    data = src.recv(65536)
                except OSError:
                    data = b""
                if not data:
                    try:
                        dst.shutdown(socket.SHUT_WR)
                    except OSError:
                        pass
                    sel.unregister(src)
                    active.discard(src)
                    if src is backend_sock:
                        return
                    continue
                try:
                    dst.sendall(data)
                except OSError:
                    return
    finally:
        sel.close()


class UDSPoolProxyServer(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    """Parent-managed UDS load balancer forwarding connections round-robin to worker sockets."""

    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, server_address: str, worker_sockets: List[str]) -> None:
        self.worker_sockets = list(worker_sockets)
        self._rr_lock = threading.Lock()
        self._rr_idx = 0
        super().__init__(server_address, _UDSProxyRequestHandler)

    def next_worker_socket(self) -> str:
        with self._rr_lock:
            target = self.worker_sockets[self._rr_idx % len(self.worker_sockets)]
            self._rr_idx += 1
            return target


class _UDSProxyRequestHandler(socketserver.BaseRequestHandler):
    def handle(self) -> None:
        srv: UDSPoolProxyServer = self.server  # type: ignore[assignment]
        client_sock: socket.socket = self.request
        backend_sock: Optional[socket.socket] = None
        for _ in range(len(srv.worker_sockets)):
            target = srv.next_worker_socket()
            cand = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            try:
                cand.connect(target)
                backend_sock = cand
                break
            except OSError:
                cand.close()
        if backend_sock is None:
            return
        try:
            _splice_sockets(client_sock, backend_sock)
        finally:
            backend_sock.close()


def _resolve_socket_mode() -> int:
    raw = os.environ.get("INFER_SOCKET_MODE", "0660").strip()
    try:
        mode = int(raw, 8)
        if 0 <= mode <= 0o777:
            return mode
        sys.stderr.write(f"[infer-worker] invalid INFER_SOCKET_MODE={raw!r}, using 0660\n")
    except ValueError:
        sys.stderr.write(f"[infer-worker] invalid INFER_SOCKET_MODE={raw!r}, using 0660\n")
    return 0o660


def _wait_for_uds_sockets(paths: List[str], timeout_s: float = 30.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        ready = 0
        for p in paths:
            if not os.path.exists(p):
                continue
            s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            try:
                s.connect(p)
                ready += 1
            except OSError:
                pass
            finally:
                s.close()
        if ready == len(paths):
            return True
        time.sleep(0.05)
    return False


def _stop_processes(procs: List[multiprocessing.Process], timeout_s: float = 5.0) -> None:
    for p in procs:
        if p.is_alive():
            p.terminate()
    deadline = time.monotonic() + timeout_s
    for p in procs:
        remaining = max(0.05, deadline - time.monotonic())
        p.join(timeout=remaining)
        if p.is_alive():
            p.kill()
            p.join(timeout=1.0)


def _serve_multi_process(tcp_addr: str, sock_path: str, workers: int) -> int:
    ctx = multiprocessing.get_context("spawn")
    procs: List[multiprocessing.Process] = []
    worker_sockets: List[str] = []
    proxy: Optional[UDSPoolProxyServer] = None

    if tcp_addr:
        for wid in range(workers):
            p = ctx.Process(
                target=_worker_entrypoint,
                args=(tcp_addr, "", True, wid, workers),
                daemon=False,
            )
            p.start()
            procs.append(p)
        sys.stderr.write(f"[infer-worker] spawned {workers} SO_REUSEPORT TCP workers on tcp://{tcp_addr}\n")
    else:
        parent = os.path.dirname(sock_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        for wid in range(workers):
            wsock = f"{sock_path}.w{wid}"
            if os.path.exists(wsock):
                os.unlink(wsock)
            worker_sockets.append(wsock)
            p = ctx.Process(
                target=_worker_entrypoint,
                args=("", wsock, False, wid, workers),
                daemon=False,
            )
            p.start()
            procs.append(p)
        if not _wait_for_uds_sockets(worker_sockets, timeout_s=30.0):
            _stop_processes(procs)
            raise RuntimeError("timed out waiting for UDS worker pool to start")
        if os.path.exists(sock_path):
            os.unlink(sock_path)
        proxy = UDSPoolProxyServer(sock_path, worker_sockets)
        os.chmod(sock_path, _resolve_socket_mode())
        sys.stderr.write(
            f"[infer-worker] UDS pool listening on unix://{sock_path} across {workers} workers\n"
        )

    stop_event = threading.Event()

    def shutdown_handler(_signum, _frame):
        stop_event.set()
        if proxy is not None:
            threading.Thread(target=proxy.shutdown, daemon=True).start()

    signal.signal(signal.SIGINT, shutdown_handler)
    signal.signal(signal.SIGTERM, shutdown_handler)
    try:
        if proxy is not None:
            proxy.serve_forever()
        else:
            while not stop_event.is_set() and any(p.is_alive() for p in procs):
                stop_event.wait(timeout=0.25)
    finally:
        if proxy is not None:
            proxy.server_close()
        _stop_processes(procs)
        if not tcp_addr:
            for p in [sock_path] + worker_sockets:
                if os.path.exists(p):
                    try:
                        os.unlink(p)
                    except OSError:
                        pass
    return 0


def main() -> int:
    tcp_addr = os.environ.get("INFER_TCP_ADDR", "").strip()
    sock_path = os.environ.get("INFER_SOCKET", "/run/voice/infer.sock").strip()
    workers = _parse_worker_count()
    if workers <= 1:
        return _serve_single_process(tcp_addr=tcp_addr, sock_path=sock_path, reuse_port=False, worker_id=0, total_workers=1)
    return _serve_multi_process(tcp_addr=tcp_addr, sock_path=sock_path, workers=workers)


if __name__ == "__main__":
    raise SystemExit(main())
