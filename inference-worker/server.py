#!/usr/bin/env python3
"""voxflow Phase 1 Inference Worker (proto/inference.proto contract).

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
from typing import Any, Dict, List, Optional, Tuple


HESITATION_ZH = ("嗯", "呃", "额", "那个", "就是", "然后", "这个", "就是说", "等等", "我想想")
HESITATION_EN = ("um", "uh", "uhh", "umm", "hmm", "erm", "well", "so", "like", "wait", "actually", "and", "but", "or")
TERMINAL_ZH = ("再见", "拜拜", "谢谢", "好的", "明白了", "没问题", "知道了", "就这样")
TERMINAL_EN = ("bye", "goodbye", "thanks", "thank you", "that's all", "got it", "sounds good")
BACKCHANNEL_ZH = frozenset({
    "嗯", "嗯嗯", "嗯哼", "哦", "哦哦", "噢", "好", "好的", "行", "对", "对对", "对的",
    "是的", "是", "明白", "明白了", "了解", "知道了", "收到", "没问题", "可以", "好好好", "哈哈", "呵呵",
})
BACKCHANNEL_EN = frozenset({
    "uh-huh", "uh huh", "uhhuh", "mm-hmm", "mm hmm", "mmhmm", "mhmm", "mhm", "hmm", "hm", "aha", "uh",
    "yeah", "yea", "yep", "yes", "ok", "okay", "right", "sure", "got it", "i see",
    "alright", "all right", "cool", "nice", "great", "makes sense", "true", "wow",
})
ESCAPE_ZH = ("等一下", "等等", "等会", "停", "停一下", "别说了", "不对", "不是", "错了", "重新说", "转人工", "先别说")
ESCAPE_EN = ("wait", "stop", "hold on", "hang on", "no", "actually", "cancel", "excuse me", "never mind", "shut up")
PUNCT_STRIP_RE = re.compile(r"[\s.,!?;:。，！？；：、…~～\"'()（）]+")
DIGIT_PROMPT_RE = re.compile(r"(手机号|电话|验证码|尾号|卡号|订单号|工号|number|code|digit|phone)", re.IGNORECASE)
TRAILING_DIGIT_RE = re.compile(r"([0-9零一二三四五六七八九幺两]\s*){2,}$")
MAX_BODY_BYTES = 2 * 1024 * 1024


class BasePredictor:
    name: str = "base"
    version: str = "0.0.0"
    sha256: str = ""
    license_note: str = "internal"
    languages: List[str] = ["zh-CN", "en-US"]

    def predict(
        self,
        pcm16: bytes,
        agent_text: str,
        user_text: str,
        language: str,
    ) -> Tuple[float, float, float]:
        raise NotImplementedError


class HeuristicPredictor(BasePredictor):
    """Lightweight bilingual + acoustic EOU estimator for Slice 1.1 bring-up."""

    name = "voxflow-eou-heuristic"
    version = "heuristic-v1"
    license_note = "Apache-2.0 (internal)"

    def predict(
        self,
        pcm16: bytes,
        agent_text: str,
        user_text: str,
        language: str,
    ) -> Tuple[float, float, float]:
        audio_prob = self._score_audio(pcm16)
        text_prob = self._score_text(user_text)
        if user_text.strip():
            # Combine text and audio cues when transcript is available.
            eou_prob = 0.7 * text_prob + 0.3 * audio_prob
        else:
            eou_prob = audio_prob
        eou_prob = max(0.01, min(0.99, eou_prob))
        return eou_prob, audio_prob, text_prob

    def _score_audio(self, pcm16: bytes) -> float:
        n_samples = len(pcm16) // 2
        if n_samples < 320:
            return 0.5
        # Inspect speech duration and trailing energy decay (last 160 ms vs prior 320 ms).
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
        # Longer utterance with clean energy decay leans toward complete turn.
        decay_bonus = 0.15 if (body_rms > 0.01 and tail_rms < body_rms * 0.4) else -0.05
        dur_score = 0.45 + min(0.25, dur_s * 0.08) + decay_bonus
        return max(0.05, min(0.95, dur_score))

    def _score_text(self, text: str) -> float:
        t = text.strip()
        if not t:
            return 0.5
        lower = t.lower().rstrip(".!?。！？,， ")
        if any(lower.endswith(w) for w in TERMINAL_ZH) or any(lower.endswith(w) for w in TERMINAL_EN):
            return 0.92
        if DIGIT_PROMPT_RE.search(t) or TRAILING_DIGIT_RE.search(lower):
            return 0.15
        if any(lower == h or lower.endswith(h) for h in HESITATION_ZH):
            return 0.18
        words = lower.split()
        if words and words[-1] in HESITATION_EN:
            return 0.20
        if t.endswith(("?", "？", "。", ".", "!", "！")):
            return 0.85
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


def _whisper_log_mel(
    np: Any,
    audio: Any,
    mel_filters: Any,
    target_frames: int = 800,
    window: Any = None,
) -> Any:
    """Compute Whisper-compatible [1, 80, target_frames] log-Mel spectrogram in pure NumPy."""
    n_fft = 400
    hop = 160
    max_len = target_frames * hop
    if audio.size >= max_len:
        wav = audio[-max_len:]
    else:
        wav = np.pad(audio, (max_len - audio.size, 0), mode="constant")

    pad = n_fft // 2
    wav = np.pad(wav, (pad, pad), mode="reflect")
    if window is None:
        window = (0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(n_fft, dtype=np.float32) / n_fft)).astype(np.float32)
    n_frames = 1 + (wav.size - n_fft) // hop
    strides = (wav.strides[0] * hop, wav.strides[0])
    frames = np.lib.stride_tricks.as_strided(wav, shape=(n_frames, n_fft), strides=strides)
    spec = np.fft.rfft(frames * window[None, :], axis=1)
    mag_sq = (spec.real ** 2 + spec.imag ** 2).astype(np.float32)[:-1].T

    mel_spec = mel_filters @ mag_sq
    log_spec = np.log10(np.maximum(mel_spec, 1e-10))
    log_spec = np.maximum(log_spec, log_spec.max() - 8.0)
    log_spec = (log_spec + 4.0) / 4.0

    if log_spec.shape[1] >= target_frames:
        log_spec = log_spec[:, -target_frames:]
    else:
        log_spec = np.pad(log_spec, ((0, 0), (target_frames - log_spec.shape[1], 0)), mode="constant")
    return log_spec.astype(np.float32)[None, :, :]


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


class SmartTurnONNXPredictor(BasePredictor):
    """ONNX Runtime Smart Turn predictor loaded when SMART_TURN_MODEL_PATH is set.

    Automatically detects whether the ONNX checkpoint expects:
      - Smart Turn v3.x Whisper log-Mel features [B, 80, 800] (e.g. smart-turn-v3.2-cpu.onnx)
      - Legacy raw PCM waveform [B, 128000]
    """

    name = "smart-turn-onnx"
    license_note = "see model card"

    def __init__(self, model_path: str, output_logits: Optional[bool] = None, parallel_models: int = 1) -> None:
        import numpy as np  # type: ignore
        import onnxruntime as ort  # type: ignore

        self._np = np
        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = _resolve_threads("SMART_TURN_THREADS", parallel_models=parallel_models)
        sess_opts.inter_op_num_threads = 1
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

    def predict(
        self,
        pcm16: bytes,
        agent_text: str,
        user_text: str,
        language: str,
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
        outputs = self._sess.run(None, {self._input_name: inp})
        raw = float(np.squeeze(outputs[0]))
        prob = _sigmoid(raw) if self._output_logits else max(0.0, min(1.0, raw))
        return prob, prob, 0.0


def _normalize_eou_text(text: str) -> str:
    """Normalize ASR text for LiveKit Turn Detector (strip trailing punctuation
    so premature ASR periods mid-sentence do not look like finished turns)."""
    s = (text or "").strip().lower()
    s = re.sub(r"[.,!?;:。，！？；：、…~～\"'()（）]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def _calibrate_eou_prob(raw_p: float, threshold: float, slope: float = 1.2) -> float:
    """Map raw <|im_end|> softmax probability centered at language threshold into (0, 1)."""
    th = max(1e-5, min(0.99, float(threshold)))
    p = max(1e-7, min(1.0 - 1e-7, float(raw_p)))
    return _sigmoid(slope * math.log(p / th))


def fuse_eou_probs(audio_prob: float, text_prob: float, has_text: bool) -> float:
    """Combine acoustic and semantic EOU probabilities with semantic-incomplete veto."""
    if not has_text:
        return max(0.01, min(0.99, audio_prob))
    fused = 0.65 * text_prob + 0.35 * audio_prob
    if text_prob < 0.25:
        fused = min(fused, 0.25)
    return max(0.01, min(0.99, fused))


class TextEOUONNXPredictor(BasePredictor):
    """LiveKit Turn Detector INT8 ONNX predictor (pure onnxruntime + tokenizers)."""

    name = "livekit-turn-detector-onnx"
    license_note = "LiveKit Model License"

    def __init__(self, model_dir: str, parallel_models: int = 1) -> None:
        import numpy as np  # type: ignore
        import onnxruntime as ort  # type: ignore
        from tokenizers import Tokenizer  # type: ignore

        self._np = np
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

        self._lang_thresholds: Dict[str, float] = {"en": 0.011, "zh": 0.0066}
        lang_path = os.path.join(model_dir, "languages.json")
        if os.path.isfile(lang_path):
            with open(lang_path, "r", encoding="utf-8") as f:
                langs = json.load(f)
            for k, v in langs.items():
                if isinstance(v, dict) and isinstance(v.get("threshold"), (int, float)):
                    self._lang_thresholds[k.lower()] = float(v["threshold"])

        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = _resolve_threads("TEXT_EOU_THREADS", parallel_models=parallel_models)
        sess_opts.inter_op_num_threads = 1
        self._sess = ort.InferenceSession(model_path, sess_options=sess_opts, providers=["CPUExecutionProvider"])
        self._input_names = [inp.name for inp in self._sess.get_inputs()]
        self.version = f"{os.path.basename(model_dir)}/{os.path.basename(model_path)}"
        self.sha256 = ""
        # Warm up once at startup.
        try:
            self.predict_text("Hello, how can I help?", "I want to talk about", "en-US")
        except Exception:
            pass

    def _threshold_for(self, language: str) -> float:
        base = (language or "en").split("-")[0].lower()
        return self._lang_thresholds.get(base, 0.011)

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


class HybridEOUPredictor(BasePredictor):
    """Runs acoustic Smart Turn and semantic Text EOU in parallel and fuses them."""

    name = "voxflow-hybrid-eou"
    license_note = "BSD-2-Clause + LiveKit Model License"

    def __init__(self, audio_pred: BasePredictor, text_pred: TextEOUONNXPredictor) -> None:
        self._audio = audio_pred
        self._text = text_pred
        self._pool = ThreadPoolExecutor(max_workers=2)
        self.version = f"{audio_pred.version}+{text_pred.version}"
        self.sha256 = audio_pred.sha256
        self.last_audio_infer_ms: int = 0
        self.last_text_infer_ms: int = 0

    def predict(
        self,
        pcm16: bytes,
        agent_text: str,
        user_text: str,
        language: str,
    ) -> Tuple[float, float, float]:
        self.last_audio_infer_ms = 0
        self.last_text_infer_ms = 0
        has_text = bool((user_text or "").strip())
        if not has_text:
            t0 = time.monotonic()
            res = self._audio.predict(pcm16, agent_text, user_text, language)
            self.last_audio_infer_ms = int((time.monotonic() - t0) * 1000)
            return res

        def _run_audio() -> Tuple[float, int]:
            t0 = time.monotonic()
            _, ap, _ = self._audio.predict(pcm16, agent_text, user_text, language)
            return ap, int((time.monotonic() - t0) * 1000)

        def _run_text() -> Tuple[float, int]:
            t0 = time.monotonic()
            tp = self._text.predict_text(agent_text, user_text, language)
            return tp, int((time.monotonic() - t0) * 1000)

        fut_audio = self._pool.submit(_run_audio)
        fut_text = self._pool.submit(_run_text)

        audio_prob, audio_ms = fut_audio.result()
        self.last_audio_infer_ms = audio_ms
        try:
            text_prob, text_ms = fut_text.result()
            self.last_text_infer_ms = text_ms
        except Exception:
            return audio_prob, audio_prob, 0.0
        eou_prob = fuse_eou_probs(audio_prob, text_prob, True)
        return eou_prob, audio_prob, text_prob

    def predict_with_cached_audio(
        self,
        cached_audio_prob: float,
        agent_text: str,
        user_text: str,
        language: str,
    ) -> Tuple[float, float, float]:
        """Run semantic Text EOU only and fuse with a cached acoustic probability."""
        self.last_audio_infer_ms = 0
        self.last_text_infer_ms = 0
        ap = max(0.0, min(1.0, float(cached_audio_prob)))
        has_text = bool((user_text or "").strip())
        if not has_text:
            return fuse_eou_probs(ap, 0.0, False), ap, 0.0
        t0 = time.monotonic()
        try:
            text_prob = self._text.predict_text(agent_text, user_text, language)
            self.last_text_infer_ms = int((time.monotonic() - t0) * 1000)
        except Exception:
            return fuse_eou_probs(ap, 0.0, False), ap, 0.0
        eou_prob = fuse_eou_probs(ap, text_prob, True)
        return eou_prob, ap, text_prob


class BaseBackchannelClassifier:
    name: str = "voxflow-bc-base"
    version: str = "0.0.0"
    sha256: str = ""
    license_note: str = "Apache-2.0 (internal)"
    languages: List[str] = ["zh-CN", "en-US"]

    def classify(
        self,
        text: str,
        speech_ms: int,
        acoustic_features: List[float],
        language: str,
    ) -> Tuple[bool, float, str]:
        raise NotImplementedError


class HeuristicBackchannelClassifier(BaseBackchannelClassifier):
    """Phase 2a zero-weight bilingual (ZH/EN) + acoustic backchannel classifier."""

    name = "voxflow-bc-heuristic"
    version = "bc-heuristic-v1"

    def classify(
        self,
        text: str,
        speech_ms: int,
        acoustic_features: List[float],
        language: str,
    ) -> Tuple[bool, float, str]:
        raw = (text or "").strip()
        norm = PUNCT_STRIP_RE.sub(" ", raw.lower()).strip()
        compact = PUNCT_STRIP_RE.sub("", raw.lower())

        if compact:
            for kw in ESCAPE_ZH:
                if kw in compact:
                    return False, 0.97, "escape_keyword"
            words = norm.split()
            for kw in ESCAPE_EN:
                if " " in kw:
                    if kw in norm:
                        return False, 0.97, "escape_keyword"
                elif kw in words:
                    return False, 0.95, "escape_keyword"

        if compact:
            if compact in BACKCHANNEL_ZH or norm in BACKCHANNEL_EN:
                if speech_ms <= 900:
                    return True, 0.93, "backchannel"
                return True, 0.72, "backchannel"
            words = norm.split()
            if 1 <= len(words) <= 3 and all(w in BACKCHANNEL_EN for w in words) and speech_ms <= 900:
                return True, 0.88, "backchannel"

        if not compact:
            if speech_ms <= 350:
                return True, 0.82, "noise"
            if speech_ms <= 550:
                return True, 0.65, "short_vocal"
            return False, 0.78, "interruption"

        if speech_ms >= 650 or len(norm.split()) >= 3 or len(compact) >= 5:
            return False, 0.90, "interruption"
        return False, 0.75, "interruption"


def build_predictor() -> BasePredictor:
    backend = os.environ.get("INFER_BACKEND", "heuristic").strip().lower()
    model_path = os.environ.get("SMART_TURN_MODEL_PATH", "").strip()
    text_dir = os.environ.get("TEXT_EOU_MODEL_DIR", "").strip()
    has_text_model = bool(text_dir and os.path.isdir(text_dir))
    parallel_models = 2 if has_text_model else 1

    audio_pred: BasePredictor
    if backend == "smart_turn_onnx" or (backend == "auto" and model_path and os.path.isfile(model_path)):
        if not model_path or not os.path.isfile(model_path):
            raise RuntimeError(f"SMART_TURN_MODEL_PATH not found: {model_path!r}")
        audio_pred = SmartTurnONNXPredictor(model_path, parallel_models=parallel_models)
    else:
        audio_pred = HeuristicPredictor()

    if has_text_model:
        text_pred = TextEOUONNXPredictor(text_dir, parallel_models=parallel_models)
        return HybridEOUPredictor(audio_pred, text_pred)
    return audio_pred


def build_backchannel_classifier() -> BaseBackchannelClassifier:
    return HeuristicBackchannelClassifier()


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
        self.lock = threading.Lock()
        self.cpu_cores = _detect_cpu_cores()
        self.warmup_ms = 0
        try:
            t0 = time.monotonic()
            self.predictor.predict(b"\x00" * (16000 * 2), "Hello, how can I help?", "Hello, nice to meet you.", "en-US")
            self.warmup_ms = max(1, int((time.monotonic() - t0) * 1000))
        except Exception:
            self.warmup_ms = 0


class Handler(http.server.BaseHTTPRequestHandler):
    state: WorkerState  # attached on subclass

    def log_message(self, fmt: str, *args: Any) -> None:
        if os.environ.get("INFER_LOG_REQUESTS", "0") == "1":
            sys.stderr.write(f"[infer-worker] {fmt % args}\n")

    def _send_json(self, status: int, payload: Dict[str, Any], endpoint: Optional[str] = None) -> None:
        self.state.metrics.record_request(endpoint or self.path, status)
        body = json.dumps(payload).encode("utf-8")
        try:
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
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
        if self.path not in ("/v1/predict_turn", "/v1/classify_backchannel"):
            self._send_json(404, {"error": "not found"})
            return
        endpoint = self.path
        self.state.metrics.inc_inflight()
        try:
            self._handle_inference_post(endpoint)
        finally:
            self.state.metrics.dec_inflight()

    def _handle_inference_post(self, endpoint: str) -> None:
        t_recv = time.monotonic()
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError as exc:
            self._send_json(400, {"error": f"invalid content-length: {exc}"}, endpoint=endpoint)
            return
        if length < 0:
            self._send_json(400, {"error": "negative content-length"}, endpoint=endpoint)
            return
        if length > MAX_BODY_BYTES:
            self._send_json(413, {"error": f"request body exceeds {MAX_BODY_BYTES} bytes"}, endpoint=endpoint)
            return
        try:
            raw = self.rfile.read(length)
            req = json.loads(raw.decode("utf-8"))
        except Exception as exc:
            self._send_json(400, {"error": f"bad request: {exc}"}, endpoint=endpoint)
            return

        if endpoint == "/v1/classify_backchannel":
            text = req.get("text") or ""
            speech_ms = int(req.get("speech_ms") or 0)
            features = req.get("acoustic_features") or []
            language = req.get("language") or ""
            t_start = time.monotonic()
            queue_wait_ms = (t_start - t_recv) * 1000.0
            try:
                is_bc, conf, label = self.state.bc_classifier.classify(text, speech_ms, features, language)
            except Exception as exc:
                self._send_json(500, {"error": f"backchannel classification failed: {exc}"}, endpoint=endpoint)
                return
            duration_ms = (time.monotonic() - t_start) * 1000.0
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

        pcm_b64 = req.get("pcm16_16k") or ""
        try:
            pcm = base64.b64decode(pcm_b64) if pcm_b64 else b""
        except Exception as exc:
            self._send_json(400, {"error": f"bad pcm16_16k base64: {exc}"}, endpoint=endpoint)
            return

        agent_text = req.get("agent_text") or ""
        user_text = req.get("user_text") or ""
        language = req.get("language") or ""
        raw_cached_audio = req.get("cached_audio_prob")
        cached_audio_prob: Optional[float] = None
        if isinstance(raw_cached_audio, (int, float)) and math.isfinite(raw_cached_audio):
            cached_audio_prob = max(0.0, min(1.0, float(raw_cached_audio)))

        with self.state.lock:
            t_start = time.monotonic()
            queue_wait_ms = (t_start - t_recv) * 1000.0
            queue_ms = int(queue_wait_ms)
            try:
                if cached_audio_prob is not None and hasattr(self.state.predictor, "predict_with_cached_audio"):
                    eou_prob, audio_prob, text_prob = self.state.predictor.predict_with_cached_audio(
                        cached_audio_prob, agent_text, user_text, language
                    )
                else:
                    eou_prob, audio_prob, text_prob = self.state.predictor.predict(
                        pcm, agent_text, user_text, language
                    )
            except Exception as exc:
                self._send_json(500, {"error": f"inference failed: {exc}"}, endpoint=endpoint)
                return
            duration_ms = (time.monotonic() - t_start) * 1000.0
            infer_ms = int(duration_ms)
            audio_infer_ms = int(getattr(self.state.predictor, "last_audio_infer_ms", 0))
            text_infer_ms = int(getattr(self.state.predictor, "last_text_infer_ms", 0))

        self.state.metrics.observe_inference(endpoint, duration_ms, queue_wait_ms)
        resp: Dict[str, Any] = {
            "eou_prob": round(eou_prob, 4),
            "audio_prob": round(audio_prob, 4),
            "text_prob": round(text_prob, 4),
            "model_version": self.state.predictor.version,
            "infer_ms": infer_ms,
            "queue_ms": queue_ms,
            "batch_size": 1,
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


def make_handler(state: WorkerState):
    class BoundHandler(Handler):
        pass

    BoundHandler.state = state
    return BoundHandler


def _serve_single_process(
    tcp_addr: str,
    sock_path: str,
    reuse_port: bool = False,
    worker_id: int = 0,
    total_workers: int = 1,
) -> int:
    predictor = build_predictor()
    bc_classifier = build_backchannel_classifier()
    state = WorkerState(predictor, bc_classifier)
    handler_cls = make_handler(state)
    tag = f"[infer-worker:{worker_id}]" if total_workers > 1 else "[infer-worker]"

    if tcp_addr:
        host, port_s = tcp_addr.rsplit(":", 1)
        server_cls = ReusePortTCPHTTPServer if reuse_port else ThreadingTCPHTTPServer
        srv = server_cls((host, int(port_s)), handler_cls)
        sys.stderr.write(
            f"{tag} listening on tcp://{tcp_addr} backend={predictor.name} "
            f"version={predictor.version} cpu_cores={state.cpu_cores} warmup_ms={state.warmup_ms}\n"
        )
    else:
        parent = os.path.dirname(sock_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        if os.path.exists(sock_path):
            os.unlink(sock_path)
        srv = ThreadingUnixHTTPServer(sock_path, handler_cls)
        os.chmod(sock_path, 0o666)
        sys.stderr.write(
            f"{tag} listening on unix://{sock_path} backend={predictor.name} "
            f"version={predictor.version} cpu_cores={state.cpu_cores} warmup_ms={state.warmup_ms}\n"
        )

    def shutdown_handler(_signum, _frame):
        threading.Thread(target=srv.shutdown, daemon=True).start()

    signal.signal(signal.SIGINT, shutdown_handler)
    signal.signal(signal.SIGTERM, shutdown_handler)
    try:
        srv.serve_forever()
    finally:
        srv.server_close()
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


def _wait_for_uds_sockets(paths: List[str], timeout_s: float = 10.0) -> bool:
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
        if not _wait_for_uds_sockets(worker_sockets, timeout_s=15.0):
            _stop_processes(procs)
            raise RuntimeError("timed out waiting for UDS worker pool to start")
        if os.path.exists(sock_path):
            os.unlink(sock_path)
        proxy = UDSPoolProxyServer(sock_path, worker_sockets)
        os.chmod(sock_path, 0o666)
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
