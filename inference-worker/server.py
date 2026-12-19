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
import hashlib
import http.server
import json
import math
import os
import re
import signal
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


def _whisper_log_mel(np: Any, audio: Any, mel_filters: Any, target_frames: int = 800) -> Any:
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


class SmartTurnONNXPredictor(BasePredictor):
    """ONNX Runtime Smart Turn predictor loaded when SMART_TURN_MODEL_PATH is set.

    Automatically detects whether the ONNX checkpoint expects:
      - Smart Turn v3.x Whisper log-Mel features [B, 80, 800] (e.g. smart-turn-v3.2-cpu.onnx)
      - Legacy raw PCM waveform [B, 128000]
    """

    name = "smart-turn-onnx"
    license_note = "see model card"

    def __init__(self, model_path: str, output_logits: Optional[bool] = None) -> None:
        import numpy as np  # type: ignore
        import onnxruntime as ort  # type: ignore

        self._np = np
        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = int(os.environ.get("SMART_TURN_THREADS", "1"))
        sess_opts.inter_op_num_threads = 1
        self._sess = ort.InferenceSession(model_path, sess_options=sess_opts, providers=["CPUExecutionProvider"])
        inp0 = self._sess.get_inputs()[0]
        self._input_name = inp0.name
        self._input_shape = list(inp0.shape)
        self._is_mel = len(self._input_shape) == 3 and (self._input_shape[1] == 80 or self._input_name == "input_features")
        self._target_frames = int(self._input_shape[2]) if (self._is_mel and isinstance(self._input_shape[2], int)) else 800
        self._mel_filters = _mel_filterbank_whisper(np) if self._is_mel else None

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
            inp = _whisper_log_mel(np, arr, self._mel_filters, target_frames=self._target_frames)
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
    if backend == "smart_turn_onnx" or (backend == "auto" and model_path and os.path.isfile(model_path)):
        if not model_path or not os.path.isfile(model_path):
            raise RuntimeError(f"SMART_TURN_MODEL_PATH not found: {model_path!r}")
        return SmartTurnONNXPredictor(model_path)
    return HeuristicPredictor()


def build_backchannel_classifier() -> BaseBackchannelClassifier:
    return HeuristicBackchannelClassifier()


class WorkerState:
    def __init__(
        self,
        predictor: BasePredictor,
        bc_classifier: Optional[BaseBackchannelClassifier] = None,
    ) -> None:
        self.predictor = predictor
        self.bc_classifier = bc_classifier or HeuristicBackchannelClassifier()
        self.lock = threading.Lock()


class Handler(http.server.BaseHTTPRequestHandler):
    state: WorkerState  # attached on subclass

    def log_message(self, fmt: str, *args: Any) -> None:
        if os.environ.get("INFER_LOG_REQUESTS", "0") == "1":
            sys.stderr.write(f"[infer-worker] {fmt % args}\n")

    def _send_json(self, status: int, payload: Dict[str, Any]) -> None:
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

    def do_GET(self) -> None:
        if self.path == "/healthz":
            self._send_json(200, {"ok": True, "detail": f"ready ({self.state.predictor.name})"})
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
        t_recv = time.monotonic()
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError as exc:
            self._send_json(400, {"error": f"invalid content-length: {exc}"})
            return
        if length < 0:
            self._send_json(400, {"error": "negative content-length"})
            return
        if length > MAX_BODY_BYTES:
            self._send_json(413, {"error": f"request body exceeds {MAX_BODY_BYTES} bytes"})
            return
        try:
            raw = self.rfile.read(length)
            req = json.loads(raw.decode("utf-8"))
        except Exception as exc:
            self._send_json(400, {"error": f"bad request: {exc}"})
            return

        if self.path == "/v1/classify_backchannel":
            text = req.get("text") or ""
            speech_ms = int(req.get("speech_ms") or 0)
            features = req.get("acoustic_features") or []
            language = req.get("language") or ""
            t_start = time.monotonic()
            try:
                is_bc, conf, label = self.state.bc_classifier.classify(text, speech_ms, features, language)
            except Exception as exc:
                self._send_json(500, {"error": f"backchannel classification failed: {exc}"})
                return
            infer_ms = int((time.monotonic() - t_start) * 1000)
            self._send_json(
                200,
                {
                    "is_backchannel": bool(is_bc),
                    "confidence": round(float(conf), 4),
                    "intent_label": label,
                    "model_version": self.state.bc_classifier.version,
                    "infer_ms": infer_ms,
                },
            )
            return

        pcm_b64 = req.get("pcm16_16k") or ""
        try:
            pcm = base64.b64decode(pcm_b64) if pcm_b64 else b""
        except Exception as exc:
            self._send_json(400, {"error": f"bad pcm16_16k base64: {exc}"})
            return

        agent_text = req.get("agent_text") or ""
        user_text = req.get("user_text") or ""
        language = req.get("language") or ""

        with self.state.lock:
            t_start = time.monotonic()
            queue_ms = int((t_start - t_recv) * 1000)
            try:
                eou_prob, audio_prob, text_prob = self.state.predictor.predict(
                    pcm, agent_text, user_text, language
                )
            except Exception as exc:
                self._send_json(500, {"error": f"inference failed: {exc}"})
                return
            infer_ms = int((time.monotonic() - t_start) * 1000)

        self._send_json(
            200,
            {
                "eou_prob": round(eou_prob, 4),
                "audio_prob": round(audio_prob, 4),
                "text_prob": round(text_prob, 4),
                "model_version": self.state.predictor.version,
                "infer_ms": infer_ms,
                "queue_ms": queue_ms,
                "batch_size": 1,
            },
        )


class ThreadingUnixHTTPServer(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True
    allow_reuse_address = True


class ThreadingTCPHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def make_handler(state: WorkerState):
    class BoundHandler(Handler):
        pass

    BoundHandler.state = state
    return BoundHandler


def main() -> int:
    predictor = build_predictor()
    bc_classifier = build_backchannel_classifier()
    state = WorkerState(predictor, bc_classifier)
    handler_cls = make_handler(state)

    tcp_addr = os.environ.get("INFER_TCP_ADDR", "").strip()
    sock_path = os.environ.get("INFER_SOCKET", "/run/voice/infer.sock").strip()

    if tcp_addr:
        host, port_s = tcp_addr.rsplit(":", 1)
        srv = ThreadingTCPHTTPServer((host, int(port_s)), handler_cls)
        sys.stderr.write(f"[infer-worker] listening on tcp://{tcp_addr} backend={predictor.name} version={predictor.version}\n")
    else:
        parent = os.path.dirname(sock_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        if os.path.exists(sock_path):
            os.unlink(sock_path)
        srv = ThreadingUnixHTTPServer(sock_path, handler_cls)
        os.chmod(sock_path, 0o666)
        sys.stderr.write(f"[infer-worker] listening on unix://{sock_path} backend={predictor.name} version={predictor.version}\n")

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


if __name__ == "__main__":
    raise SystemExit(main())
