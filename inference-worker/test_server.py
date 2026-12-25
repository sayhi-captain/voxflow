import unittest

from server import HeuristicPredictor, _sigmoid, _trim_even_pcm16


class TestHeuristicPredictor(unittest.TestCase):
    def setUp(self) -> None:
        self.p = HeuristicPredictor()

    def test_single_unit_low_prob(self) -> None:
        for text in ("嗯", "uh", "はい", "ja"):
            eou, _, txt = self.p.predict(b"", "", text, "multi")
            self.assertLess(txt, 0.35, f"expected low prob for brief single-unit {text!r}, got {txt}")
            self.assertLess(eou, 0.45, f"expected low eou for {text!r}, got {eou}")

    def test_digit_dictation_low_prob(self) -> None:
        for text in ("我的手机号是138", "code is 1234.", "رقم ١٢٣٤"):
            eou, _, txt = self.p.predict(b"", "", text, "multi")
            self.assertLess(txt, 0.25, f"expected low prob for digit sequence {text!r}, got {txt}")
            self.assertLess(eou, 0.4, f"expected low eou for {text!r}, got {eou}")

    def test_punctuated_complete_sentence_high_prob(self) -> None:
        for text in ("今天天气不错。", "How can I help you today?", "आज मौसम अच्छा है।"):
            eou, _, txt = self.p.predict(b"", "", text, "multi")
            self.assertGreater(txt, 0.8, f"expected high prob for {text!r}")
            self.assertGreater(eou, 0.7, f"expected high eou for {text!r}")

    def test_sigmoid_and_even_pcm_trim(self) -> None:
        self.assertAlmostEqual(_sigmoid(0.0), 0.5, places=6)
        self.assertGreaterEqual(_sigmoid(-1000.0), 0.0)
        self.assertLessEqual(_sigmoid(1000.0), 1.0)
        self.assertEqual(len(_trim_even_pcm16(b"\x01\x02\x03")), 2)

    def test_universal_multilingual_backchannel_and_escape(self) -> None:
        from server import UniversalBackchannelClassifier

        clf = UniversalBackchannelClassifier()
        # Brief 1-2 unit continuers across EN, ZH, JA, DE, FR, ES, AR, and code-switching
        for txt in ("Mhmm.", "mmhmm", "uhhuh", "嗯", "好的", "はい", "ja", "oui", "sí", "嗯 ok"):
            is_bc, conf, label = clf.classify(txt, 320, [], "multi")
            self.assertTrue(is_bc, f"expected backchannel for {txt!r}")
            self.assertGreaterEqual(conf, 0.85)
            self.assertEqual(label, "backchannel")

        # Substantive multi-unit or punctuated utterances across languages -> interruption
        for txt in ("change it to Friday", "我要改到明天下午", "ちょっと待ってください", "wait?", "为什么？"):
            is_bc, conf, label = clf.classify(txt, 400, [], "multi")
            self.assertFalse(is_bc, f"expected interruption for {txt!r}")
            self.assertGreaterEqual(conf, 0.85)
            self.assertEqual(label, "interruption")

        # Optional caller-supplied domain escape phrases (boundary-aware matching)
        domain_clf = UniversalBackchannelClassifier(escape_phrases=["transfer to agent", "转人工", "no", "stop", "停下"])
        is_bc, conf, label = domain_clf.classify("转人工", 250, [], "zh-CN")
        self.assertFalse(is_bc)
        self.assertEqual(label, "escape_keyword")
        self.assertGreaterEqual(conf, 0.95)
        for cmd in ("no", "no.", "no wait", "stop", "停下"):
            is_bc, _, label = domain_clf.classify(cmd, 300, [], "multi")
            self.assertFalse(is_bc, f"expected escape interruption for {cmd!r}")
            self.assertEqual(label, "escape_keyword")
        # Substring false friends must NOT trigger word-boundary escape phrase "no".
        for benign in ("I know", "nothing"):
            is_bc, _, label = domain_clf.classify(benign, 300, [], "en-US")
            self.assertTrue(is_bc, f"expected backchannel (no false escape) for {benign!r}")
            self.assertNotEqual(label, "escape_keyword")

    def test_onnx_backchannel_bidirectional_gray_zone(self) -> None:
        from server import ONNXBackchannelClassifier, UniversalBackchannelClassifier

        class _FakeTok:
            class _Enc:
                def __init__(self, ids):
                    self.ids = ids

            def encode(self, _text):
                return self._Enc([1, 2, 3])

        class _FakeSess:
            def __init__(self, logit):
                self.logit = logit
                self.calls = 0

            def run(self, _out, _feeds):
                self.calls += 1
                return [[self.logit]]

        class _FakeScalar:
            ndim = 0

            def __init__(self, val):
                self._val = float(val)

            def __float__(self):
                return self._val

        class _FakeNP:
            int64 = int

            @staticmethod
            def array(data, dtype=None):
                return data

            @staticmethod
            def ones_like(data, dtype=None):
                return [[1 for _ in row] for row in data]

            @staticmethod
            def zeros_like(data, dtype=None):
                return [[0 for _ in row] for row in data]

            @staticmethod
            def squeeze(data):
                while isinstance(data, list) and len(data) == 1:
                    data = data[0]
                return _FakeScalar(data)

        clf = ONNXBackchannelClassifier.__new__(ONNXBackchannelClassifier)
        clf._np = _FakeNP()
        import threading
        clf._lock = threading.Lock()
        clf._tokenizer = _FakeTok()
        clf._input_names = ["input_ids"]
        clf._fallback = UniversalBackchannelClassifier(escape_phrases=["stop"])

        # 1. Model can overrule a heuristic interruption (e.g. 750ms medium continuer) back to backchannel.
        clf._sess = _FakeSess(3.0)  # sigmoid(3.0) > 0.95 -> backchannel
        is_bc, _, label = clf.classify("yeah that makes sense", 750, [], "en-US")
        self.assertEqual(clf._sess.calls, 1)
        self.assertTrue(is_bc)
        self.assertEqual(label, "backchannel")

        # 2. Model can overrule a heuristic backchannel ("wait") to interruption.
        clf._sess = _FakeSess(-3.0)  # sigmoid(-3.0) < 0.05 -> interruption
        is_bc, _, label = clf.classify("wait", 300, [], "en-US")
        self.assertEqual(clf._sess.calls, 1)
        self.assertFalse(is_bc)
        self.assertEqual(label, "interruption")

        # 3. Escape phrase and long >=5-unit utterance still short-circuit without calling ONNX.
        clf._sess = _FakeSess(3.0)
        is_bc, _, label = clf.classify("stop", 300, [], "en-US")
        self.assertEqual(clf._sess.calls, 0)
        self.assertFalse(is_bc)
        self.assertEqual(label, "escape_keyword")
        is_bc, _, label = clf.classify("actually I want to reschedule my flight to tomorrow", 1200, [], "en-US")
        self.assertEqual(clf._sess.calls, 0)
        self.assertFalse(is_bc)

    def test_hybrid_eou_calibration_confidence_and_language_fallback(self) -> None:
        from server import EOUFusionOptions, _calibrate_eou_prob, _normalize_eou_text, fuse_eou_probs

        self.assertEqual(_normalize_eou_text("Yeah. I feel."), "yeah i feel")
        self.assertEqual(_normalize_eou_text("要不要再从头数一遍... [interrupted]"), "要不要再从头数一遍")
        self.assertAlmostEqual(_calibrate_eou_prob(0.011, 0.011), 0.5, places=4)
        self.assertLess(_calibrate_eou_prob(0.001, 0.011), 0.15)
        self.assertGreater(_calibrate_eou_prob(0.15, 0.011), 0.90)

        # Semantic incomplete veto overrides high acoustic score when ASR is confident.
        self.assertLessEqual(fuse_eou_probs(0.95, 0.10, True, EOUFusionOptions(asr_confidence=0.95)), 0.25)
        # Low ASR confidence trusts acoustic audio_prob instead of noisy text_prob.
        self.assertGreater(fuse_eou_probs(0.90, 0.10, True, EOUFusionOptions(asr_confidence=0.15)), 0.75)
        # Unsupported TextEOU language falls back directly to acoustic audio_prob.
        self.assertAlmostEqual(fuse_eou_probs(0.82, 0.10, True, EOUFusionOptions(text_supported=False)), 0.82, places=4)
        # Complete semantics + decent acoustic yields high fused probability.
        self.assertGreater(fuse_eou_probs(0.80, 0.92, True), 0.85)
        # Strong semantic completeness with moderate ASR confidence lifts a
        # prosodic false negative without allowing noisy mid-turn text to over-boost.
        self.assertGreater(fuse_eou_probs(0.11, 0.99, True, EOUFusionOptions(asr_confidence=0.45)), 0.45)
        # No text falls back directly to audio_prob.
        self.assertAlmostEqual(fuse_eou_probs(0.73, 0.0, False), 0.73, places=4)

    def test_binary_predict_turn_endpoint(self) -> None:
        import http.client
        import json
        import struct
        import threading
        from server import (
            HeuristicPredictor,
            ThreadingTCPHTTPServer,
            UniversalBackchannelClassifier,
            WorkerState,
            make_handler,
        )

        state = WorkerState(HeuristicPredictor(), UniversalBackchannelClassifier())
        srv = ThreadingTCPHTTPServer(("127.0.0.1", 0), make_handler(state))
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            hdr = json.dumps({"user_text": "Hello there.", "language": "en-US", "asr_confidence": 0.92}).encode("utf-8")
            pcm = b"\x00\x10" * 1600
            frame = struct.pack(">I", len(hdr)) + hdr + pcm
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            conn.request("POST", "/v1/predict_turn_bin", body=frame, headers={"Content-Type": "application/octet-stream"})
            r = conn.getresponse()
            self.assertEqual(r.status, 200)
            payload = json.loads(r.read().decode("utf-8"))
            self.assertIn("eou_prob", payload)
            self.assertGreater(payload["eou_prob"], 0.5)
            conn.close()
        finally:
            srv.shutdown()
            srv.server_close()
            t.join(timeout=2)

    def test_hybrid_cached_audio_skips_audio_model(self) -> None:
        from server import BasePredictor, HybridEOUPredictor, fuse_eou_probs

        class _NeverCallAudio(BasePredictor):
            version = "fake-audio"
            sha256 = ""

            def predict(self, pcm16, agent_text, user_text, language):
                raise AssertionError("audio model must not be called when cached_audio_prob is supplied")

        class _FakeText:
            version = "fake-text"

            def predict_text(self, agent_text, user_text, language):
                return 0.95

        hybrid = HybridEOUPredictor(_NeverCallAudio(), _FakeText())  # type: ignore[arg-type]
        res = hybrid.predict_with_cached_audio_detailed(0.80, "Hi", "Hello. Nice to meet you.", "en-US")
        self.assertAlmostEqual(res.audio_prob, 0.80, places=4)
        self.assertAlmostEqual(res.text_prob, 0.95, places=4)
        self.assertAlmostEqual(res.eou_prob, fuse_eou_probs(0.80, 0.95, True), places=4)
        self.assertEqual(res.audio_infer_ms, 0)
        with self.assertRaises(AttributeError):
            res.eou_prob = 0.0  # type: ignore[misc]

        eou, ap, tp = hybrid.predict_with_cached_audio(0.80, "Hi", "Hello. Nice to meet you.", "en-US")
        self.assertAlmostEqual(eou, res.eou_prob, places=4)
        self.assertAlmostEqual(ap, 0.80, places=4)
        self.assertAlmostEqual(tp, 0.95, places=4)

    def test_audio_only_cached_audio_does_not_score_empty_pcm(self) -> None:
        from server import SmartTurnONNXPredictor

        pred = SmartTurnONNXPredictor.__new__(SmartTurnONNXPredictor)
        # predict() would raise if called (no _sess); cached_audio_prob must reuse cached score.
        eou, ap, tp = pred.predict_with_cached_audio(0.12, "Hi", "Actually I want", "en-US")
        self.assertAlmostEqual(eou, 0.12, places=4)
        self.assertAlmostEqual(ap, 0.12, places=4)
        self.assertEqual(tp, 0.0)

    def test_handler_protocol_version_and_socket_mode(self) -> None:
        import os
        from server import (
            HeuristicPredictor,
            UniversalBackchannelClassifier,
            WorkerState,
            _resolve_socket_mode,
            make_handler,
        )

        handler_cls = make_handler(WorkerState(HeuristicPredictor(), UniversalBackchannelClassifier()))
        self.assertEqual(handler_cls.protocol_version, "HTTP/1.1")

        old = os.environ.get("INFER_SOCKET_MODE")
        try:
            os.environ.pop("INFER_SOCKET_MODE", None)
            self.assertEqual(_resolve_socket_mode(), 0o660)
            os.environ["INFER_SOCKET_MODE"] = "0600"
            self.assertEqual(_resolve_socket_mode(), 0o600)
            os.environ["INFER_SOCKET_MODE"] = "invalid"
            self.assertEqual(_resolve_socket_mode(), 0o660)
            os.environ["INFER_SOCKET_MODE"] = "-1"
            self.assertEqual(_resolve_socket_mode(), 0o660)
            os.environ["INFER_SOCKET_MODE"] = "04777"
            self.assertEqual(_resolve_socket_mode(), 0o660)
        finally:
            if old is None:
                os.environ.pop("INFER_SOCKET_MODE", None)
            else:
                os.environ["INFER_SOCKET_MODE"] = old

    def test_oversized_body_returns_413_and_closes_connection(self) -> None:
        import http.client
        import threading
        from server import (
            HeuristicPredictor,
            MAX_BODY_BYTES,
            ThreadingTCPHTTPServer,
            UniversalBackchannelClassifier,
            WorkerState,
            make_handler,
        )

        state = WorkerState(HeuristicPredictor(), UniversalBackchannelClassifier())
        srv = ThreadingTCPHTTPServer(("127.0.0.1", 0), make_handler(state))
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            conn.putrequest("POST", "/v1/predict_turn")
            conn.putheader("Content-Type", "application/json")
            conn.putheader("Content-Length", str(MAX_BODY_BYTES + 1))
            conn.endheaders()
            r = conn.getresponse()
            self.assertEqual(r.status, 413)
            self.assertEqual((r.getheader("Connection") or "").lower(), "close")
            r.read()
            conn.close()

            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            conn.putrequest("POST", "/v1/predict_turn")
            conn.putheader("Content-Type", "application/json")
            conn.putheader("Transfer-Encoding", "chunked")
            conn.endheaders()
            r = conn.getresponse()
            self.assertEqual(r.status, 400)
            self.assertEqual((r.getheader("Connection") or "").lower(), "close")
            r.read()
            conn.close()
        finally:
            srv.shutdown()
            srv.server_close()
            t.join(timeout=2)

    def test_idle_keepalive_connection_times_out_and_closes(self) -> None:
        import http.client
        import os
        import threading
        import time
        from server import (
            HeuristicPredictor,
            ThreadingTCPHTTPServer,
            UniversalBackchannelClassifier,
            WorkerState,
            make_handler,
        )

        old = os.environ.get("INFER_HTTP_IDLE_TIMEOUT_S")
        os.environ["INFER_HTTP_IDLE_TIMEOUT_S"] = "0.15"
        try:
            state = WorkerState(HeuristicPredictor(), UniversalBackchannelClassifier())
            handler_cls = make_handler(state)
            self.assertAlmostEqual(handler_cls.timeout, 0.15, places=3)
            srv = ThreadingTCPHTTPServer(("127.0.0.1", 0), handler_cls)
            port = srv.server_address[1]
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            try:
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=2)
                conn.request("GET", "/healthz")
                r = conn.getresponse()
                self.assertEqual(r.status, 200)
                r.read()
                time.sleep(0.30)
                # Server must have closed the idle keep-alive socket.
                self.assertEqual(conn.sock.recv(1), b"")
                conn.close()
            finally:
                srv.shutdown()
                srv.server_close()
                t.join(timeout=2)
        finally:
            if old is None:
                os.environ.pop("INFER_HTTP_IDLE_TIMEOUT_S", None)
            else:
                os.environ["INFER_HTTP_IDLE_TIMEOUT_S"] = old

    def test_lock_contention_reported_in_queue_ms(self) -> None:
        import http.client
        import json
        import threading
        import time
        from server import (
            BasePredictor,
            ThreadingTCPHTTPServer,
            UniversalBackchannelClassifier,
            WorkerState,
            _timed_lock,
            make_handler,
        )

        class _SlowLockedPredictor(BasePredictor):
            name = "slow-locked"
            version = "1.0"

            def __init__(self) -> None:
                self._lock = threading.Lock()
                self.entered = threading.Event()
                self.release = threading.Event()
                self._first = True

            def predict(self, pcm16, agent_text, user_text, language, asr_confidence=None):
                with _timed_lock(self._lock):
                    if self._first:
                        self._first = False
                        self.entered.set()
                        self.release.wait(timeout=2.0)
                    return 0.8, 0.8, 0.0

        pred = _SlowLockedPredictor()
        state = WorkerState(pred, UniversalBackchannelClassifier())
        # Reset after warmup call in WorkerState.__init__
        pred._first = True
        pred.entered.clear()
        pred.release.clear()
        srv = ThreadingTCPHTTPServer(("127.0.0.1", 0), make_handler(state))
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            body = json.dumps({"user_text": "hello", "language": "en-US"}).encode("utf-8")
            results: list = []

            def _post() -> None:
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                conn.request("POST", "/v1/predict_turn", body=body, headers={"Content-Type": "application/json"})
                resp = conn.getresponse()
                results.append(json.loads(resp.read().decode("utf-8")))
                conn.close()

            t1 = threading.Thread(target=_post)
            t1.start()
            self.assertTrue(pred.entered.wait(timeout=2.0))
            t2 = threading.Thread(target=_post)
            t2.start()
            time.sleep(0.08)
            pred.release.set()
            t1.join(timeout=3.0)
            t2.join(timeout=3.0)
            self.assertEqual(len(results), 2)
            self.assertGreaterEqual(max(r["queue_ms"] for r in results), 40)
        finally:
            srv.shutdown()
            srv.server_close()
            t.join(timeout=2)

    def test_auto_cpu_and_thread_resolution(self) -> None:
        import os
        from server import _detect_cpu_cores, _resolve_threads

        cores = _detect_cpu_cores()
        self.assertGreaterEqual(cores, 1)
        self.assertLessEqual(cores, 64)

        old = os.environ.get("SMART_TURN_THREADS")
        try:
            os.environ["SMART_TURN_THREADS"] = "3"
            self.assertEqual(_resolve_threads("SMART_TURN_THREADS", parallel_models=2), 3)
            os.environ["SMART_TURN_THREADS"] = ""
            auto_t = _resolve_threads("SMART_TURN_THREADS", parallel_models=2)
            self.assertGreaterEqual(auto_t, 1)
            self.assertLessEqual(auto_t, 4)
        finally:
            if old is None:
                os.environ.pop("SMART_TURN_THREADS", None)
            else:
                os.environ["SMART_TURN_THREADS"] = old

    def test_median_threshold_fallback_and_model_discovery(self) -> None:
        import json
        import os
        import tempfile
        from server import _discover_model_dir, _load_lang_thresholds, _median_threshold

        self.assertAlmostEqual(_median_threshold([0.005, 0.020, 0.010]), 0.010, places=6)
        self.assertAlmostEqual(_median_threshold([0.004, 0.010, 0.020, 0.040]), 0.015, places=6)
        self.assertAlmostEqual(_median_threshold([], fallback=0.011), 0.011, places=6)

        with tempfile.TemporaryDirectory() as tmp:
            # Missing languages.json falls back cleanly.
            th_empty, def_empty = _load_lang_thresholds(tmp)
            self.assertIn("en", th_empty)
            self.assertAlmostEqual(def_empty, 0.011, places=6)

            # Loaded languages.json computes median as data-driven default.
            with open(os.path.join(tmp, "languages.json"), "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "en": {"threshold": 0.02},
                        "es": {"threshold": 0.03},
                        "zh": {"threshold": 0.01},
                        "ja": {"threshold": 0.05},
                    },
                    f,
                )
            th_loaded, def_loaded = _load_lang_thresholds(tmp)
            self.assertEqual(len(th_loaded), 4)
            self.assertAlmostEqual(def_loaded, 0.025, places=6)

            # Discovery ignores backchannel* dirs when excluded and picks valid tokenizer+onnx dir.
            bc_dir = os.path.join(tmp, "backchannel-multi")
            eou_dir = os.path.join(tmp, "custom-turn-detector")
            os.makedirs(bc_dir)
            os.makedirs(eou_dir)
            for d in (bc_dir, eou_dir):
                open(os.path.join(d, "tokenizer.json"), "w").close()
                open(os.path.join(d, "model_q8.onnx"), "wb").close()

            found = _discover_model_dir("", candidates=(), search_roots=(tmp,), exclude_prefixes=("backchannel",))
            self.assertEqual(found, eou_dir)
            self.assertEqual(_discover_model_dir(bc_dir, candidates=()), bc_dir)

    def test_fuse_eou_probs_unfinalized_and_acoustic_incomplete_guard(self) -> None:
        from server import EOUFusionOptions, fuse_eou_probs

        # Unfinalized partial with low audio_prob must NOT be overridden by high text_prob.
        fused_partial = fuse_eou_probs(0.23, 0.93, True, EOUFusionOptions(asr_confidence=None, text_unfinalized=True))
        self.assertLessEqual(fused_partial, 0.45)

        # Very low text_prob (< 0.15) vetoes even at moderate confidence (e.g. 0.35).
        fused_incomplete_text = fuse_eou_probs(0.98, 0.03, True, EOUFusionOptions(asr_confidence=0.35, text_unfinalized=True))
        self.assertLessEqual(fused_incomplete_text, 0.25)

        # Finalized high-confidence text lifts moderate audio_prob cleanly with w_text=0.45.
        fused_final = fuse_eou_probs(0.65, 0.93, True, EOUFusionOptions(asr_confidence=0.95, text_unfinalized=False))
        self.assertGreater(fused_final, 0.75)

    def test_hybrid_skips_text_eou_on_unfinalized_partial_by_default(self) -> None:
        from server import BasePredictor, EOUFusionOptions, HybridEOUPredictor, fuse_eou_probs

        class _FakeAudio(BasePredictor):
            version = "fake-audio"
            sha256 = ""

            def __init__(self) -> None:
                self.calls = 0

            def predict(self, pcm16, agent_text, user_text, language, asr_confidence=None):
                self.calls += 1
                return 0.72, 0.72, 0.0

        class _CountingText:
            version = "fake-text"

            def __init__(self) -> None:
                self.calls = 0

            def predict_text(self, agent_text, user_text, language):
                self.calls += 1
                return 0.94

        audio = _FakeAudio()
        text = _CountingText()
        hybrid = HybridEOUPredictor(audio, text)  # type: ignore[arg-type]

        # 1. Initial unfinalized partial: runs audio only, skips 0.5B TextEOU.
        res1 = hybrid.predict_detailed(b"\x00\x00" * 320, "Hi", "Hello there", "en-US", text_unfinalized=True)
        self.assertEqual(audio.calls, 1)
        self.assertEqual(text.calls, 0)
        self.assertAlmostEqual(res1.eou_prob, 0.72, places=4)
        self.assertAlmostEqual(res1.audio_prob, 0.72, places=4)
        self.assertEqual(res1.text_prob, 0.0)

        # 2. Cached-audio partial re-eval: skips both audio and TextEOU (0 ms).
        res2 = hybrid.predict_with_cached_audio_detailed(0.72, "Hi", "Hello there friend", "en-US", text_unfinalized=True)
        self.assertEqual(audio.calls, 1)
        self.assertEqual(text.calls, 0)
        self.assertAlmostEqual(res2.eou_prob, 0.72, places=4)
        self.assertEqual(res2.text_prob, 0.0)

        # 3. Finalized transcript: runs TextEOU once, reusing cached audio_prob.
        res3 = hybrid.predict_with_cached_audio_detailed(
            0.72, "Hi", "Hello there friend.", "en-US", asr_confidence=0.95, text_unfinalized=False
        )
        self.assertEqual(audio.calls, 1)
        self.assertEqual(text.calls, 1)
        self.assertAlmostEqual(res3.text_prob, 0.94, places=4)
        self.assertAlmostEqual(
            res3.eou_prob,
            fuse_eou_probs(0.72, 0.94, True, EOUFusionOptions(asr_confidence=0.95, text_unfinalized=False)),
            places=4,
        )

        # 4. Explicit opt-in (text_on_partial=True, e.g. GPU deployments) invokes TextEOU on partial.
        hybrid_gpu = HybridEOUPredictor(audio, text, text_on_partial=True)  # type: ignore[arg-type]
        res4 = hybrid_gpu.predict_detailed(b"\x00\x00" * 320, "Hi", "Hello there", "en-US", text_unfinalized=True)
        self.assertEqual(text.calls, 2)
        self.assertAlmostEqual(res4.text_prob, 0.94, places=4)

    def test_hybrid_confidence_short_circuit_gating(self) -> None:
        from server import BasePredictor, HybridEOUPredictor

        class _ConfigurableAudio(BasePredictor):
            version = "fake-audio"
            sha256 = ""

            def __init__(self, prob: float) -> None:
                self.prob = prob
                self.calls = 0

            def predict(self, pcm16, agent_text, user_text, language, asr_confidence=None):
                self.calls += 1
                return self.prob, self.prob, 0.0

        class _CountingText:
            version = "fake-text"

            def __init__(self) -> None:
                self.calls = 0

            def predict_text(self, agent_text, user_text, language):
                self.calls += 1
                return 0.50

        audio = _ConfigurableAudio(0.95)
        text = _CountingText()
        hybrid = HybridEOUPredictor(audio, text, skip_low=0.15, skip_high=0.92)  # type: ignore[arg-type]

        # 1. High acoustic confidence on normal text skips 0.5B TextEOU.
        res_hi = hybrid.predict_detailed(b"\x00\x00" * 320, "Hi", "Sure, sounds good.", "en-US")
        self.assertEqual(text.calls, 0)
        self.assertAlmostEqual(res_hi.eou_prob, 0.95, places=4)
        self.assertEqual(res_hi.text_prob, 0.0)

        # 2. Trailing digits bypass high-confidence short-circuit so TextEOU can veto mid-number pauses.
        res_digits = hybrid.predict_detailed(b"\x00\x00" * 320, "Hi", "My phone is 138", "zh-CN")
        self.assertEqual(text.calls, 1)
        self.assertAlmostEqual(res_digits.text_prob, 0.50, places=4)

        # 3. Low acoustic confidence skips 0.5B TextEOU (both direct and cached-audio paths).
        audio.prob = 0.10
        res_lo = hybrid.predict_detailed(b"\x00\x00" * 320, "Hi", "I want to", "en-US")
        self.assertEqual(text.calls, 1)
        self.assertAlmostEqual(res_lo.eou_prob, 0.10, places=4)

        res_cached = hybrid.predict_with_cached_audio_detailed(0.96, "Hi", "All done.", "en-US")
        self.assertEqual(text.calls, 1)
        self.assertAlmostEqual(res_cached.eou_prob, 0.96, places=4)

        # 4. Disabling gating (skip_low=0.0, skip_high=1.0) always invokes TextEOU in parallel.
        audio.prob = 0.96
        hybrid_no_gate = HybridEOUPredictor(audio, text, skip_low=0.0, skip_high=1.0)  # type: ignore[arg-type]
        res_full = hybrid_no_gate.predict_detailed(b"\x00\x00" * 320, "Hi", "Sure, sounds good.", "en-US")
        self.assertEqual(text.calls, 2)
        self.assertAlmostEqual(res_full.text_prob, 0.50, places=4)

    def test_unified_semantic_onnx_adapter_dual_head(self) -> None:
        import threading
        from server import (
            BasePredictor,
            HybridEOUPredictor,
            UnifiedSemanticONNXAdapter,
            UniversalBackchannelClassifier,
            _resolve_dual_output_indices,
        )

        self.assertEqual(_resolve_dual_output_indices(["eou_logits", "bc_logits"]), (0, 1))
        self.assertEqual(_resolve_dual_output_indices(["bc_logits", "eou_logits"]), (1, 0))
        self.assertEqual(_resolve_dual_output_indices(["out0", "out1"]), (0, 1))

        class _FakeTok:
            class _Enc:
                def __init__(self, ids):
                    self.ids = ids

            def __init__(self):
                self.seen = []

            def encode(self, text):
                self.seen.append(text)
                return self._Enc([1, 2, 3, 4])

        class _FakeDualSess:
            def __init__(self, eou_logit, bc_logit):
                self.eou_logit = eou_logit
                self.bc_logit = bc_logit
                self.calls = 0

            def run(self, _out, _feeds):
                self.calls += 1
                return [[self.eou_logit], [self.bc_logit]]

        class _FakeScalar:
            ndim = 0

            def __init__(self, val):
                self._val = float(val)

            def __float__(self):
                return self._val

        class _FakeNP:
            int64 = int

            @staticmethod
            def array(data, dtype=None):
                return data

            @staticmethod
            def ones_like(data, dtype=None):
                return [[1 for _ in row] for row in data]

            @staticmethod
            def zeros_like(data, dtype=None):
                return [[0 for _ in row] for row in data]

            @staticmethod
            def squeeze(data):
                while isinstance(data, list) and len(data) == 1:
                    data = data[0]
                return _FakeScalar(data)

        adapter = UnifiedSemanticONNXAdapter.__new__(UnifiedSemanticONNXAdapter)
        adapter._np = _FakeNP()
        adapter._lock = threading.Lock()
        adapter._tokenizer = _FakeTok()
        adapter._input_names = ["input_ids", "attention_mask"]
        adapter._eou_out_idx = 0
        adapter._bc_out_idx = 1
        adapter._lang_thresholds = {}
        adapter._default_threshold = 0.5
        adapter._use_calibration = False
        adapter._fallback = UniversalBackchannelClassifier(escape_phrases=["stop", "停下"])
        adapter.version = "unified-semantic/model_q8.onnx"
        adapter.languages = ["multi"]

        # 1. EOU head normalizes NFKC full-width digits & strips punctuation, feeds HybridEOUPredictor.
        adapter._sess = _FakeDualSess(eou_logit=-3.0, bc_logit=2.5)
        eou_p = adapter.predict_text("请报一下手机号。", "我的手机号是１３８。", "zh-CN")
        self.assertLess(eou_p, 0.10)
        self.assertIn("138", adapter._tokenizer.seen[-1])
        self.assertNotIn("。", adapter._tokenizer.seen[-1])

        class _FixedAudio(BasePredictor):
            version = "fake-audio"
            sha256 = ""

            def predict(self, pcm16, agent_text, user_text, language, asr_confidence=None):
                return 0.85, 0.85, 0.0

        hybrid = HybridEOUPredictor(_FixedAudio(), adapter)  # type: ignore[arg-type]
        res = hybrid.predict_detailed(b"\x00\x00" * 320, "请报一下手机号。", "我的手机号是138", "zh-CN", asr_confidence=0.95)
        self.assertLessEqual(res.eou_prob, 0.25)

        # 2. Backchannel head on the SAME adapter distinguishes short ZH interruption vs continuer.
        adapter._sess = _FakeDualSess(eou_logit=0.0, bc_logit=-3.0)
        is_bc, conf, label = adapter.classify("不对", 320, [], "zh-CN", agent_text="好的，我帮您订明天的票。")
        self.assertFalse(is_bc)
        self.assertGreater(conf, 0.90)
        self.assertEqual(label, "interruption")

        adapter._sess = _FakeDualSess(eou_logit=0.0, bc_logit=3.0)
        is_bc, conf, label = adapter.classify("好的", 320, [], "zh-CN", agent_text="接下来为您核对订单。")
        self.assertTrue(is_bc)
        self.assertGreater(conf, 0.90)
        self.assertEqual(label, "backchannel")

        # 3. Escape phrase and long utterances still short-circuit without calling ONNX.
        adapter._sess = _FakeDualSess(eou_logit=0.0, bc_logit=3.0)
        is_bc, _, label = adapter.classify("停下", 280, [], "zh-CN")
        self.assertEqual(adapter._sess.calls, 0)
        self.assertFalse(is_bc)
        self.assertEqual(label, "escape_keyword")

        # 4. Binary log-odds calibration centers threshold at 0.5 without capping high probabilities.
        from server import _calibrate_binary_prob

        self.assertAlmostEqual(_calibrate_binary_prob(0.73, 0.50), 0.73, places=5)
        self.assertAlmostEqual(_calibrate_binary_prob(0.55, 0.55), 0.50, places=5)
        self.assertGreater(_calibrate_binary_prob(0.95, 0.55), 0.90)
        self.assertLess(_calibrate_binary_prob(0.05, 0.55), 0.05)

        adapter._lang_thresholds = {"zh": 0.55, "en": 0.43}
        adapter._default_threshold = 0.50
        adapter._use_calibration = True
        adapter._sess = _FakeDualSess(eou_logit=3.0, bc_logit=0.0)  # raw_p ≈ 0.9526
        self.assertGreater(adapter.predict_text("", "今天天气不错。", "zh-CN"), 0.90)
        self.assertGreater(adapter.predict_text("", "How are you today?", "en-US"), 0.95)

        # 5. HybridEOUPredictor auto-disables skip_low (0.0) and sets veto_thresh=0.15
        #    for compact UnifiedSemanticONNXAdapter so low acoustic prosody (e.g. stuttered
        #    complete sentence) still invokes semantic EOU and lifts finalized complete text.
        self.assertEqual(hybrid._skip_low, 0.0)
        self.assertEqual(hybrid._veto_thresh, 0.15)
        res_low_audio = hybrid.predict_with_cached_audio_detailed(
            0.13,
            "What do you think?",
            "Yeah. But but but I think it's dangerous.",
            "en-US",
            asr_confidence=0.95,
            text_unfinalized=False,
        )
        self.assertGreater(res_low_audio.text_prob, 0.90)
        self.assertGreater(res_low_audio.eou_prob, 0.70)

        # 6. Trailing ellipsis ("..." / "…") suppresses the 0.70 strong-completion boost.
        res_ellipsis = hybrid.predict_with_cached_audio_detailed(
            0.02,
            "How can I help?",
            "Okay. Do you want me... My phone numb...",
            "en-US",
            asr_confidence=0.95,
            text_unfinalized=False,
        )
        self.assertLess(res_ellipsis.eou_prob, 0.50)


class TestMetricsAndMultiWorker(unittest.TestCase):
    def test_parse_worker_count_and_thread_scaling(self) -> None:
        from server import _parse_worker_count, _resolve_threads

        self.assertEqual(_parse_worker_count(""), 1)
        self.assertEqual(_parse_worker_count("0"), 1)
        self.assertEqual(_parse_worker_count("-3"), 1)
        self.assertEqual(_parse_worker_count("invalid"), 1)
        self.assertEqual(_parse_worker_count("4"), 4)
        self.assertGreaterEqual(_resolve_threads("SMART_TURN_THREADS", parallel_models=1, workers=4), 1)

    def test_metrics_endpoint_prometheus_exposition(self) -> None:
        import http.client
        import json
        import threading
        from server import (
            HeuristicBackchannelClassifier,
            HeuristicPredictor,
            PROM_CONTENT_TYPE,
            ThreadingTCPHTTPServer,
            WorkerState,
            make_handler,
        )

        state = WorkerState(HeuristicPredictor(), HeuristicBackchannelClassifier())
        srv = ThreadingTCPHTTPServer(("127.0.0.1", 0), make_handler(state))
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            conn.request("GET", "/healthz")
            r = conn.getresponse()
            self.assertEqual(r.status, 200)
            r.read()

            body = json.dumps({"user_text": "今天天气不错。", "language": "zh-CN"}).encode("utf-8")
            conn.request("POST", "/v1/predict_turn", body=body, headers={"Content-Type": "application/json"})
            r = conn.getresponse()
            self.assertEqual(r.status, 200)
            r.read()

            bc_body = json.dumps({"text": "嗯嗯", "speech_ms": 250, "language": "zh-CN"}).encode("utf-8")
            conn.request("POST", "/v1/classify_backchannel", body=bc_body, headers={"Content-Type": "application/json"})
            r = conn.getresponse()
            self.assertEqual(r.status, 200)
            r.read()

            conn.request("GET", "/does-not-exist")
            r = conn.getresponse()
            self.assertEqual(r.status, 404)
            r.read()

            conn.request("GET", "/metrics")
            r = conn.getresponse()
            self.assertEqual(r.status, 200)
            self.assertEqual(r.getheader("Content-Type"), PROM_CONTENT_TYPE)
            metrics_text = r.read().decode("utf-8")
            conn.close()

            self.assertIn("# TYPE voxflow_infer_inflight_requests gauge", metrics_text)
            self.assertIn("voxflow_infer_inflight_requests 0", metrics_text)
            self.assertIn('voxflow_infer_requests_total{endpoint="/healthz",status="200"} 1', metrics_text)
            self.assertIn('voxflow_infer_requests_total{endpoint="/v1/predict_turn",status="200"} 1', metrics_text)
            self.assertIn('voxflow_infer_requests_total{endpoint="/v1/classify_backchannel",status="200"} 1', metrics_text)
            self.assertIn('voxflow_infer_requests_total{endpoint="/does-not-exist",status="404"} 1', metrics_text)
            self.assertIn('# TYPE voxflow_infer_duration_ms histogram', metrics_text)
            self.assertIn('voxflow_infer_duration_ms_bucket{endpoint="/v1/predict_turn",le="+Inf"} 1', metrics_text)
            self.assertIn('voxflow_infer_duration_ms_count{endpoint="/v1/predict_turn"} 1', metrics_text)
            self.assertIn('voxflow_infer_duration_ms_sum{endpoint="/v1/predict_turn"}', metrics_text)
            self.assertIn('# TYPE voxflow_infer_queue_wait_ms histogram', metrics_text)
            self.assertIn('voxflow_infer_queue_wait_ms_count{endpoint="/v1/predict_turn"} 1', metrics_text)
        finally:
            srv.shutdown()
            srv.server_close()
            t.join(timeout=2)

    def test_multi_worker_tcp_reuseport(self) -> None:
        import http.client
        import json
        import os
        import signal
        import socket
        import subprocess
        import sys
        import time

        # Find an available TCP port on localhost.
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]

        env = os.environ.copy()
        env["INFER_TCP_ADDR"] = f"127.0.0.1:{port}"
        env["INFER_WORKERS"] = "2"
        env["INFER_BACKEND"] = "heuristic"
        server_py = os.path.join(os.path.dirname(os.path.abspath(__file__)), "server.py")

        proc = subprocess.Popen(
            [sys.executable, server_py],
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        try:
            ready = False
            deadline = time.monotonic() + 10.0
            while time.monotonic() < deadline:
                try:
                    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=1)
                    conn.request("GET", "/healthz")
                    resp = conn.getresponse()
                    data = json.loads(resp.read().decode("utf-8"))
                    conn.close()
                    if resp.status == 200 and data.get("ok"):
                        ready = True
                        break
                except OSError:
                    time.sleep(0.1)
            self.assertTrue(ready, "multi-worker TCP server did not become ready in time")

            for _ in range(4):
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=2)
                body = json.dumps({"user_text": "hello there.", "language": "en-US"}).encode("utf-8")
                conn.request("POST", "/v1/predict_turn", body=body, headers={"Content-Type": "application/json"})
                resp = conn.getresponse()
                self.assertEqual(resp.status, 200)
                payload = json.loads(resp.read().decode("utf-8"))
                self.assertIn("eou_prob", payload)
                conn.close()
        finally:
            proc.send_signal(signal.SIGTERM)
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=2)
            if proc.stderr is not None:
                proc.stderr.close()

    def test_multi_worker_uds_pool(self) -> None:
        import json
        import os
        import signal
        import socket
        import subprocess
        import sys
        import tempfile
        import time

        with tempfile.TemporaryDirectory() as tmpdir:
            sock_path = os.path.join(tmpdir, "infer.sock")
            env = os.environ.copy()
            env.pop("INFER_TCP_ADDR", None)
            env["INFER_SOCKET"] = sock_path
            env["INFER_WORKERS"] = "2"
            env["INFER_BACKEND"] = "heuristic"
            server_py = os.path.join(os.path.dirname(os.path.abspath(__file__)), "server.py")

            proc = subprocess.Popen(
                [sys.executable, server_py],
                env=env,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
            try:
                ready = False
                deadline = time.monotonic() + 10.0
                while time.monotonic() < deadline:
                    if os.path.exists(sock_path):
                        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                        try:
                            s.connect(sock_path)
                            s.sendall(b"GET /healthz HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
                            raw = b""
                            while True:
                                chunk = s.recv(4096)
                                if not chunk:
                                    break
                                raw += chunk
                            if b"200 OK" in raw and b'"ok": true' in raw:
                                ready = True
                                break
                        except OSError:
                            pass
                        finally:
                            s.close()
                    time.sleep(0.1)
                self.assertTrue(ready, "multi-worker UDS pool did not become ready in time")

                # Send several requests over the UDS pool to exercise round-robin forwarding.
                req_body = json.dumps({"user_text": "好的再见", "language": "zh-CN"}).encode("utf-8")
                http_req = (
                    b"POST /v1/predict_turn HTTP/1.1\r\n"
                    b"Host: localhost\r\n"
                    b"Content-Type: application/json\r\n"
                    + f"Content-Length: {len(req_body)}\r\n".encode("ascii")
                    + b"Connection: close\r\n\r\n"
                    + req_body
                )
                for _ in range(4):
                    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                    try:
                        s.connect(sock_path)
                        s.sendall(http_req)
                        raw = b""
                        while True:
                            chunk = s.recv(4096)
                            if not chunk:
                                break
                            raw += chunk
                    finally:
                        s.close()
                    self.assertIn(b"200 OK", raw)
                    self.assertIn(b'"eou_prob"', raw)
            finally:
                proc.send_signal(signal.SIGTERM)
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=2)
                if proc.stderr is not None:
                    proc.stderr.close()

    def test_make_ort_session_options_cpu_mem_arena_toggle(self) -> None:
        import os
        from types import SimpleNamespace
        from server import _make_ort_session_options

        class FakeSessionOptions:
            intra_op_num_threads = 0
            inter_op_num_threads = 0
            enable_cpu_mem_arena = True
            graph_optimization_level = None

        fake_ort = SimpleNamespace(
            SessionOptions=FakeSessionOptions,
            GraphOptimizationLevel=SimpleNamespace(ORT_ENABLE_ALL="ALL"),
        )
        prev = os.environ.get("INFER_ORT_CPU_MEM_ARENA")
        prev_st = os.environ.get("SMART_TURN_ORT_CPU_MEM_ARENA")
        try:
            os.environ.pop("INFER_ORT_CPU_MEM_ARENA", None)
            os.environ.pop("SMART_TURN_ORT_CPU_MEM_ARENA", None)
            opts = _make_ort_session_options(fake_ort, "TEST_THREADS", parallel_models=1, workers=1)
            self.assertFalse(opts.enable_cpu_mem_arena)
            self.assertEqual(opts.graph_optimization_level, "ALL")
            self.assertEqual(opts.inter_op_num_threads, 1)
            self.assertGreaterEqual(opts.intra_op_num_threads, 1)

            os.environ["INFER_ORT_CPU_MEM_ARENA"] = "1"
            opts_on = _make_ort_session_options(fake_ort, "TEST_THREADS", parallel_models=1, workers=1)
            self.assertTrue(opts_on.enable_cpu_mem_arena)

            os.environ.pop("INFER_ORT_CPU_MEM_ARENA", None)
            opts_default_on = _make_ort_session_options(
                fake_ort,
                "SMART_TURN_THREADS",
                parallel_models=1,
                workers=1,
                default_arena=True,
                arena_env_var="SMART_TURN_ORT_CPU_MEM_ARENA",
            )
            self.assertTrue(opts_default_on.enable_cpu_mem_arena)
            os.environ["SMART_TURN_ORT_CPU_MEM_ARENA"] = "0"
            opts_override_off = _make_ort_session_options(
                fake_ort,
                "SMART_TURN_THREADS",
                parallel_models=1,
                workers=1,
                default_arena=True,
                arena_env_var="SMART_TURN_ORT_CPU_MEM_ARENA",
            )
            self.assertFalse(opts_override_off.enable_cpu_mem_arena)
        finally:
            if prev is None:
                os.environ.pop("INFER_ORT_CPU_MEM_ARENA", None)
            else:
                os.environ["INFER_ORT_CPU_MEM_ARENA"] = prev
            if prev_st is None:
                os.environ.pop("SMART_TURN_ORT_CPU_MEM_ARENA", None)
            else:
                os.environ["SMART_TURN_ORT_CPU_MEM_ARENA"] = prev_st

    def test_fast_whisper_log_mel_matches_reference(self) -> None:
        try:
            import numpy as np
        except ImportError:
            self.skipTest("numpy not installed")
        from server import _mel_filterbank_whisper, _whisper_log_mel

        filters = _mel_filterbank_whisper(np)
        rng = np.random.default_rng(42)
        for length in (16000 * 2, 16000 * 8):
            audio = rng.uniform(-0.5, 0.5, size=length).astype(np.float32)
            got = _whisper_log_mel(np, audio, filters)

            # Reference full-window Whisper log-mel computation.
            padded = np.zeros(128000, dtype=np.float32)
            padded[-len(audio):] = audio
            n_fft, hop = 400, 160
            pad = n_fft // 2
            ref_pad = np.pad(padded, (pad, pad), mode="reflect")
            strides = (ref_pad.strides[0] * hop, ref_pad.strides[0])
            frames = np.lib.stride_tricks.as_strided(ref_pad, shape=(800, n_fft), strides=strides)
            window = (0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(n_fft, dtype=np.float32) / n_fft)).astype(np.float32)
            spec = np.fft.rfft(frames * window[None, :], axis=1)
            mag = (spec.real * spec.real + spec.imag * spec.imag).astype(np.float32).T
            mel = filters @ mag
            log_spec = np.log10(np.maximum(mel, np.float32(1e-10)))
            log_spec = np.maximum(log_spec, log_spec.max() - np.float32(8.0))
            ref = ((log_spec + np.float32(4.0)) * np.float32(0.25)).astype(np.float32)[None, :, :]

            self.assertEqual(got.shape, (1, 80, 800))
            max_diff = float(np.max(np.abs(got - ref)))
            self.assertLess(max_diff, 1e-5, f"log-mel diff too high ({max_diff}) for len={length}")

    def test_idle_immediate_batcher_coalesces_without_idle_delay(self) -> None:
        try:
            import numpy as np
        except ImportError:
            self.skipTest("numpy not installed")
        import threading
        import time
        from server import _IdleImmediateBatcher

        batches_seen: list[int] = []
        first_started = threading.Event()
        release_first = threading.Event()

        def _run_batch(stacked):
            batches_seen.append(int(stacked.shape[0]))
            if len(batches_seen) == 1:
                first_started.set()
                release_first.wait(timeout=2.0)
            return stacked[:, 0] * 10.0

        batcher = _IdleImmediateBatcher(_run_batch, np, max_batch=8)
        results: dict[int, tuple[float, int, float]] = {}

        # First request runs immediately when idle.
        t0 = threading.Thread(
            target=lambda: results.__setitem__(0, batcher.submit(np.array([[1.0]], dtype=np.float32)))
        )
        t0.start()
        self.assertTrue(first_started.wait(timeout=1.0))

        # Concurrent arrivals while busy coalesce into a single follow-up batch.
        threads = []
        for idx in range(1, 5):
            t = threading.Thread(
                target=lambda i=idx: results.__setitem__(
                    i, batcher.submit(np.array([[float(i + 1)]], dtype=np.float32))
                )
            )
            t.start()
            threads.append(t)
        time.sleep(0.03)
        release_first.set()
        t0.join(timeout=2.0)
        for t in threads:
            t.join(timeout=2.0)

        self.assertEqual(batches_seen[0], 1)
        self.assertEqual(sum(batches_seen), 5)
        self.assertGreaterEqual(max(batches_seen[1:]), 2)
        for idx in range(5):
            val, bsz, _wait_ms = results[idx]
            self.assertAlmostEqual(val, float((idx + 1) * 10), places=5)
            self.assertGreaterEqual(bsz, 1)

    def test_infer_role_bc_and_semantic_concurrency_resolution(self) -> None:
        import os
        from server import _resolve_semantic_concurrency, build_worker_models

        old_conc = os.environ.get("UNIFIED_SEMANTIC_CONCURRENCY")
        old_role = os.environ.get("INFER_ROLE")
        old_backend = os.environ.get("INFER_BACKEND")
        try:
            os.environ.pop("UNIFIED_SEMANTIC_CONCURRENCY", None)
            self.assertEqual(_resolve_semantic_concurrency(workers=2), 1)
            self.assertGreaterEqual(_resolve_semantic_concurrency(workers=1), 1)
            os.environ["UNIFIED_SEMANTIC_CONCURRENCY"] = "3"
            self.assertEqual(_resolve_semantic_concurrency(workers=2), 3)

            os.environ["INFER_ROLE"] = "bc"
            os.environ["INFER_BACKEND"] = "heuristic"
            pred, bc = build_worker_models(workers=1)
            self.assertEqual(pred.name, "voxflow-eou-universal")
            self.assertIsNotNone(bc)
        finally:
            for k, v in (
                ("UNIFIED_SEMANTIC_CONCURRENCY", old_conc),
                ("INFER_ROLE", old_role),
                ("INFER_BACKEND", old_backend),
            ):
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v

    def test_pair_token_budget_preserves_user_words_on_long_chinese_agent_text(self) -> None:
        from server import _encode_pair_token_ids

        class _CharTok:
            class _Enc:
                def __init__(self, ids):
                    self.ids = ids

            def encode(self, text: str, add_special_tokens: bool = True):
                body = [ord(ch) for ch in text]
                if add_special_tokens:
                    return self._Enc([101] + body + [102])
                return self._Enc(body)

        tok = _CharTok()
        long_zh_agent = "您好，我是智能语音客服助手，关于您刚才咨询的订单配送进度和售后政策我已经为您查询到了最新物流轨迹，目前包裹已到达当地分拨中心预计今天下午派送，请您保持手机畅通，请问还有其他需要我帮您处理的吗？" * 2
        user_eou = "我的手机号是一三八"
        user_bc = "好的谢谢"

        # EOU (128 tokens): user text + [SEP] + special affixes must survive intact.
        eou_ids = _encode_pair_token_ids(tok, long_zh_agent[:200], user_eou, max_tokens=128)
        self.assertLessEqual(len(eou_ids), 128)
        self.assertEqual(eou_ids[0], 101)
        self.assertEqual(eou_ids[-1], 102)
        eou_decoded = "".join(chr(x) for x in eou_ids[1:-1])
        self.assertTrue(eou_decoded.endswith(f" [SEP] {user_eou}"), eou_decoded)

        # BC (64 tokens): 120-char Chinese agent must be trimmed from the start, keeping user words.
        bc_ids = _encode_pair_token_ids(tok, long_zh_agent[:120], user_bc, max_tokens=64)
        self.assertLessEqual(len(bc_ids), 64)
        self.assertEqual(bc_ids[0], 101)
        self.assertEqual(bc_ids[-1], 102)
        bc_decoded = "".join(chr(x) for x in bc_ids[1:-1])
        self.assertTrue(bc_decoded.endswith(f" [SEP] {user_bc}"), bc_decoded)


if __name__ == "__main__":
    unittest.main()

