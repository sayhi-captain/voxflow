import unittest

from server import HeuristicPredictor, _sigmoid, _trim_even_pcm16


class TestHeuristicPredictor(unittest.TestCase):
    def setUp(self) -> None:
        self.p = HeuristicPredictor()

    def test_chinese_hesitation_low_prob(self) -> None:
        eou, _, txt = self.p.predict(b"", "", "嗯那个", "zh-CN")
        self.assertLess(txt, 0.3)
        self.assertLess(eou, 0.4)

    def test_chinese_terminal_high_prob(self) -> None:
        eou, _, txt = self.p.predict(b"", "", "好的再见", "zh-CN")
        self.assertGreater(txt, 0.8)
        self.assertGreater(eou, 0.75)

    def test_digit_dictation_low_prob(self) -> None:
        eou, _, txt = self.p.predict(b"", "", "我的手机号是138", "zh-CN")
        self.assertLess(txt, 0.25)
        self.assertLess(eou, 0.35)

    def test_punctuated_digit_and_hesitation_stay_low_prob(self) -> None:
        for text in ("我的手机号是138。", "code is 1234.", "uh.", "well.", "嗯。"):
            eou, _, txt = self.p.predict(b"", "", text, "zh-CN")
            self.assertLess(txt, 0.25, f"expected low prob for {text!r}, got {txt}")
            self.assertLess(eou, 0.4, f"expected low eou for {text!r}, got {eou}")

    def test_punctuated_complete_sentence_high_prob(self) -> None:
        eou, _, txt = self.p.predict(b"", "", "今天天气不错。", "zh-CN")
        self.assertGreater(txt, 0.8)
        self.assertGreater(eou, 0.7)

    def test_sigmoid_and_even_pcm_trim(self) -> None:
        self.assertAlmostEqual(_sigmoid(0.0), 0.5, places=6)
        self.assertGreaterEqual(_sigmoid(-1000.0), 0.0)
        self.assertLessEqual(_sigmoid(1000.0), 1.0)
        self.assertEqual(len(_trim_even_pcm16(b"\x01\x02\x03")), 2)

    def test_backchannel_recognizes_deepgram_mhmm(self) -> None:
        from server import HeuristicBackchannelClassifier

        clf = HeuristicBackchannelClassifier()
        for txt in ("Mhmm.", "mmhmm", "uhhuh"):
            is_bc, conf, label = clf.classify(txt, 350, [], "en-US")
            self.assertTrue(is_bc, f"expected backchannel for {txt!r}")
            self.assertGreaterEqual(conf, 0.85)
            self.assertEqual(label, "backchannel")

    def test_hybrid_eou_calibration_and_semantic_veto(self) -> None:
        from server import _calibrate_eou_prob, _normalize_eou_text, fuse_eou_probs

        self.assertEqual(_normalize_eou_text("Yeah. I feel."), "yeah i feel")
        self.assertAlmostEqual(_calibrate_eou_prob(0.011, 0.011), 0.5, places=4)
        self.assertLess(_calibrate_eou_prob(0.001, 0.011), 0.15)
        self.assertGreater(_calibrate_eou_prob(0.15, 0.011), 0.90)

        # Semantic incomplete veto overrides high acoustic score.
        self.assertLessEqual(fuse_eou_probs(0.95, 0.10, True), 0.25)
        # Complete semantics + decent acoustic yields high fused probability.
        self.assertGreater(fuse_eou_probs(0.80, 0.92, True), 0.85)
        # No text falls back directly to audio_prob.
        self.assertAlmostEqual(fuse_eou_probs(0.73, 0.0, False), 0.73, places=4)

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
        eou, ap, tp = hybrid.predict_with_cached_audio(0.80, "Hi", "Hello. Nice to meet you.", "en-US")
        self.assertAlmostEqual(ap, 0.80, places=4)
        self.assertAlmostEqual(tp, 0.95, places=4)
        self.assertAlmostEqual(eou, fuse_eou_probs(0.80, 0.95, True), places=4)
        self.assertEqual(hybrid.last_audio_infer_ms, 0)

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


if __name__ == "__main__":
    unittest.main()
