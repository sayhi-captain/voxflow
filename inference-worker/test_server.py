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


if __name__ == "__main__":
    unittest.main()
