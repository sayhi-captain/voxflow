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


if __name__ == "__main__":
    unittest.main()
