#!/usr/bin/env python3
"""Unit tests for Phase 6 Slice 6.2 offline data & LLM API labeling pipeline."""

from __future__ import annotations

import json
import math
import os
import sys
import tempfile
import unittest

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from label_llm_api import LLMAPILabeler, parse_json_label, parse_logprobs_prob, run_batch_labeling  # noqa: E402
from schema import (  # noqa: E402
    SemanticSample,
    filter_leakage,
    load_forbidden_texts,
    normalize_eou_text,
    read_jsonl,
    write_jsonl,
)
from synth_data import (  # noqa: E402
    assign_splits,
    generate_backchannel_contrast_samples,
    generate_dictation_samples,
    truncate_open_dialogues,
)


class TestPhase6SchemaAndSynth(unittest.TestCase):
    def test_normalization_and_leakage_guard(self) -> None:
        self.assertEqual(normalize_eou_text("  Hello，World!! "), "hello world")
        self.assertEqual(normalize_eou_text("我的手机号是１３８。"), "我的手机号是138")

        with tempfile.TemporaryDirectory() as tmp:
            ann_path = os.path.join(tmp, "sample.json")
            with open(ann_path, "w", encoding="utf-8") as f:
                json.dump({"transcript": "Hello, world!"}, f)
            forbidden = load_forbidden_texts([tmp])
            self.assertIn("hello world", forbidden)

            samples = [
                SemanticSample(task="eou", agent_text="Hi", user_text="Hello world.", lang="en-US", label=1),
                SemanticSample(task="eou", agent_text="Hi", user_text="Different turn", lang="en-US", label=1),
            ]
            kept, dropped = filter_leakage(samples, forbidden)
            self.assertEqual(dropped, 1)
            self.assertEqual(len(kept), 1)
            self.assertEqual(kept[0].user_text, "Different turn")

    def test_dictation_and_bc_synthesis_are_deterministic_and_balanced(self) -> None:
        d1 = generate_dictation_samples(40, seed=7)
        d2 = generate_dictation_samples(40, seed=7)
        self.assertEqual([s.id for s in d1], [s.id for s in d2])
        self.assertEqual(len(d1), 40)
        self.assertTrue(any(s.label == 0 for s in d1))
        self.assertTrue(any(s.label == 1 for s in d1))

        bc = generate_backchannel_contrast_samples(50, seed=7)
        self.assertEqual(len(bc), 100)
        self.assertEqual(sum(1 for s in bc if s.label == 1), 50)
        self.assertEqual(sum(1 for s in bc if s.label == 0), 50)

        split_samples = assign_splits(d1 + bc, val_ratio=0.1, seed=7)
        self.assertTrue(any(s.split == "val" for s in split_samples))
        self.assertTrue(any(s.split == "train" for s in split_samples))

    def test_open_dialogue_truncation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            dlg_path = os.path.join(tmp, "dlgs.jsonl")
            with open(dlg_path, "w", encoding="utf-8") as f:
                f.write(json.dumps({"agent_text": "Hi", "user_text": "I want to reschedule my flight tomorrow", "lang": "en-US"}) + "\n")
                f.write(json.dumps({"agent_text": "你好", "user_text": "我想把明天的预约改到下午三点", "lang": "zh-CN"}) + "\n")
            out = truncate_open_dialogues(dlg_path, seed=42)
            self.assertEqual(len(out), 4)
            self.assertEqual(sum(1 for s in out if s.label == 0), 2)
            self.assertEqual(sum(1 for s in out if s.label == 1), 2)


class TestPhase6LLMAPILabeler(unittest.TestCase):
    def test_parse_logprobs_and_json_fallback(self) -> None:
        resp = {
            "choices": [
                {
                    "logprobs": {
                        "content": [
                            {
                                "token": "1",
                                "top_logprobs": [
                                    {"token": "1", "logprob": math.log(0.8)},
                                    {"token": "0", "logprob": math.log(0.2)},
                                ],
                            }
                        ]
                    }
                }
            ]
        }
        p = parse_logprobs_prob(resp)
        self.assertIsNotNone(p)
        self.assertAlmostEqual(p, 0.8, places=4)

        lbl, jp = parse_json_label('```json\n{"label": 0, "prob": 0.12}\n```')
        self.assertEqual(lbl, 0)
        self.assertAlmostEqual(jp, 0.12, places=4)

    def test_batch_labeling_resume_and_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            in_path = os.path.join(tmp, "in.jsonl")
            out_path = os.path.join(tmp, "out.jsonl")
            samples = [
                SemanticSample(task="eou", agent_text="Hi", user_text="my code is 12", lang="en-US"),
                SemanticSample(task="bc", agent_text="Reading bill", user_text="不对", lang="zh-CN"),
            ]
            write_jsonl(in_path, samples)

            calls = {"count": 0}

            def _fake_post(_url, _headers, payload, _timeout):
                calls["count"] += 1
                if payload.get("logprobs"):
                    # Simulate a provider without logprobs support -> auto fallback to JSON mode.
                    return {"choices": [{"message": {"content": "0"}}]}
                user_text = payload["messages"][1]["content"]
                if "不对" in user_text:
                    return {"choices": [{"message": {"content": '{"label": 0, "prob": 0.06}'}}]}
                return {"choices": [{"message": {"content": '{"label": 0, "prob": 0.15}'}}]}

            labeler = LLMAPILabeler(
                base_url="http://fake-llm.local/v1",
                model="qwen2.5-14b-instruct",
                api_key="test-key",
                mode="auto",
                http_post=_fake_post,
            )
            labeled, skipped, failed = run_batch_labeling(in_path, out_path, labeler, concurrency=2, resume=True)
            self.assertEqual((labeled, skipped, failed), (2, 0, 0))
            out_records = list(read_jsonl(out_path))
            self.assertEqual(len(out_records), 2)
            self.assertTrue(all(r.label == 0 and r.soft_prob is not None and r.soft_prob < 0.2 for r in out_records))

            # Second run with resume=True must skip both already-labeled IDs with zero API calls.
            prev_calls = calls["count"]
            labeled2, skipped2, failed2 = run_batch_labeling(in_path, out_path, labeler, concurrency=2, resume=True)
            self.assertEqual((labeled2, skipped2, failed2), (0, 2, 0))
            self.assertEqual(calls["count"], prev_calls)

    def test_ramc_and_crosswoz_extractors(self) -> None:
        import zipfile
        from ingest_open_corpora import extract_crosswoz_samples, extract_ramc_samples

        with tempfile.TemporaryDirectory() as tmp:
            ramc_dir = os.path.join(tmp, "TXT")
            os.makedirs(ramc_dir)
            ramc_txt = os.path.join(ramc_dir, "CTS-CN-001.txt")
            with open(ramc_txt, "w", encoding="utf-8") as f:
                f.write("[0.000,3.200]\tG01\tF,Beijing\t我昨天去看了那部新上映的电影觉得特别好看\n")
                f.write("[1.400,1.900]\tG02\tM,Beijing\t嗯嗯对\n")
                f.write("[3.400,5.200]\tG01\tF,Beijing\t然后我就推荐给身边好几个朋友了\n")
                f.write("[4.900,6.500]\tG02\tM,Beijing\t不对你说的不是上个月那部吧\n")
                f.write("[6.800,8.200]\tG02\tM,Beijing\t我记得那部已经下映了\n")
            ramc_samples = extract_ramc_samples(ramc_dir, max_bc=20, max_eou=20, seed=7)
            bc_pos = [s for s in ramc_samples if s.task == "bc" and s.label == 1]
            bc_neg = [s for s in ramc_samples if s.task == "bc" and s.label == 0]
            self.assertTrue(any(s.user_text == "嗯嗯对" for s in bc_pos))
            self.assertTrue(any("不对" in s.user_text for s in bc_neg))

            cz_zip = os.path.join(tmp, "data.zip")
            with zipfile.ZipFile(cz_zip, "w") as zf:
                zf.writestr(
                    "train.json",
                    json.dumps(
                        {
                            "dial_1": {
                                "messages": [
                                    {"role": "sys", "content": "您好，请问有什么可以帮您？"},
                                    {"role": "usr", "content": "帮我找一家故宫附近评分四点五以上的酒店。"},
                                ]
                            }
                        },
                        ensure_ascii=False,
                    ),
                )
            cz_samples = extract_crosswoz_samples(cz_zip, max_eou=10, seed=7)
            self.assertEqual(len(cz_samples), 2)
            self.assertEqual(sum(1 for s in cz_samples if s.label == 1), 1)
            self.assertEqual(sum(1 for s in cz_samples if s.label == 0), 1)

    def test_contextual_bc_code_switching_and_merge(self) -> None:
        from synth_data import (
            generate_code_switching_eou_samples,
            generate_contextual_bc_samples,
            merge_datasets,
        )

        ctx = generate_contextual_bc_samples(30, seed=11)
        self.assertGreaterEqual(len(ctx), 40)
        by_token = {}
        for s in ctx:
            by_token.setdefault(s.user_text, set()).add(s.label)
        self.assertTrue(any(labels == {0, 1} for labels in by_token.values()))

        cs = generate_code_switching_eou_samples(24, seed=11)
        self.assertGreaterEqual(len(cs), 20)
        self.assertTrue(all(s.lang == "zh-en" and s.task == "eou" for s in cs))
        self.assertTrue(any(s.label == 0 for s in cs) and any(s.label == 1 for s in cs))

        merged, dups, leaked = merge_datasets(ctx, ctx[:5] + cs, forbidden=set())
        self.assertEqual(dups, 5)
        self.assertEqual(leaked, 0)
        self.assertEqual(len(merged), len(ctx) + len(cs))

    def test_train_formatting_calibration_and_eval_loaders(self) -> None:
        from eval_benchmarks import (
            _parse_stt_conversation,
            compute_binary_metrics,
            evaluate_items,
            load_eot_bench,
            load_sid_bench,
            load_ten_turn,
        )
        from train_dual_head import calibrate_lang_thresholds, format_bc_input, format_eou_input

        self.assertEqual(format_eou_input("Hello, how are you?", "My code is １２３。"), "hello how are you [SEP] my code is 123")
        self.assertEqual(format_bc_input("Reading bill.", "停一下！", drop_punct=False), "Reading bill. [SEP] 停一下！")
        self.assertEqual(format_bc_input("Reading bill.", "停一下！", drop_punct=True), "Reading bill. [SEP] 停一下")

        probs = [0.1, 0.2, 0.25, 0.3, 0.35, 0.75, 0.8, 0.85, 0.9, 0.95]
        labels = [0, 0, 0, 0, 0, 1, 1, 1, 1, 1]
        langs = ["zh-CN"] * 10
        cal = calibrate_lang_thresholds(probs, labels, langs)
        self.assertIn("zh", cal)
        self.assertGreaterEqual(cal["zh"]["threshold"], 0.35)
        self.assertLessEqual(cal["zh"]["threshold"], 0.75)

        agent, user = _parse_stt_conversation("User: hi\nAgent: Can I help?\nUser: uh huh")
        self.assertEqual((agent, user), ("Can I help?", "uh huh"))

        with tempfile.TemporaryDirectory() as tmp:
            eot_dir = os.path.join(tmp, "eot")
            os.makedirs(eot_dir)
            with open(os.path.join(eot_dir, "zh-0001.json"), "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "lang": "zh-CN",
                        "spans": [
                            {"type": "pause", "text": "我的手机号是138"},
                            {"type": "eot", "text": "帮我查一下订单"},
                        ],
                    },
                    f,
                    ensure_ascii=False,
                )
            self.assertEqual(len(load_eot_bench(eot_dir)), 2)

            ten_dir = os.path.join(tmp, "ten")
            os.makedirs(ten_dir)
            for fn, line in (("finished.txt", "帮我查一下"), ("unfinished.txt", "我想问"), ("wait.txt", "先停一下")):
                with open(os.path.join(ten_dir, fn), "w", encoding="utf-8") as f:
                    f.write(line + "\n")
            ten_items = load_ten_turn(ten_dir)
            self.assertEqual(len(ten_items), 3)
            self.assertTrue(any(i.task == "bc" and i.label == 0 for i in ten_items))

            sid_dir = os.path.join(tmp, "sid")
            os.makedirs(sid_dir)
            with open(os.path.join(sid_dir, "zh_test_lines.jsonl"), "w", encoding="utf-8") as f:
                f.write(json.dumps({"total_nonbreak": True, "duration": 0.4, "text_with_break": "嗯。<break>"}, ensure_ascii=False) + "\n")
                f.write(json.dumps({"total_nonbreak": False, "duration": 1.2, "text_with_break": "<break>不是这个"}, ensure_ascii=False) + "\n")
            sid_items = load_sid_bench(sid_dir)
            self.assertEqual([i.label for i in sid_items], [1, 0])

            m = compute_binary_metrics([1, 0, 1, 0], [1, 0, 0, 0])
            self.assertAlmostEqual(m["acc"], 0.75, places=4)
            rep = evaluate_items(sid_items, lambda it: it.label)
            self.assertEqual(rep["rows"][0]["acc"], 1.0)

    def test_semantic_turn_taking_in_default_forbidden_and_conversation_extract(self) -> None:
        from schema import DEFAULT_EVAL_BENCH_DIRS, _extract_texts_from_annotation

        self.assertIn("eval/datasets/semantic-turn-taking", DEFAULT_EVAL_BENCH_DIRS)
        out: set[str] = set()
        _extract_texts_from_annotation(
            {"conversation": "Agent: How can I help?\nUser: Wait, check my order please."},
            out,
        )
        self.assertIn("wait check my order please", out)

    def test_train_encode_pair_with_budget_preserves_user_text(self) -> None:
        from train_dual_head import encode_pair_with_budget

        class _CharHFTok:
            def encode(self, text: str, add_special_tokens: bool = True):
                body = [ord(ch) for ch in text]
                return ([101] + body + [102]) if add_special_tokens else body

        tok = _CharHFTok()
        long_zh = "您好请问您刚才提到的订单号是多少我可以立刻帮您核实物流状态并安排专员跟进处理" * 4
        ids = encode_pair_with_budget(tok, long_zh[:120], "停一下", max_length=64)
        self.assertLessEqual(len(ids), 64)
        self.assertEqual(ids[0], 101)
        self.assertEqual(ids[-1], 102)
        decoded = "".join(chr(x) for x in ids[1:-1])
        self.assertTrue(decoded.endswith(" [SEP] 停一下"), decoded)


if __name__ == "__main__":
    unittest.main()
