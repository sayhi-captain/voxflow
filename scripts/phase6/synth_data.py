#!/usr/bin/env python3
"""Deterministic Slice 6.2 synthetic gap-fill dataset generator & merger for Phase 6.

Fills the three long-tail voice-agent gaps under-represented in open corpora:
  1. Structured dictation mid-turn pauses (task="eou", EN/ZH/code-switching)
     covering phone numbers, verification codes, order/tracking IDs, emails,
     addresses, dates, and card tails in digit and spoken-word forms.
  2. Short control-command escapes & agent-conditioned contextual backchannel
     contrast pairs (task="bc"): e.g. the same short token ("好"/"对"/"okay")
     after a statement is a continuer (label=1), whereas after a confirmation
     question it is a direct answer / turn-take (label=0).
  3. Code-switching (zh-en) developer & customer-support EOU and BC turns.

Also supports merging generated gap-fill data with `open_corpora.jsonl` under a
unified held-out anti-leakage guard and deterministic deduplication.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
import random
import re
import sys
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from schema import (  # noqa: E402
    DEFAULT_EVAL_BENCH_DIRS,
    SemanticSample,
    filter_leakage,
    load_forbidden_texts,
    read_jsonl,
    write_jsonl,
)


_EN_DIGIT_WORDS = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine")
_ZH_DIGIT_WORDS = ("零", "幺", "二", "三", "四", "五", "六", "七", "八", "九")
_ORDER_PREFIXES = ("ORD", "VF", "BK", "INV", "PKG", "SF", "YT", "JD")
_EMAIL_USERS = ("alex", "chen", "maya", "liwei", "sarah", "josh", "kevin", "lin", "emma", "zhou")
_EMAIL_DOMAINS = ("gmail dot com", "outlook dot com", "qq dot com", "company dot io", "163 dot com")
_CITIES_ZH = ("上海市浦东新区", "北京市朝阳区", "深圳市南山区", "杭州市西湖区", "成都市高新区", "广州市天河区")
_STREETS_ZH = ("张江高科路", "建国门外大街", "科技园南路", "文三西路", "天府大道", "珠江东路")
_STREETS_EN = ("Market Street", "Sunset Boulevard", "Broadway Avenue", "Oak Ridge Road", "Mission Street", "Pine Avenue")
_MONTHS_EN = ("January", "March", "May", "July", "October", "December")

_DICTATION_AGENT_PROMPTS: Dict[str, Dict[str, str]] = {
    "en-US": {
        "phone": "Could you please share your phone number?",
        "code": "What is the verification code you received?",
        "order": "Can you read out your order ID?",
        "email": "What email address should I send the receipt to?",
        "address": "What is your delivery address?",
        "card_tail": "What are the last four digits of your card?",
        "date": "Could you confirm your date of birth?",
    },
    "zh-CN": {
        "phone": "请问您的手机号是多少？",
        "code": "请报一下您收到的验证码。",
        "order": "请提供一下您的订单号或快递单号。",
        "email": "请问接收账单的邮箱是什么？",
        "address": "请告诉我您的收货地址。",
        "card_tail": "请报一下您银行卡的后四位。",
        "date": "请问您的预约日期是哪一天？",
    },
    "zh-en": {
        "phone": "请确认一下您的 phone number 或手机号。",
        "code": "Could you read out your 验证码?",
        "order": "麻烦报一下您的 order ID 或 tracking number。",
        "email": "Could you share your email 邮箱地址?",
        "address": "请告诉我您的 shipping address。",
        "card_tail": "请报一下银行卡的 last four digits。",
        "date": "请确认一下预约的 target date。",
    },
}

# Statement / monologue agent contexts where a brief token is a passive continuer (bc=1).
_BC_STATEMENT_PROMPTS: Dict[str, Tuple[str, ...]] = {
    "zh-CN": (
        "您的套餐包含每月三十个G的流量和三百分钟通话，接下来我给您介绍资费明细。",
        "好的，我现在把账单明细逐项念给您听，第一项是基础服务费。",
        "系统显示这个包裹昨天从上海发出，目前正在发往杭州中转站。",
        "关于退款流程，我们会在审核通过后的三个工作日内原路退回。",
        "我先帮您核对一下历史记录，上个月一共产生了两笔订阅扣费。",
    ),
    "en-US": (
        "Your plan includes thirty gigabytes of data and unlimited domestic calls each month.",
        "Let me walk you through the refund timeline step by step so you know what to expect.",
        "I have pulled up the latest invoice and I will read out the line items for you.",
        "The shipment left the warehouse yesterday evening and is currently in transit.",
        "First I will summarize the coverage tiers before we pick an option.",
    ),
    "zh-en": (
        "我刚查到您的 order status 还是 pending，接下来我帮您核对 shipping address。",
        "Your booking for 明天下午三点 is currently on hold while I verify the payment.",
        "我先帮您跑一遍 unit test，然后再看 CI pipeline 的报错日志。",
    ),
}

# Direct question / confirmation agent contexts where the SAME short token is a turn-taking answer (bc=0).
_BC_QUESTION_PROMPTS: Dict[str, Tuple[str, ...]] = {
    "zh-CN": (
        "我这边查到明天上午九点的航班，请问需要现在为您改签吗？",
        "您确认要取消这笔订单并申请全额退款吗？",
        "收货地址还是上海市浦东新区张江高科路，对吗？",
        "我把电子发票发到您尾号为八八的邮箱，可以吗？",
        "需要我现在帮您转接人工客服吗？",
    ),
    "en-US": (
        "Would you like me to confirm this reservation for tomorrow at nine AM?",
        "Should I go ahead and cancel the order and issue a full refund?",
        "Is the shipping address on Market Street still correct?",
        "Do you want me to send the invoice to your primary email?",
        "Shall I transfer you to a specialist right now?",
    ),
    "zh-en": (
        "您确认现在 merge 这个 PR 到 main 分支吗？",
        "需要我帮您把这次 refund request 提交掉吗？",
        "Should I deploy the hotfix to 生产环境 now?",
    ),
}

# Short ambiguous tokens whose label flips depending on agent_text (statement -> bc=1, question -> bc=0).
_CONTEXTUAL_AMBIGUOUS_TOKENS: Dict[str, Tuple[str, ...]] = {
    "zh-CN": ("好", "好的", "对", "行", "嗯", "可以", "没错", "是的", "没问题", "嗯好"),
    "en-US": ("yeah", "yes", "okay", "ok", "right", "sure", "yep", "correct", "sounds good"),
    "zh-en": ("ok", "好的 ok", "yeah 对", "sure 行", "对 right"),
}

# label=1 -> passive continuer (keep agent speaking)
_BC_CONTINUERS: Dict[str, Tuple[str, ...]] = {
    "zh-CN": ("嗯", "嗯嗯", "对", "对对", "好的", "好", "行", "明白", "了解", "没问题", "知道了", "嗯好", "是的是的", "哦哦"),
    "en-US": ("uh-huh", "mm-hmm", "yeah", "yep", "okay", "ok", "right", "got it", "I see", "makes sense", "no problem", "I know", "sure"),
    "zh-en": ("嗯 ok", "好的 got it", "对 right", "行 sure", "明白 ok", "ok 好的", "yeah 对", "嗯 makes sense"),
}

# label=0 -> short control commands & interruptions (stop agent immediately)
_BC_INTERRUPTIONS: Dict[str, Tuple[str, ...]] = {
    "zh-CN": (
        "不对", "等等", "停下", "换一个", "错了", "先别说", "重来", "等一下", "不是这个",
        "停", "先等等", "打住", "别念了", "换别的", "不是的", "等会", "不对不对", "停一下",
        "重说一遍", "慢一点", "跳过这个", "不用了", "取消吧", "返回上一步",
    ),
    "en-US": (
        "stop", "wait", "hold on", "cancel", "wrong", "hang on", "pause", "stop please",
        "wait a second", "not that one", "never mind", "hold up", "start over", "skip that",
        "go back", "slow down", "repeat that", "no thanks", "abort", "quiet please",
    ),
    "zh-en": (
        "不对 cancel that", "wait 等一下", "hold on 换一个", "stop 先别说", "不对 wrong one",
        "等等 hold on", "停下 stop", "cancel 取消吧", "skip 跳过这个", "重来 restart",
    ),
}

# Code-switching EOU templates: (agent_text, incomplete_prefix, complete_utterance)
_CS_EOU_TEMPLATES: Tuple[Tuple[str, str, str], ...] = (
    (
        "请问今天需要我帮您处理什么问题？",
        "帮我查一下这个 PR 的",
        "帮我查一下这个 PR 的 CI 状态为什么挂了",
    ),
    (
        "部署流程方面您有什么打算？",
        "我们先把 Kubernetes 的 ingress",
        "我们先把 Kubernetes 的 ingress 配好再做压测",
    ),
    (
        "线上监控目前有什么异常吗？",
        "我觉得这个 API 的 P95 latency 有点",
        "我觉得这个 API 的 P95 latency 有点偏高，需要排查一下",
    ),
    (
        "关于这个工单您还需要补充什么？",
        "麻烦把 refund request 发到我",
        "麻烦把 refund request 发到我公司邮箱就行",
    ),
    (
        "模型量化这边您准备怎么验证？",
        "我想先导出 INT8 ONNX 然后跑一下",
        "我想先导出 INT8 ONNX 然后跑一下四个 benchmark 看看回归情况",
    ),
    (
        "Could you describe the bug you ran into?",
        "就是登录之后 token refresh 会触发",
        "就是登录之后 token refresh 会触发 401 重定向死循环",
    ),
    (
        "What should we prioritize for the next sprint?",
        "先把 WebRTC 的 AEC3 和",
        "先把 WebRTC 的 AEC3 和 barge-in 逻辑稳定下来",
    ),
    (
        "请问您需要预订哪一班会议室？",
        "帮我 book 明天下午三点的",
        "帮我 book 明天下午三点的 meeting room 聊一下架构评审",
    ),
    (
        "数据清洗这边还有什么遗漏吗？",
        "开源语料里面还缺一些 code-switching 和",
        "开源语料里面还缺一些 code-switching 和报号停顿的样本",
    ),
    (
        "How would you like to configure the timeout?",
        "把 fallback timeout 设成",
        "把 fallback timeout 设成 650 毫秒比较稳妥",
    ),
    (
        "请问您想查询哪笔订单的物流？",
        "我上周下的那个 order 的 tracking",
        "我上周下的那个 order 的 tracking 状态一直没更新",
    ),
    (
        "Can you confirm the environment variables?",
        "我这边已经把 docker compose 里的",
        "我这边已经把 docker compose 里的环境变量全部同步好了",
    ),
)

_CS_FILLER_PREFIXES = ("嗯 ", "那个 ", "uh ", "so ", "就是 ", "其实 ", "另外 ", "")
_CS_COMPLETE_TAILS = ("", " 谢谢", " 麻烦了", " please", " 吧", " 可以吗", " 对吧")
_CS_SERVICES = ("auth-service", "billing-api", "voice-worker", "gateway", "scheduler", "checkout", "search-engine")
_CS_ENVS = ("staging", "prod", "canary", "dev", "preview")
_CS_ACTIONS = ("rollback", "deploy", "restart", "benchmark", "profile", "sync", "migrate")
_CTX_ITEMS_ZH = ("航班改签", "订单退款", "地址修改", "套餐升级", "发票重开", "账单分期", "会员续费", "预约取消")
_CTX_ITEMS_EN = ("flight reschedule", "order refund", "address update", "plan upgrade", "invoice resend", "subscription renewal")
_CTX_TIMES_ZH = ("明天上午九点", "后天下午三点", "本周五晚上", "下周一早上", "今天下午两点")
_CTX_TIMES_EN = ("tomorrow at nine AM", "Friday afternoon", "Monday morning", "later today at three PM")
_TRAIL_PUNCT = ("", ".", "。", "!", "！", "?")
_STRIP_PUNCT_RE = re.compile(r"[.,!?;:。，！？；：]+")


def _rand_digits(rng: random.Random, n: int, style: str) -> str:
    digits = [rng.randint(0, 9) for _ in range(n)]
    if style == "raw":
        return "".join(str(d) for d in digits)
    if style == "spaced":
        return " ".join(str(d) for d in digits)
    if style == "en_words":
        return " ".join(_EN_DIGIT_WORDS[d] for d in digits)
    return "".join(_ZH_DIGIT_WORDS[d] for d in digits)


def _synth_phone_or_code(rng: random.Random, kind: str, lang: str, complete: bool) -> str:
    if kind == "phone":
        if lang == "zh-CN":
            style = rng.choice(("raw", "spaced", "zh_words"))
            head = _rand_digits(rng, 3, style)
            mid = _rand_digits(rng, 4, style)
            tail = _rand_digits(rng, 4, style)
            if not complete:
                return rng.choice((f"我的手机号是{head}", f"手机号 {head} {mid}", f"嗯 一三八 {mid}"))
            return f"我的手机号是{head} {mid} {tail}好了"
        if lang == "en-US":
            style = rng.choice(("raw", "spaced", "en_words"))
            head = _rand_digits(rng, 3, style)
            mid = _rand_digits(rng, 3, style)
            tail = _rand_digits(rng, 4, style)
            if not complete:
                return rng.choice((f"my phone number is {head}", f"it is {head} {mid}"))
            return f"my phone number is {head} {mid} {tail} that's it"
        head = _rand_digits(rng, 3, rng.choice(("raw", "spaced")))
        tail = _rand_digits(rng, 4, "raw")
        return f"my 手机号 is {head}" if not complete else f"my 手机号 is {head} {tail} 对"

    if kind == "code":
        part1 = _rand_digits(rng, 2, rng.choice(("raw", "spaced", "en_words" if lang == "en-US" else "zh_words")))
        part2 = _rand_digits(rng, 4, "raw")
        if lang == "zh-CN":
            return f"验证码是{part1}" if not complete else f"验证码是{part1}{part2}就这些"
        if lang == "en-US":
            return f"the code is {part1}" if not complete else f"the code is {part1} {part2} done"
        return f"code 是 {part1}" if not complete else f"code 是 {part1} {part2} ok"

    # card_tail or date
    if kind == "card_tail":
        d2 = _rand_digits(rng, 2, "raw")
        d4 = _rand_digits(rng, 4, "raw")
        if lang == "zh-CN":
            return f"卡号后四位是 {d2}" if not complete else f"卡号后四位是 {d4}"
        return f"the last four digits are {d2}" if not complete else f"the last four digits are {d4}"

    month = rng.choice(_MONTHS_EN)
    day = rng.randint(1, 28)
    year = rng.randint(1985, 2026)
    if lang == "zh-CN":
        return f"日期是 {year} 年" if not complete else f"日期是 {year} 年 {rng.randint(1, 12)} 月 {day} 号"
    return f"it is {month}" if not complete else f"it is {month} {day} {year}"


def _synth_one_dictation(rng: random.Random) -> SemanticSample:
    lang = rng.choices(("zh-CN", "en-US", "zh-en"), weights=(0.45, 0.35, 0.20), k=1)[0]
    complete = rng.random() < 0.5
    kind = rng.choice(("phone", "code", "order", "email", "address", "card_tail", "date"))
    agent = _DICTATION_AGENT_PROMPTS[lang][kind]

    if kind in ("phone", "code", "card_tail", "date"):
        user = _synth_phone_or_code(rng, kind, lang, complete)
    elif kind == "order":
        pref = rng.choice(_ORDER_PREFIXES)
        p1 = _rand_digits(rng, 2, "raw")
        p2 = _rand_digits(rng, 4, "raw")
        if lang == "zh-CN":
            user = f"订单号是 {pref} {p1}" if not complete else f"订单号是 {pref}{p1}{p2} 帮我查一下"
        else:
            user = f"order ID is {pref} {p1}" if not complete else f"order ID is {pref} {p1} {p2} please check"
    elif kind == "email":
        uname = rng.choice(_EMAIL_USERS)
        dom = rng.choice(_EMAIL_DOMAINS)
        if lang == "zh-CN":
            user = f"我邮箱是 {uname} at" if not complete else f"我邮箱是 {uname} at {dom}"
        else:
            user = f"my email is {uname} at" if not complete else f"my email is {uname} at {dom}"
    else:
        if lang == "zh-CN":
            city = rng.choice(_CITIES_ZH)
            street = rng.choice(_STREETS_ZH)
            num = rng.randint(10, 888)
            user = f"地址在{city}" if not complete else f"地址在{city}{street}{num}号"
        else:
            num = rng.randint(100, 999)
            street = rng.choice(_STREETS_EN)
            user = f"it is {num}" if not complete else f"it is {num} {street} apartment four"

    return SemanticSample(
        task="eou",
        agent_text=agent,
        user_text=user,
        lang=lang,
        label=1 if complete else 0,
        source="synth_dictation",
        meta={"kind": kind},
    )


def generate_dictation_samples(n: int, seed: int = 42) -> List[SemanticSample]:
    """Generate n deterministic structured dictation EOU samples."""
    rng = random.Random(seed)
    seen = set()
    out: List[SemanticSample] = []
    attempts = 0
    max_attempts = max(n * 12, 200)
    while len(out) < n and attempts < max_attempts:
        attempts += 1
        sample = _synth_one_dictation(rng)
        if sample.id in seen:
            continue
        seen.add(sample.id)
        out.append(sample)
    return out


def generate_backchannel_contrast_samples(n_per_class: int, seed: int = 42) -> List[SemanticSample]:
    """Generate balanced ZH/EN/code-switched backchannel (1) vs control-command interruption (0) pairs."""
    rng = random.Random(seed + 1009)
    out: List[SemanticSample] = []
    langs = ("zh-CN", "en-US", "zh-en")
    weights = (0.45, 0.30, 0.25)

    for label, pool in ((1, _BC_CONTINUERS), (0, _BC_INTERRUPTIONS)):
        for i in range(n_per_class):
            lang = rng.choices(langs, weights=weights, k=1)[0]
            agent = rng.choice(_BC_STATEMENT_PROMPTS[lang])
            phrase = rng.choice(pool[lang])
            punct = "" if label == 1 and rng.random() < 0.7 else rng.choice(_TRAIL_PUNCT)
            if label == 1 and punct in ("?", "!", "！"):
                punct = ""
            text = phrase + punct
            # 30% anti-shortcut punctuation drop so unpunctuated interruptions are learned semantically.
            if rng.random() < 0.30:
                text = _STRIP_PUNCT_RE.sub("", text).strip()
            speech_ms = rng.randint(200, 420) if label == 1 else rng.randint(240, 480)
            out.append(
                SemanticSample(
                    task="bc",
                    agent_text=agent,
                    user_text=text,
                    lang=lang,
                    label=label,
                    source="synth_bc_contrast",
                    meta={"speech_ms": speech_ms, "seq": i},
                )
            )
    rng.shuffle(out)
    return out


def _make_contextual_prompts(rng: random.Random, lang: str) -> Tuple[str, str]:
    if rng.random() < 0.45:
        return rng.choice(_BC_STATEMENT_PROMPTS[lang]), rng.choice(_BC_QUESTION_PROMPTS[lang])
    if lang == "zh-CN":
        item = rng.choice(_CTX_ITEMS_ZH)
        when = rng.choice(_CTX_TIMES_ZH)
        stmt = f"我先帮您记录一下{item}的进度，预计在{when}之前完成审核。"
        quest = f"请问您确认在{when}为您办理{item}吗？"
        return stmt, quest
    if lang == "en-US":
        item = rng.choice(_CTX_ITEMS_EN)
        when = rng.choice(_CTX_TIMES_EN)
        stmt = f"I am logging your {item} now and the update will take effect by {when}."
        quest = f"Should I go ahead and confirm your {item} for {when}?"
        return stmt, quest
    svc = rng.choice(_CS_SERVICES)
    env = rng.choice(_CS_ENVS)
    act = rng.choice(_CS_ACTIONS)
    stmt = f"我先在 {env} 环境检查一下 {svc} 的日志，再整理排查结论。"
    quest = f"您确认现在对 {env} 环境的 {svc} 执行 {act} 吗？"
    return stmt, quest


def generate_contextual_bc_samples(n_pairs: int, seed: int = 42) -> List[SemanticSample]:
    """Generate minimal pairs where the exact same short token flips label based on agent_text.

    Statement agent_text + token -> label=1 (passive continuer).
    Confirmation/question agent_text + token -> label=0 (direct answer / floor-take).
    """
    rng = random.Random(seed + 3037)
    langs = ("zh-CN", "en-US", "zh-en")
    weights = (0.45, 0.35, 0.20)
    out: List[SemanticSample] = []
    seen = set()
    attempts = 0
    max_attempts = max(n_pairs * 12, 200)

    while len(out) < n_pairs * 2 and attempts < max_attempts:
        attempts += 1
        lang = rng.choices(langs, weights=weights, k=1)[0]
        token = rng.choice(_CONTEXTUAL_AMBIGUOUS_TOKENS[lang])
        stmt, quest = _make_contextual_prompts(rng, lang)
        pair_group = f"ctx_bc:{lang}:{token}:{hashlib.sha256((stmt + quest).encode('utf-8')).hexdigest()[:8]}"

        s_pos = SemanticSample(
            task="bc",
            agent_text=stmt,
            user_text=token,
            lang=lang,
            label=1,
            source="synth_bc_contextual",
            meta={"conv_id": pair_group, "contrast_role": "statement_continuer"},
        )
        s_neg = SemanticSample(
            task="bc",
            agent_text=quest,
            user_text=token,
            lang=lang,
            label=0,
            source="synth_bc_contextual",
            meta={"conv_id": pair_group, "contrast_role": "question_answer"},
        )
        if s_pos.id in seen and s_neg.id in seen:
            continue
        if s_pos.id not in seen:
            seen.add(s_pos.id)
            out.append(s_pos)
        if s_neg.id not in seen:
            seen.add(s_neg.id)
            out.append(s_neg)

    rng.shuffle(out)
    return out


def generate_code_switching_eou_samples(n: int, seed: int = 42) -> List[SemanticSample]:
    """Generate bilingual zh-en code-switching complete (1) vs mid-turn pause (0) EOU samples."""
    rng = random.Random(seed + 5051)
    seen = set()
    out: List[SemanticSample] = []
    attempts = 0
    max_attempts = max(n * 15, 200)

    while len(out) < n and attempts < max_attempts:
        attempts += 1
        if rng.random() < 0.45:
            agent, inc, comp = rng.choice(_CS_EOU_TEMPLATES)
        else:
            svc = rng.choice(_CS_SERVICES)
            env = rng.choice(_CS_ENVS)
            act = rng.choice(_CS_ACTIONS)
            when = rng.choice(_CTX_TIMES_ZH)
            agent = f"关于 {svc} 在 {env} 环境的变更，您希望怎么安排？"
            inc = f"帮我把 {env} 环境的 {svc}"
            comp = f"帮我把 {env} 环境的 {svc} 在{when}做一次 {act}"
        prefix = rng.choice(_CS_FILLER_PREFIXES)
        complete = (len(out) % 2 == 0)
        if complete:
            tail = rng.choice(_CS_COMPLETE_TAILS)
            user = f"{prefix}{comp}{tail}".strip()
        else:
            user = f"{prefix}{inc}".strip()
        sample = SemanticSample(
            task="eou",
            agent_text=agent,
            user_text=user,
            lang="zh-en",
            label=1 if complete else 0,
            source="synth_cs_eou",
            meta={"conv_id": f"cs_eou:{hashlib.sha256(comp.encode('utf-8')).hexdigest()[:8]}"},
        )
        if sample.id in seen:
            continue
        seen.add(sample.id)
        out.append(sample)

    rng.shuffle(out)
    return out


_STREAMING_LEADINS_EN: Tuple[str, ...] = (
    "Yeah, sure. My phone number is",
    "Okay, I can give you that. The number is",
    "Sure, let me read it out. It is",
    "Yes, I have it right here. My number is",
    "All right, go ahead and write this down. It is",
    "Yeah, that's fine. So the confirmation number is",
    "Sure thing. The account number starts with",
    "Okay, here is my callback number. It's",
)

_STREAMING_LEADINS_ZH: Tuple[str, ...] = (
    "好的，我报给您听。我的手机号是",
    "没问题，我念一下。号码是",
    "行，您记一下吧。订单编号是",
    "嗯可以，我的联系电话是",
    "对，我这边查到了。验证码是",
)

_STREAMING_CLOSERS_EN: Tuple[str, ...] = (
    "",
    ".",
    ", that's all.",
    ", thank you.",
    ". Is that clear?",
    ". Let me know if you got that.",
)

_STREAMING_CLOSERS_ZH: Tuple[str, ...] = (
    "",
    "。",
    "，就这些。",
    "，记好了吗？",
    "，谢谢。",
)

_SHORT_COMPLETE_EN: Tuple[str, ...] = (
    "Yes.", "Yeah.", "No.", "Nope.", "Sure.", "Okay.", "Right.", "Correct.", "Exactly.",
    "Thanks.", "Goodbye.", "Bye.", "Definitely.", "Absolutely.", "Confirmed.", "Done.",
    "Yes, please.", "No, thanks.", "Thank you.", "That's right.", "That's all.",
    "That's fine.", "Sounds good.", "Works for me.", "Got it.", "All set.",
    "Not really.", "Of course.", "Go ahead.", "Never mind.", "I agree.",
    "That is it.", "No, thank you.", "Yes, confirmed.", "Yes, sir.", "Yes, ma'am.",
    "Sure thing.", "No problem.", "You bet.", "I'm ready.", "Please proceed.",
    "Yeah, that's correct.", "Yes, it is correct.", "Sure, go ahead.",
    "All set, thank you.", "Okay, got it.", "Nothing else, thanks.",
    "Perfect, thank you.", "Right, that works.", "Yes, that's right.",
    "No, that's all.", "Great, thank you.", "Okay, sounds good.",
)

_SHORT_INCOMPLETE_EN: Tuple[str, ...] = (
    "Well", "So", "Um", "Uh", "Because", "Actually", "Wait", "Like", "And", "But",
    "If", "When", "Since", "My", "The", "I'm", "It's",
    "Yes, I", "Yeah, so", "No, but", "Sure, let", "Okay, I", "Right, and",
    "Well, I", "So, my", "I think", "I want", "I need", "My name",
    "The order", "Because my", "Actually, I", "Wait, let", "Hold on",
    "Yes, I would", "Yeah, so my", "No, but I", "Well, actually I",
    "Sure, let me", "Okay, I think", "Right, and also", "Yes, because my",
    "Yeah, I wanted", "No, wait I", "Um, my phone", "So the order",
    "Actually, can you", "I mean, if", "Well, I am", "My email is",
    "The number is", "Can you check", "I'd like to", "Let me see",
)

_SHORT_COMPLETE_ZH: Tuple[str, ...] = (
    "好", "行", "对", "嗯", "是的", "好的", "可以", "没错", "不用", "谢谢",
    "确认", "明白", "了解", "知道", "再见", "拜拜", "没了", "没有",
    "没问题", "不用了", "不需要", "就这样", "可以的", "对的", "是的。",
    "好的，谢谢。", "不用了，谢谢。", "没问题，可以。", "是的，确认。",
    "对，就是这个。", "好，麻烦您了。", "行，就这样吧。", "对的，没错。",
    "没有了，谢谢。", "就这些了。", "已经好了。", "我确认。",
)

_SHORT_INCOMPLETE_ZH: Tuple[str, ...] = (
    "那个", "就是", "因为", "但是", "如果", "然后", "还有", "比如",
    "我想", "我要", "我的", "请问", "帮我", "能不能", "这个是",
    "是的，我想", "好的，那个", "不对，其实", "嗯，我刚才",
    "对，但是", "没问题，不过", "行，顺便", "那个，我想",
    "我手机号是", "订单号是", "麻烦帮我", "我想问一下",
    "其实我是", "我刚才在", "然后那个", "就是关于",
)

_SHORT_EOU_AGENT_PROMPTS_EN: Tuple[str, ...] = (
    "",
    "Is that the right address?",
    "Would you like me to confirm the booking?",
    "Anything else I can help you with today?",
    "Did you receive the verification code?",
    "Does Tuesday afternoon work for you?",
    "Should I go ahead and submit that request?",
    "Can I get your confirmation before I proceed?",
    "Is your billing zip code still the same?",
)

_SHORT_EOU_AGENT_PROMPTS_ZH: Tuple[str, ...] = (
    "",
    "请问还有其他需要帮您的吗？",
    "您确认要提交这笔申请吗？",
    "收货地址还是默认地址，对吗？",
    "明天上午十点方便吗？",
    "请问您收到验证码了吗？",
    "那我这边直接为您办理可以吗？",
)

_SHORT_CAUSAL_PAIRS_EN: Tuple[Tuple[str, str], ...] = (
    ("My email is", "My email is alex at gmail dot com."),
    ("My phone is", "My phone is ready now."),
    ("It is", "It is confirmed."),
    ("I think", "I think so."),
    ("I need", "I need a receipt."),
    ("The price is", "The price is twenty dollars."),
    ("Yes, the", "Yes, the blue one."),
    ("No, I", "No, I already paid."),
    ("Sure, my", "Sure, my zip is nine zero two one zero."),
    ("Okay, let", "Okay, let's do it."),
    ("Actually, we", "Actually, we are done."),
    ("I'd like", "I'd like to cancel."),
    ("Can you", "Can you repeat that?"),
    ("What is", "What is the total?"),
    ("When will", "When will it arrive?"),
    ("Where is", "Where is my package?"),
)

_SHORT_CAUSAL_PAIRS_ZH: Tuple[Tuple[str, str], ...] = (
    ("我想要", "我想要退款。"),
    ("请帮我", "请帮我查一下。"),
    ("我的号", "我的号已经绑好了。"),
    ("其实是", "其实是可以的。"),
    ("对但是", "对，但是明天再说吧。"),
    ("好的我", "好的，我知道了。"),
    ("能不能", "能不能改到明天？"),
    ("什么时候", "什么时候能送到？"),
)


_SHORT_COMPLETE_EN_COMBO_A: Tuple[str, ...] = (
    "Next", "This", "Last", "Every", "Around", "Before", "After", "About", "Only", "Just",
)
_SHORT_COMPLETE_EN_COMBO_B: Tuple[str, ...] = (
    "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday",
    "morning", "afternoon", "evening", "week", "month", "noon", "midnight",
)
_SHORT_COMPLETE_EN_PAIR_A: Tuple[str, ...] = (
    "Standard", "Express", "Priority", "Regular", "Default", "Primary", "Backup",
    "Current", "Updated", "Original", "Second", "Third", "First", "Final",
)
_SHORT_COMPLETE_EN_PAIR_B: Tuple[str, ...] = (
    "shipping", "delivery", "address", "card", "account", "email", "option",
    "plan", "tier", "slot", "ticket", "invoice", "receipt", "number",
)
_SHORT_COMPLETE_EN_3W_SUBJ: Tuple[str, ...] = (
    "That", "This", "It", "Everything", "Mine", "Ours",
)
_SHORT_COMPLETE_EN_3W_PRED: Tuple[str, ...] = (
    "looks good", "looks right", "works well", "works great", "sounds fair",
    "is fine", "is ready", "is done", "is correct", "is updated", "is accurate",
    "feels right", "makes sense", "is enough", "is confirmed", "is complete",
)


def _synth_diverse_short_complete_en(rng: random.Random) -> str:
    mode = rng.random()
    if mode < 0.30:
        return rng.choice(_SHORT_COMPLETE_EN)
    if mode < 0.55:
        return f"{rng.choice(_SHORT_COMPLETE_EN_COMBO_A)} {rng.choice(_SHORT_COMPLETE_EN_COMBO_B)}."
    if mode < 0.80:
        return f"{rng.choice(_SHORT_COMPLETE_EN_PAIR_A)} {rng.choice(_SHORT_COMPLETE_EN_PAIR_B)}."
    return f"{rng.choice(_SHORT_COMPLETE_EN_3W_SUBJ)} {rng.choice(_SHORT_COMPLETE_EN_3W_PRED)}."


def generate_short_eou_contrast_samples(n: int, seed: int = 42) -> List[SemanticSample]:
    """Generate length-balanced 1-4 word/char EOU contrast & causal-pair samples
    across empty and non-empty agent contexts."""
    rng = random.Random(seed + 8191)
    seen = set()
    out: List[SemanticSample] = []
    attempts = 0
    max_attempts = max(n * 15, 600)
    while len(out) < n and attempts < max_attempts:
        attempts += 1
        lang = "en-US" if rng.random() < 0.78 else "zh-CN"
        complete = (rng.random() < 0.62)
        agent_pool = _SHORT_EOU_AGENT_PROMPTS_EN if lang == "en-US" else _SHORT_EOU_AGENT_PROMPTS_ZH
        agent = "" if rng.random() < 0.45 else rng.choice(agent_pool)

        if rng.random() < 0.20:
            inc, comp = rng.choice(_SHORT_CAUSAL_PAIRS_EN if lang == "en-US" else _SHORT_CAUSAL_PAIRS_ZH)
            user = comp if complete else inc
            kind = "short_causal_pair"
        else:
            if lang == "en-US":
                user = _synth_diverse_short_complete_en(rng) if complete else rng.choice(_SHORT_INCOMPLETE_EN)
            else:
                user = rng.choice(_SHORT_COMPLETE_ZH if complete else _SHORT_INCOMPLETE_ZH)
            kind = "short_balanced"

        if rng.random() < 0.50:
            user = _STRIP_PUNCT_RE.sub("", user).strip()
        if lang == "en-US" and rng.random() < 0.35:
            user = user.lower()

        sample = SemanticSample(
            task="eou",
            agent_text=agent,
            user_text=user,
            lang=lang,
            label=1 if complete else 0,
            source="synth_short_eou",
            meta={"kind": kind},
        )
        if sample.id in seen:
            continue
        seen.add(sample.id)
        out.append(sample)

    rng.shuffle(out)
    return out


def generate_streaming_eou_samples(n: int, seed: int = 42) -> List[SemanticSample]:
    """Generate multi-clause spoken-word dictation prefixes and context-free short replies.

    Directly addresses two streaming EOU failure modes:
      1. A complete lead-in sentence followed by a half-spoken word-spelled number (label=0)
         vs the completed full sequence (label=1).
      2. Standalone short complete answers (e.g. 'Yes.', 'That is it.') vs incomplete
         short openers ('Yes, I would', 'Yeah, so my') with empty agent_text.
    """
    rng = random.Random(seed + 7079)
    seen = set()
    out: List[SemanticSample] = []
    attempts = 0
    max_attempts = max(n * 12, 400)
    while len(out) < n and attempts < max_attempts:
        attempts += 1
        complete = (len(out) % 2 == 0)
        is_short = (rng.random() < 0.25)
        lang = "en-US" if rng.random() < 0.70 else "zh-CN"
        agent = "" if rng.random() < 0.65 else _DICTATION_AGENT_PROMPTS[lang]["phone"]

        if is_short:
            if lang == "en-US":
                user = rng.choice(_SHORT_COMPLETE_EN if complete else _SHORT_INCOMPLETE_EN)
            else:
                user = rng.choice(_SHORT_COMPLETE_ZH if complete else _SHORT_INCOMPLETE_ZH)
            kind = "short_reply"
        else:
            if lang == "en-US":
                lead = rng.choice(_STREAMING_LEADINS_EN)
                total_digits = rng.choice((7, 8, 10))
                words = [_EN_DIGIT_WORDS[rng.randint(0, 9)] for _ in range(total_digits)]
                if complete:
                    sep = ", " if rng.random() < 0.4 else " "
                    user = f"{lead} {sep.join(words)}{rng.choice(_STREAMING_CLOSERS_EN)}"
                else:
                    cut = rng.randint(2, total_digits - 2)
                    sep = ", " if rng.random() < 0.4 else " "
                    user = f"{lead} {sep.join(words[:cut])}"
            else:
                lead = rng.choice(_STREAMING_LEADINS_ZH)
                total_digits = rng.choice((6, 8, 11))
                words = [_ZH_DIGIT_WORDS[rng.randint(0, 9)] for _ in range(total_digits)]
                if complete:
                    user = f"{lead}{''.join(words)}{rng.choice(_STREAMING_CLOSERS_ZH)}"
                else:
                    cut = rng.randint(2, total_digits - 2)
                    user = f"{lead}{''.join(words[:cut])}"
            kind = "spoken_streaming_dictation"

        sample = SemanticSample(
            task="eou",
            agent_text=agent,
            user_text=user,
            lang=lang,
            label=1 if complete else 0,
            source="synth_streaming_eou",
            meta={"kind": kind},
        )
        if sample.id in seen:
            continue
        seen.add(sample.id)
        out.append(sample)

    rng.shuffle(out)
    return out


def truncate_open_dialogues(
    path: str,
    seed: int = 42,
    max_pairs: int = 50000,
) -> List[SemanticSample]:
    """Convert open dialogue JSONL ({agent_text, user_text, lang}) into EOU pairs.

    For each full utterance with >= 4 tokens/chars, emits one complete (label=1)
    and one randomly truncated incomplete (label=0) sample.
    """
    rng = random.Random(seed + 2027)
    out: List[SemanticSample] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if len(out) >= max_pairs:
                break
            raw = line.strip()
            if not raw:
                continue
            obj = json.loads(raw)
            user_text = str(obj.get("user_text") or "").strip()
            agent_text = str(obj.get("agent_text") or "").strip()
            lang = str(obj.get("lang") or "multi")
            if not user_text:
                continue
            tokens = user_text.split()
            if len(tokens) >= 4:
                cut = rng.randint(1, len(tokens) - 2)
                prefix = " ".join(tokens[:cut]).rstrip(".,!?;:")
            elif len(user_text) >= 6:
                cut = rng.randint(2, len(user_text) - 2)
                prefix = user_text[:cut].rstrip("。，！？；：")
            else:
                continue
            if not prefix:
                continue
            out.append(
                SemanticSample(
                    task="eou",
                    agent_text=agent_text,
                    user_text=prefix,
                    lang=lang,
                    label=0,
                    source="open_dialogue_trunc",
                )
            )
            if len(out) < max_pairs:
                out.append(
                    SemanticSample(
                        task="eou",
                        agent_text=agent_text,
                        user_text=user_text,
                        lang=lang,
                        label=1,
                        source="open_dialogue_full",
                    )
                )
    return out


def assign_splits(samples: Sequence[SemanticSample], val_ratio: float = 0.1, seed: int = 42) -> List[SemanticSample]:
    """Deterministically assign train/val splits stratified by (task, label)."""
    rng = random.Random(seed + 4099)
    buckets: Dict[Tuple[str, Optional[int]], List[SemanticSample]] = {}
    for s in samples:
        buckets.setdefault((s.task, s.label), []).append(s)
    out: List[SemanticSample] = []
    for key in sorted(buckets.keys()):
        group = list(buckets[key])
        rng.shuffle(group)
        val_n = max(1, int(round(len(group) * val_ratio))) if len(group) >= 5 else 0
        for idx, item in enumerate(group):
            item.split = "val" if idx < val_n else "train"
            out.append(item)
    return out


def merge_datasets(
    primary: Iterable[SemanticSample],
    secondary: Iterable[SemanticSample],
    forbidden: Optional[set[str]] = None,
) -> Tuple[List[SemanticSample], int, int]:
    """Merge two sample iterables with ID deduplication and optional held-out leakage filtering.

    Returns (merged_samples, duplicates_dropped, leaked_dropped).
    """
    seen = set()
    deduped: List[SemanticSample] = []
    dups = 0
    for s in list(primary) + list(secondary):
        if s.id in seen:
            dups += 1
            continue
        seen.add(s.id)
        deduped.append(s)
    if forbidden:
        clean, leaked = filter_leakage(deduped, forbidden)
        return clean, dups, leaked
    return deduped, dups, 0


def summarize_dataset(samples: Sequence[SemanticSample]) -> Dict[str, object]:
    """Build compact distribution summary across task/lang/label/split and source."""
    by_quadrant: Counter[str] = Counter()
    by_source: Counter[str] = Counter()
    for s in samples:
        by_quadrant[f"{s.task}|{s.lang}|label={s.label}|{s.split}"] += 1
        by_source[s.source] += 1
    return {
        "total": len(samples),
        "train": sum(1 for s in samples if s.split == "train"),
        "val": sum(1 for s in samples if s.split == "val"),
        "by_quadrant": dict(sorted(by_quadrant.items())),
        "by_source": dict(sorted(by_source.items())),
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Generate Slice 6.2 synthetic gap-fill EOU + Backchannel JSONL dataset.")
    ap.add_argument("--out", required=True, help="Output JSONL path for synthetic gap-fill samples")
    ap.add_argument("--dictation-n", type=int, default=3000, help="Number of structured dictation EOU samples")
    ap.add_argument("--zh-bc-n", type=int, default=1500, help="Number of BC contrast samples per class")
    ap.add_argument("--contextual-bc-pairs", type=int, default=600, help="Number of same-word contextual BC contrast pairs")
    ap.add_argument("--cs-eou-n", type=int, default=600, help="Number of code-switching zh-en EOU samples")
    ap.add_argument("--streaming-eou-n", type=int, default=3000, help="Number of spoken streaming dictation + short reply EOU samples")
    ap.add_argument("--short-eou-n", type=int, default=2000, help="Number of balanced 1-4 word/char short EOU contrast samples")
    ap.add_argument("--open-dialogues", default="", help="Optional raw dialogue JSONL to truncate into EOU pairs")
    ap.add_argument("--open-max", type=int, default=50000, help="Max open-dialogue EOU samples to emit")
    ap.add_argument("--merge-with", default="", help="Optional existing open_corpora.jsonl to merge into final dataset")
    ap.add_argument("--merged-out", default="", help="Output path for merged train/val JSONL (requires --merge-with)")
    ap.add_argument("--summary-out", default="", help="Optional JSON summary report path")
    ap.add_argument(
        "--eval-bench-dirs",
        nargs="*",
        default=list(DEFAULT_EVAL_BENCH_DIRS),
        help="Held-out benchmark directories excluded for zero-leakage guarantee",
    )
    ap.add_argument("--val-ratio", type=float, default=0.1, help="Validation split ratio (default 0.1)")
    ap.add_argument("--seed", type=int, default=42, help="Deterministic PRNG seed")
    args = ap.parse_args(argv)

    samples: List[SemanticSample] = []
    if args.dictation_n > 0:
        samples.extend(generate_dictation_samples(args.dictation_n, seed=args.seed))
    if args.zh_bc_n > 0:
        samples.extend(generate_backchannel_contrast_samples(args.zh_bc_n, seed=args.seed))
    if args.contextual_bc_pairs > 0:
        samples.extend(generate_contextual_bc_samples(args.contextual_bc_pairs, seed=args.seed))
    if args.cs_eou_n > 0:
        samples.extend(generate_code_switching_eou_samples(args.cs_eou_n, seed=args.seed))
    if args.streaming_eou_n > 0:
        samples.extend(generate_streaming_eou_samples(args.streaming_eou_n, seed=args.seed))
    if args.short_eou_n > 0:
        samples.extend(generate_short_eou_contrast_samples(args.short_eou_n, seed=args.seed))
    if args.open_dialogues:
        samples.extend(truncate_open_dialogues(args.open_dialogues, seed=args.seed, max_pairs=args.open_max))

    forbidden = load_forbidden_texts(args.eval_bench_dirs) if args.eval_bench_dirs else set()
    samples, leaked = filter_leakage(samples, forbidden)
    samples = assign_splits(samples, val_ratio=args.val_ratio, seed=args.seed)
    written = write_jsonl(args.out, samples)

    eou_n = sum(1 for s in samples if s.task == "eou")
    bc_n = sum(1 for s in samples if s.task == "bc")
    print(
        f"wrote {written} synth samples (eou={eou_n}, bc={bc_n}, leaked_dropped={leaked}, "
        f"forbidden_index={len(forbidden)}) -> {args.out}"
    )

    final_samples = samples
    if args.merge_with and args.merged_out:
        base_samples = list(read_jsonl(args.merge_with))
        merged, dups, merged_leaked = merge_datasets(base_samples, samples, forbidden=forbidden)
        m_written = write_jsonl(args.merged_out, merged)
        print(
            f"merged {len(base_samples)} open + {len(samples)} synth -> {m_written} final samples "
            f"(dups_dropped={dups}, leaked_dropped={merged_leaked}) -> {args.merged_out}"
        )
        final_samples = merged

    if args.summary_out:
        summary = summarize_dataset(final_samples)
        parent = os.path.dirname(os.path.abspath(args.summary_out))
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(args.summary_out, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        print(f"wrote dataset summary -> {args.summary_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
