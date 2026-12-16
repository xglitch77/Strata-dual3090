"""REB (dual-3090) checks for the ported Qwen4 loop wrap-up (#8215, #9411, #9103).

CPU only, never touches a running server:
    cd terminal; python -m unittest serve.test_qwen4_loop_wrap_reb -v
"""
import json
import os
import pathlib
import random
import re
import threading
import unittest

from serve.server import (Service, ByteTokenizer, MockEngine, REASONING_WRAP_UP, LOOP_CHECK_EVERY, LOOP_COVERAGE,
                          parse_reasoning_loop_recovery, reasoning_repeat_coverage)

ROOT = pathlib.Path(__file__).resolve().parents[2]
TOKDIR = pathlib.Path(os.environ.get('REB_QWEN4_TOKENIZER', str(ROOT.parent / 'models' / 'tokenizer-qwen4-dual')))

# The loop from the user's screenshot (Qwen4-35B-A3B, xhigh and medium->high, 240K-411K context)
SCREENSHOT_CYCLE = "OK.\n\nLet me write it.\n\nHere it is.\n\nI'm going to output it.\n\n"


def varied_screenshot_loop(cycles, seed=7):
    """The same stuck close-the-thinking loop, but with the small wording drift a sampled model shows."""
    rnd = random.Random(seed)
    parts = []
    for _ in range(cycles):
        parts.append(rnd.choice(["OK.", "Okay.", "OK, so.", "Alright."]))
        parts.append(rnd.choice(["Let me write it.", "Let me write it now.", "Let me write the final answer."]))
        parts.append(rnd.choice(["Here it is.", "Here it is:", "Here goes."]))
        parts.append(rnd.choice(["I'm going to output it.", "I'll output it now.", "Outputting now."]))
    return "\n\n".join(parts) + "\n\n"


WORDS = ("the value of x then y is bounded so we check each case again compute sum product term index list map "
         "key pointer buffer cache layer token expert route kernel tile row column offset stride batch queue "
         "request handler parser state error retry timeout socket client server config field schema test "
         "assert branch merge commit patch file path function argument return loop counter prime factor "
         "modulo remainder divisor graph node edge weight cost minimum maximum path tree depth height leaf "
         "root child parent sibling string char byte encode decode split join filter reduce sort order").split()
FILLERS = ("Wait,", "Hmm,", "Actually,", "Let me check:", "So", "OK so", "Let me double-check that.", "Right,",
           "Now", "But", "Alternatively,", "Let me verify:", "Hold on,")


def deep_thinking(words, seed=3):
    """Long reasoning that keeps moving: Qwen-style fillers recur, the content around them does not."""
    rnd = random.Random(seed)
    out, n = [], 0
    while n < words:
        k = rnd.randint(6, 22)
        body = [rnd.choice(WORDS) for _ in range(k)]
        body.insert(rnd.randint(0, k), str(rnd.randint(0, 99999)))
        s = rnd.choice(FILLERS) + " " + " ".join(body) + rnd.choice([".", "?", ".", ":"])
        out.append(s)
        n += k + 2
        if rnd.random() < .08:
            out.append("\n\n")
    return " ".join(out)


def load_qwen4_tok():
    try:
        import strata_tokenizer as ST
        vocab = json.loads((TOKDIR / "vocab.json").read_text(encoding="utf-8"))
        tokens = [None] * len(vocab)
        for t, i in vocab.items():
            tokens[i] = t
        merges = (TOKDIR / "merges.txt").read_text(encoding="utf-8").split("\n")
        types = json.loads((TOKDIR / "token_type.json").read_text())
        tcfg = json.loads((TOKDIR / "tokenizer.json").read_text(encoding="utf-8"))
        return ST.Tokenizer(tokens, merges, types, tcfg.get("pre") or "qwen35", tcfg.get("special_ids") or None,
                            normalizer=tcfg.get("normalizer"))
    except Exception as e:       # no tokenizer pack here: the byte-level tests still run
        print("[reb-test] Qwen4 tokenizer not loaded:", e)
        return None


QWEN4_TOK = load_qwen4_tok()


class Tokenizer(ByteTokenizer):
    def token_bytes(self, token):
        return self.SPECIALS[token - 256].encode() if token >= 256 else bytes([token])


class RecordingEngine(MockEngine):
    def __init__(self, tokenizer, scripts):
        super().__init__(tokenizer, scripts, max_context=200000)
        self.calls, self.sampling_objects = [], []

    def generate(self, ids, max_new, sampling, cancel, **kwargs):
        self.calls.append((list(ids), max_new))
        self.sampling_objects.append(sampling)
        yield from super().generate(ids, max_new, sampling, cancel, **kwargs)


def first_detection(text, tok, start_tokens=0, every=LOOP_CHECK_EVERY):
    """Token count at which the server's check (every 512 output tokens) first reaches LOOP_COVERAGE, or None."""
    ids = tok.encode(text, parse_special=False)
    for n in range(every, len(ids) + 1, every):
        if n < start_tokens:
            continue
        if reasoning_repeat_coverage(tok.decode(ids[:n])) >= LOOP_COVERAGE:
            return n
    return None


def max_coverage(text, tok, every=LOOP_CHECK_EVERY):
    ids = tok.encode(text, parse_special=False)
    return max((reasoning_repeat_coverage(tok.decode(ids[:n])) for n in range(every, len(ids) + 1, every)), default=0.0)


class Qwen4LoopWrapREB(unittest.TestCase):
    def setUp(self):
        self.tok = Tokenizer()
        self.qwen4_ids = {e: self.tok.encode(
            '<|im_start|>system\nReasoning effort is set to ' + e + '.<|im_end|>\n<|im_start|>user\nWrite the web app'
            '<|im_end|>\n<|im_start|>assistant\n<think>\n', parse_special=True) for e in ('high', 'xhigh', 'low')}

    # ---- c) config ----
    def test_config_accepts_wrap_and_recover(self):
        self.assertEqual(parse_reasoning_loop_recovery("wrap"), "wrap")
        self.assertEqual(parse_reasoning_loop_recovery("recover"), "recover")
        self.assertEqual(parse_reasoning_loop_recovery(True), "recover")
        self.assertEqual(parse_reasoning_loop_recovery("stop"), "stop")
        self.assertIs(parse_reasoning_loop_recovery(False), False)
        for bad in ("Wrap", "on", None, 0, 1, ""):
            with self.assertRaises(ValueError):
                parse_reasoning_loop_recovery(bad)
        prod = ROOT.parent / 'runs' / 'dual-q6-1m-vision.json'
        if prod.exists():       # the production config with the one key added (a copy in memory, the file is not written)
            cfg = json.loads(prod.read_text(encoding='utf-8-sig'))
            self.assertNotIn("reasoning_loop_recovery", cfg)
            cfg["reasoning_loop_recovery"] = "wrap"
            self.assertEqual(parse_reasoning_loop_recovery(json.loads(json.dumps(cfg)).get("reasoning_loop_recovery", False)), "wrap")

    # ---- detector on the screenshot loop ----
    def test_screenshot_loop_coverage(self):
        loop = SCREENSHOT_CYCLE * 200
        self.assertGreaterEqual(reasoning_repeat_coverage(loop), .99)
        self.assertGreaterEqual(reasoning_repeat_coverage(deep_thinking(3000) + "\n\n" + SCREENSHOT_CYCLE * 40), LOOP_COVERAGE)
        self.assertGreaterEqual(reasoning_repeat_coverage(varied_screenshot_loop(200)), LOOP_COVERAGE)

    @unittest.skipIf(QWEN4_TOK is None, "Qwen4 tokenizer pack not found")
    def test_screenshot_loop_detection_point_real_tokenizer(self):
        tok = QWEN4_TOK
        cyc = len(tok.encode(SCREENSHOT_CYCLE, parse_special=False))
        for prefix_words in (0, 3000, 12000):
            prefix = deep_thinking(prefix_words) + "\n\n" if prefix_words else ""
            p = len(tok.encode(prefix, parse_special=False)) if prefix else 0
            for name, loop in (("exact", SCREENSHOT_CYCLE * 400), ("varied", varied_screenshot_loop(400))):
                n = first_detection(prefix + loop, tok)
                print(f"[reb-test] screenshot loop ({name}, {cyc} tokens/cycle) after {p} tokens of real thinking: "
                      f"wrapped at {n} tokens = {None if n is None else n - p} tokens into the loop")
                self.assertIsNotNone(n)
                self.assertLessEqual(n - p, 2600)       # vs 17,091 thinking tokens seen in the 3:51 PM turn

    @unittest.skipIf(QWEN4_TOK is None, "Qwen4 tokenizer pack not found")
    def test_long_passage_loop_500_700_tokens_real_tokenizer(self):
        tok = QWEN4_TOK
        prefix = deep_thinking(4000, seed=11) + "\n\n"
        p = len(tok.encode(prefix, parse_special=False))
        for seed, words in ((21, 380), (22, 470)):
            passage = deep_thinking(words, seed=seed) + "\n\nOK, that's the plan. Let me write it.\n\n"
            plen = len(tok.encode(passage, parse_special=False))
            self.assertTrue(480 <= plen <= 760, plen)
            n = first_detection(prefix + passage * 8, tok)
            print(f"[reb-test] {plen}-token passage repeated, after {p} tokens of real thinking: wrapped at {n} "
                  f"tokens = {None if n is None else round((n - p) / plen, 2)} passages into the loop")
            self.assertIsNotNone(n)
            self.assertLessEqual(n - p, plen * 4 + LOOP_CHECK_EVERY)

    # ---- b) no false positive ----
    @unittest.skipIf(QWEN4_TOK is None, "Qwen4 tokenizer pack not found")
    def test_deep_thinking_is_never_interrupted_real_tokenizer(self):
        tok = QWEN4_TOK
        text = deep_thinking(30000, seed=5)
        cov = max_coverage(text, tok)
        print(f"[reb-test] 30,000-word novel thinking ({len(tok.encode(text, parse_special=False))} tokens): "
              f"highest coverage at any 512-token check {cov:.3f} (threshold {LOOP_COVERAGE})")
        self.assertLess(cov, LOOP_COVERAGE)
        # a code draft written twice (draft, then the fixed version) is not a loop: a passage must be seen 3 times
        draft = deep_thinking(500, seed=9)
        twice = deep_thinking(3000, seed=10) + draft + deep_thinking(800, seed=12) + draft + deep_thinking(800, seed=13)
        self.assertLess(max_coverage(twice, tok), LOOP_COVERAGE)

    @unittest.skipIf(QWEN4_TOK is None, "Qwen4 tokenizer pack not found")
    def test_real_prose_docs_are_never_flagged_real_tokenizer(self):
        tok = QWEN4_TOK
        docs = [ROOT / 'docs' / 'DETAILS.md', ROOT / 'README.md']
        text = "\n\n".join(p.read_text(encoding='utf-8', errors='ignore') for p in docs if p.exists())
        text = re.sub(r'\|[-: |]+\|', ' ', text)[:400000]       # drop markdown table rules
        if len(text) < 20000:
            self.skipTest("docs not found")
        cov = max_coverage(text, tok, every=LOOP_CHECK_EVERY * 4)
        print(f"[reb-test] {len(text)} chars of the repo's own docs as 'thinking': highest coverage {cov:.3f}")
        self.assertLess(cov, LOOP_COVERAGE)

    def run_service(self, mode, effort, scripts, max_new=65536, answer_room=True, sampler=None):
        engine = RecordingEngine(self.tok, scripts)
        service = Service(engine, self.tok, None)
        service.answer_room = answer_room       # production default: on
        service.reasoning_loop_recovery = mode
        ids = self.qwen4_ids[effort]
        events = list(service.run(ids, True, [], max_new, sampler if sampler is not None else {}, threading.Event()))
        content = ''.join(e.text or '' for k, e in events if k == 'event' and e.kind == 'content')
        reasoning = ''.join(e.text or '' for k, e in events if k == 'event' and e.kind == 'reasoning')
        return engine, events, content, reasoning, ids

    # ---- a) the screenshot loop is cut off and answered ----
    def test_wrap_cuts_the_screenshot_loop_and_answers(self):
        sampler = {'temperature': 1.0, 'top_p': .95, 'top_k': 20, 'presence_penalty': 0.0}
        for effort in ('high', 'xhigh', 'low'):
            for loop in (SCREENSHOT_CYCLE * 1500, varied_screenshot_loop(1500)):
                with self.subTest(effort=effort, varied=loop[:3] != 'OK.'):
                    engine, events, content, reasoning, ids = self.run_service(
                        "wrap", effort, [deep_thinking(1500) + "\n\n" + loop, 'Here is the web app: index.html ...'],
                        sampler=sampler)
                    self.assertEqual(len(engine.calls), 2)
                    self.assertEqual(events[-1][1]['finish'], 'stop')
                    self.assertEqual(events[-1][1]['reasoning_recoveries'], 1)
                    self.assertEqual(content, 'Here is the web app: index.html ...')
                    second = engine.calls[1][0]
                    self.assertEqual(second[:len(ids)], ids)        # the prompt untouched: the live KV prefix is reused
                    self.assertTrue(self.tok.decode(second).endswith(REASONING_WRAP_UP))
                    self.assertIs(engine.sampling_objects[1], sampler)
                    self.assertLess(events[-1][1]['completion_tokens'], 20000)

    def test_wrap_cuts_a_long_passage_loop_and_answers(self):
        passage = deep_thinking(450, seed=31) + "\n\nOK, that's the plan. Let me write it.\n\n"
        engine, events, content, reasoning, ids = self.run_service(
            "wrap", 'high', [deep_thinking(3000) + "\n\n" + passage * 30, 'Final answer.'])
        self.assertEqual(len(engine.calls), 2)
        self.assertEqual(events[-1][1]['finish'], 'stop')
        self.assertEqual(events[-1][1]['reasoning_recoveries'], 1)
        self.assertEqual(content, 'Final answer.')

    def test_without_recovery_the_loop_ends_with_no_answer(self):
        engine, events, content, reasoning, ids = self.run_service(
            False, 'high', [SCREENSHOT_CYCLE * 1500], max_new=40000, answer_room=False)
        self.assertEqual(len(engine.calls), 1)
        self.assertEqual(events[-1][1]['finish'], 'length')
        self.assertEqual(content, '')

    def test_recover_mode_on_qwen4_high_swaps_effort_instead(self):
        engine, events, content, reasoning, ids = self.run_service(
            "recover", 'high', [SCREENSHOT_CYCLE * 1500, 'Done.\n</think>\nAnswer.'])
        self.assertEqual(len(engine.calls), 2)
        self.assertIn('Reasoning effort is set to low.<|im_end|>', self.tok.decode(engine.calls[1][0]))
        self.assertNotEqual(engine.calls[1][0][:len(ids)], ids)        # the prompt changes: the cache is read again
        self.assertEqual(content, 'Answer.')

    def test_recover_mode_with_low_effort_falls_back_to_wrap(self):
        engine, events, content, reasoning, ids = self.run_service(
            "recover", 'low', [SCREENSHOT_CYCLE * 1500, 'Answer.'])
        self.assertEqual(len(engine.calls), 2)
        self.assertEqual(engine.calls[1][0][:len(ids)], ids)
        self.assertTrue(self.tok.decode(engine.calls[1][0]).endswith(REASONING_WRAP_UP))
        self.assertEqual(content, 'Answer.')

    # ---- b) legit deep thinking runs to its own end ----
    def test_wrap_never_interrupts_novel_deep_thinking(self):
        think = deep_thinking(30000, seed=5)
        engine, events, content, reasoning, ids = self.run_service(
            "wrap", 'xhigh', [think + "\n</think>\n\nThe answer is 42."], max_new=400000, answer_room=False)
        self.assertEqual(len(engine.calls), 1)
        self.assertEqual(events[-1][1]['reasoning_recoveries'], 0)
        self.assertEqual(events[-1][1]['finish'], 'stop')
        self.assertEqual(content, 'The answer is 42.')
        self.assertGreater(len(reasoning), 150000)


if __name__ == '__main__':
    unittest.main()
