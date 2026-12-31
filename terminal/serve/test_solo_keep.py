"""STRATA_SOLO_KEEP: a short side request waits instead of STOP-ing a solo stream.

The fake engine from serve.test_parallel speaks GEN / BGEN without a GPU.  Default (env unset) still
STOPs the solo request when a second one arrives.  With the flag, a short waiter leaves the solo GEN
running; a long waiter, a max-wait expiry, or a cancel still follows the old path.

    python -m unittest serve.test_solo_keep -v
"""
from __future__ import annotations

import json
import os
import sys
import threading
import time
import unittest
import urllib.request
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from serve.server import StrataEngine  # noqa: E402
from serve.test_parallel import FakeEngineCase  # noqa: E402


def _engine_stub():
    e = StrataEngine("missing-executable", [], lazy=True)
    e.batch = 2
    e.slot_cv = threading.Condition()
    e.waiting = 0
    e.wait_lens = []
    return e


class SoloKeepRule(unittest.TestCase):
    def test_unset_and_off_values_disable_the_policy(self):
        for raw in (None, "", "0", "off", "false", "no", "junk"):
            env = {} if raw is None else {"STRATA_SOLO_KEEP": raw}
            with self.subTest(raw=raw), mock.patch.dict(os.environ, env, clear=False):
                if raw is None:
                    os.environ.pop("STRATA_SOLO_KEEP", None)
                self.assertEqual(StrataEngine._solo_keep_n(), 0)

    def test_positive_n_is_the_threshold(self):
        with mock.patch.dict(os.environ, {"STRATA_SOLO_KEEP": "256"}):
            self.assertEqual(StrataEngine._solo_keep_n(), 256)

    def test_short_if_prompt_or_max_new_is_below_n(self):
        n = 64
        self.assertTrue(StrataEngine._waiter_is_short_side([20, 0, True, None, None, 4096], n))
        self.assertTrue(StrataEngine._waiter_is_short_side([400, 0, True, None, None, 16], n))
        self.assertFalse(StrataEngine._waiter_is_short_side([400, 0, True, None, None, 4096], n))
        self.assertFalse(StrataEngine._waiter_is_short_side([400, 0, True, None, None, None], n))

    def test_maxwait_default_zero_and_invalid(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("STRATA_SOLO_KEEP_MAXWAIT_MS", None)
            self.assertEqual(StrataEngine._solo_keep_maxwait_s(), 3.0)
        with mock.patch.dict(os.environ, {"STRATA_SOLO_KEEP_MAXWAIT_MS": "0"}):
            self.assertIsNone(StrataEngine._solo_keep_maxwait_s())
        with mock.patch.dict(os.environ, {"STRATA_SOLO_KEEP_MAXWAIT_MS": "1500"}):
            self.assertEqual(StrataEngine._solo_keep_maxwait_s(), 1.5)
        with mock.patch.dict(os.environ, {"STRATA_SOLO_KEEP_MAXWAIT_MS": "nope"}):
            self.assertEqual(StrataEngine._solo_keep_maxwait_s(), 3.0)

    def test_holds_only_while_every_waiter_is_short_and_inside_the_cap(self):
        e = _engine_stub()
        now = time.monotonic()
        short = [10, now, True, None, threading.Event(), 8]
        long = [400, now, True, None, threading.Event(), 4096]
        with mock.patch.dict(os.environ, {"STRATA_SOLO_KEEP": "64", "STRATA_SOLO_KEEP_MAXWAIT_MS": "3000"}):
            e.waiting, e.wait_lens = 1, [short]
            self.assertTrue(e._solo_keep_holds())
            e.wait_lens = [long]
            self.assertFalse(e._solo_keep_holds())
            e.wait_lens = [short, long]
            e.waiting = 2
            self.assertFalse(e._solo_keep_holds())
            expired = [10, now - 10, True, None, threading.Event(), 8]
            e.waiting, e.wait_lens = 1, [expired]
            self.assertFalse(e._solo_keep_holds())
        with mock.patch.dict(os.environ, {"STRATA_SOLO_KEEP": "0"}):
            e.waiting, e.wait_lens = 1, [short]
            self.assertFalse(e._solo_keep_holds())


class SoloKeepService(FakeEngineCase):
    N = 32

    def cmds(self):
        if not self.log.exists():
            return []
        return [line.split()[0] for line in self.log.read_text().splitlines() if line.strip()]

    def prompt_len(self, text):
        # ByteTokenizer: one id per UTF-8 byte, plus the chat template.  Pad long waiters so prompt >= N
        # even if a short phrase would otherwise qualify as a side request.
        return len(text.encode()) + 16

    def stream_times(self, text, max_tokens, on_first=None):
        body = {"messages": [{"role": "user", "content": text}], "max_tokens": max_tokens,
                "reasoning_effort": "none", "stream": True}
        req = urllib.request.Request(self.base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        times, pieces = [], []
        with urllib.request.urlopen(req, timeout=30) as r:
            for raw in r:
                line = raw.decode().strip()
                if not line.startswith("data: ") or line == "data: [DONE]":
                    continue
                payload = json.loads(line[6:])
                delta = (((payload.get("choices") or [{}])[0]).get("delta") or {}).get("content") or ""
                if delta:
                    times.append(time.monotonic())
                    pieces.append(delta)
                    if on_first and len(times) == 1:
                        on_first()
        return "".join(pieces), times

    def test_default_still_stops_the_solo_stream_when_a_side_request_arrives(self):
        self.start(2)
        os.environ.pop("STRATA_SOLO_KEEP", None)
        long_text, side_text = "LONGREPLY please", "Say OK"
        out = {}

        def main():
            out["main"] = self.chat(long_text, max_tokens=64)

        t = threading.Thread(target=main)
        t.start()
        time.sleep(0.2)
        out["side"] = self.chat(side_text, max_tokens=16)
        t.join(20)
        self.assertEqual(out["main"]["choices"][0]["message"]["content"], "ok, " + "la " * 15 + "done.")
        self.assertEqual(out["side"]["choices"][0]["message"]["content"], "ok, done.")
        self.assertIn("BGEN", self.cmds(), self.cmds())

    def test_keep_leaves_the_solo_stream_running_for_a_short_side_request(self):
        self.start(2)
        long_text, side_text = "LONGREPLY please", "Say OK"
        self.assertGreaterEqual(self.prompt_len(long_text), self.N)
        env = {"STRATA_SOLO_KEEP": str(self.N), "STRATA_SOLO_KEEP_MAXWAIT_MS": "8000"}
        with mock.patch.dict(os.environ, env):
            alone_main = self.chat(long_text, max_tokens=64)["choices"][0]["message"]["content"]
            alone_side = self.chat(side_text, max_tokens=16)["choices"][0]["message"]["content"]
            before = len(self.cmds())
            out, gaps = {}, []

            def fire_side():
                def go():
                    t0 = time.monotonic()
                    out["side"] = self.chat(side_text, max_tokens=16)
                    out["side_s"] = time.monotonic() - t0
                threading.Thread(target=go, daemon=True).start()

            text, times = self.stream_times(long_text, 64, on_first=fire_side)
            deadline = time.monotonic() + 10
            while "side" not in out and time.monotonic() < deadline:
                time.sleep(0.02)
            self.assertIn("side", out)
            gaps = [b - a for a, b in zip(times, times[1:])]
            new_cmds = self.cmds()[before:]
        self.assertEqual(text, alone_main)
        self.assertEqual(out["side"]["choices"][0]["message"]["content"], alone_side)
        self.assertEqual(new_cmds, ["GEN", "GEN"], new_cmds)
        self.assertTrue(gaps)
        self.assertLess(max(gaps), 0.35, gaps)          # fake engine STEP is 0.02 s; a STOP+readmit is slower

    def test_a_long_waiter_still_preempts_the_solo_stream(self):
        self.start(2)
        first, second = "LONGREPLY please", "LONGREPLY other " + ("x" * 40)
        self.assertGreaterEqual(self.prompt_len(second), self.N)
        env = {"STRATA_SOLO_KEEP": str(self.N), "STRATA_SOLO_KEEP_MAXWAIT_MS": "8000"}
        with mock.patch.dict(os.environ, env):
            out = {}

            def main():
                out["a"] = self.chat(first, max_tokens=64)

            t = threading.Thread(target=main)
            t.start()
            time.sleep(0.2)
            out["b"] = self.chat(second, max_tokens=64)
            t.join(20)
        self.assertEqual(out["a"]["choices"][0]["message"]["content"], "ok, " + "la " * 15 + "done.")
        self.assertEqual(out["b"]["choices"][0]["message"]["content"], "ok, " + "la " * 15 + "done.")
        self.assertIn("BGEN", self.cmds(), self.cmds())

    def test_maxwait_falls_back_to_stop_and_batch(self):
        self.start(2)
        env = {"STRATA_SOLO_KEEP": str(self.N), "STRATA_SOLO_KEEP_MAXWAIT_MS": "150"}
        with mock.patch.dict(os.environ, env):
            out = {}

            def main():
                out["a"] = self.chat("LONGREPLY please", max_tokens=64)

            t = threading.Thread(target=main)
            t.start()
            time.sleep(0.2)
            out["b"] = self.chat("Say OK", max_tokens=16)
            t.join(20)
        self.assertEqual(out["a"]["choices"][0]["message"]["content"], "ok, " + "la " * 15 + "done.")
        self.assertEqual(out["b"]["choices"][0]["message"]["content"], "ok, done.")
        self.assertIn("BGEN", self.cmds(), self.cmds())

    def test_cancelling_the_waiting_side_request_leaves_the_solo_stream_alone(self):
        self.start(2)
        env = {"STRATA_SOLO_KEEP": str(self.N), "STRATA_SOLO_KEEP_MAXWAIT_MS": "8000"}
        with mock.patch.dict(os.environ, env):
            before = len(self.cmds())
            cancel_side = threading.Event()
            side_done = threading.Event()
            main_ids = list(b"LONGREPLY please")
            side_ids = list(b"Say OK")
            main_toks, side_toks = [], []

            def run_main():
                main_toks.extend(t for t in self.engine.generate_batched(list(main_ids), 64, {}, threading.Event())
                                 if t is not None)

            def run_side():
                try:
                    side_toks.extend(t for t in self.engine.generate_batched(list(side_ids), 8, {}, cancel_side)
                                     if t is not None)
                finally:
                    side_done.set()

            tm = threading.Thread(target=run_main)
            tm.start()
            time.sleep(0.2)
            ts = threading.Thread(target=run_side)
            ts.start()
            time.sleep(0.1)
            cancel_side.set()
            self.assertTrue(side_done.wait(5))
            tm.join(20)
            new_cmds = self.cmds()[before:]
        self.assertFalse(tm.is_alive())
        self.assertGreater(len(main_toks), 10)
        self.assertEqual(new_cmds, ["GEN"], new_cmds)

    def test_cancelling_the_main_stream_lets_the_waiting_side_request_run(self):
        self.start(2)
        env = {"STRATA_SOLO_KEEP": str(self.N), "STRATA_SOLO_KEEP_MAXWAIT_MS": "8000"}
        with mock.patch.dict(os.environ, env):
            cancel_main = threading.Event()
            main_ids = list(b"LONGREPLY please")
            main_toks = []

            def run_main():
                main_toks.extend(t for t in self.engine.generate_batched(list(main_ids), 64, {}, cancel_main)
                                 if t is not None)

            tm = threading.Thread(target=run_main)
            tm.start()
            time.sleep(0.2)
            side = {}

            def run_side():
                side["r"] = self.chat("Say OK", max_tokens=16)

            ts = threading.Thread(target=run_side)
            ts.start()
            time.sleep(0.1)
            cancel_main.set()
            tm.join(10)
            ts.join(10)
        self.assertFalse(tm.is_alive())
        self.assertFalse(ts.is_alive())
        self.assertLess(len(main_toks), 55)
        self.assertEqual(side["r"]["choices"][0]["message"]["content"], "ok, done.")


if __name__ == "__main__":
    unittest.main()
