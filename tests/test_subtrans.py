"""Unit tests for the parts of subtrans that need no network: parsing and the free quality checks.

  python3 -m unittest discover tests
"""
import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "subtrans"))
import subtrans  # noqa: E402

# Made-up dialogue of varied length, so line lengths carry a signal for the shift check
EN = [f"Line {i}: " + "word " * (2 + (i * 7) % 11) for i in range(60)]
LINES = list(enumerate(EN))


def dutch(text):
    return text.replace("Line", "Regel").replace("word", "woord")


class Parse(unittest.TestCase):
    def test_keeps_wanted_indices_only(self):
        text = 'Sure: [{"index": "1", "content": "Hallo"}, {"index": "9", "content": "extra"}, {"index": "2"}]'
        self.assertEqual(subtrans.parse(text, ["1", "2"]), {"1": "Hallo"})

    def test_garbage(self):
        self.assertEqual(subtrans.parse("no json here", ["1"]), {})


class Checks(unittest.TestCase):
    def test_good_translation_passes(self):
        res, failed = subtrans.checks(LINES, {p: dutch(t) for p, t in LINES})
        self.assertEqual(failed, [])
        self.assertEqual(res["missing"], 0)

    def test_missing_lines(self):
        tr = {p: dutch(t) for p, t in LINES if p % 10}
        self.assertIn("missing", subtrans.checks(LINES, tr)[1])

    def test_english_left(self):
        tr = {p: (t if p < 10 else dutch(t)) for p, t in LINES}
        self.assertIn("untranslated", subtrans.checks(LINES, tr)[1])

    def test_text_shifted_one_line(self):
        tr = {p: dutch(EN[p + 1]) if p + 1 < len(EN) else "" for p, _ in LINES}
        self.assertIn("shifted", subtrans.checks(LINES, tr)[1])

    def test_japanese_is_short_and_still_passes(self):
        short = {p: "あ" * max(2, len(t) // 3) for p, t in LINES}
        self.assertIn("odd_length", subtrans.checks(LINES, short, "Dutch")[1])
        self.assertNotIn("odd_length", subtrans.checks(LINES, short, "Japanese")[1])

    def test_shift_check_off_for_japanese_from_a_transcript(self):
        tr = {p: dutch(EN[p + 1]) if p + 1 < len(EN) else "x" for p, _ in LINES}
        self.assertIn("shifted", subtrans.checks(LINES, tr, "Japanese")[1])
        res, failed = subtrans.checks(LINES, tr, "Japanese", whisper=True)
        self.assertNotIn("shifted", failed)
        self.assertGreater(res["shifted"], subtrans.LIMITS["shifted"])


class Retries(unittest.TestCase):
    """handle_translate with faked model calls: no network, no cost."""
    EN = [f"Line {i}: " + "word " * (2 + (i * 7) % 11) for i in range(300)]

    def translate(self, english_left):
        """english_left(model, effort) = how many lines of the first batch that call leaves in English."""
        def fake(model, system, user, extra=None, timeout=600):
            batch = json.loads(user)
            n = english_left(model, ((extra or {}).get("reasoning") or {}).get("effort")) if batch[0]["index"] == "0" else 0
            return json.dumps([{"index": b["index"], "content": b["content"] if i < n else dutch(b["content"])}
                               for i, b in enumerate(batch)]), 0.001
        with tempfile.TemporaryDirectory() as data, mock.patch.multiple(
                subtrans, DATA=data, JUDGE_RATE=0, openrouter=fake), contextlib.redirect_stdout(io.StringIO()):
            out = subtrans.handle_translate({"title": "x", "targetLanguage": "nl", "lines": [
                {"position": i, "line": t} for i, t in enumerate(self.EN)]})
            entry = subtrans.load("state.json", {})["x"]
        return sum(1 for o in out if o["line"] == self.EN[o["position"]].strip() or o["line"] == self.EN[o["position"]]), entry

    def test_a_clean_retry_replaces_the_failed_batch(self):
        left, entry = self.translate(lambda model, effort: 12 if effort == "low" else 0)
        self.assertEqual((left, entry["weak"]), (0, False))
        self.assertEqual(len(entry["step1"]["redo"]), 1)

    def test_starts_with_the_better_model_until_the_months_budget_is_spent(self):
        seen = []

        def cost_so_far(usd):
            seen.clear()

            def fake(model, system, user, extra=None, timeout=600):
                seen.append(model)
                return json.dumps([{**b, "content": dutch(b["content"])} for b in json.loads(user)]), 0.1
            with tempfile.TemporaryDirectory() as data, mock.patch.multiple(
                    subtrans, DATA=data, JUDGE_RATE=0, openrouter=fake, BEST_FIRST_EUR=2.0), \
                    contextlib.redirect_stdout(io.StringIO()):
                with open(os.path.join(data, "costs.jsonl"), "w") as f:
                    f.write(json.dumps({"t": "2020-01-01T00:00:00", "usd": 99}) + "\n")  # another month doesn't count
                subtrans.log_cost("translate", "m", usd, "earlier")
                req = {"title": "x", "lines": [{"position": i, "line": t} for i, t in enumerate(self.EN[:100])]}
                subtrans.handle_translate({**req, "targetLanguage": "nl"})
                subtrans.handle_translate({**req, "targetLanguage": "ja"})
            return list(seen)
        self.assertEqual(cost_so_far(1.0)[0], subtrans.TIERS[2])
        self.assertEqual(cost_so_far(1.0)[1], subtrans.TIERS[1])  # Japanese is not in the benchmark
        self.assertEqual(cost_so_far(2.5)[0], subtrans.TIERS[1])

    def test_a_failed_start_at_step_2_is_repaired_by_step_1(self):
        with mock.patch.object(subtrans, "BEST_FIRST_EUR", 2.0):
            left, entry = self.translate(lambda model, effort: 12 if model == subtrans.TIERS[2] else 0)
        self.assertEqual((left, entry["weak"], entry["start"], entry["step1"]), (0, False, 2, None))
        self.assertEqual([r["model"] for r in entry["step2"]["redo"]], [subtrans.TIERS[2], subtrans.TIERS[1]])

    def test_a_worse_retry_never_replaces_a_better_translation(self):
        left, entry = self.translate(lambda model, effort: 12 if effort == "low" else 60)
        self.assertEqual((left, entry["weak"]), (12, True))

    def test_a_retry_that_errors_keeps_the_translation(self):
        def fake(model, system, user, extra=None, timeout=600):
            batch = json.loads(user)
            self.asked = getattr(self, "asked", 0) + 1
            if self.asked > 3:
                raise RuntimeError("HTTP 402")
            return json.dumps([{**b, "content": b["content"] if i < 12 else dutch(b["content"])} for i, b in enumerate(batch)]), 0.001
        with tempfile.TemporaryDirectory() as data, mock.patch.multiple(subtrans, DATA=data, JUDGE_RATE=0, openrouter=fake), \
                mock.patch.object(subtrans.time, "sleep"), contextlib.redirect_stdout(io.StringIO()):
            out = subtrans.handle_translate({"title": "x", "lines": [{"position": i, "line": t} for i, t in enumerate(self.EN)]})
            self.assertTrue(subtrans.load("state.json", {})["x"]["weak"])
        self.assertEqual(len(out), 300)


class Stats(unittest.TestCase):
    def test_counts_failed_starts_of_both_steps_and_skips_a_broken_line(self):
        now = subtrans.now()
        first = {"failed": ["shifted"], "checks": {}}
        state = {"a": {"start": 1, "step1": first}, "b": {"start": 2, "step2": first}, "c": {"start": 2}}
        with tempfile.TemporaryDirectory() as data, mock.patch.multiple(subtrans, DATA=data, balance=lambda: {}):
            subtrans.save("state.json", {k: {"title": k, "tier": 1, "at": now, "checks": {}, **v} for k, v in state.items()})
            subtrans.log_cost("translate", "m", 1.0, "a")
            with open(os.path.join(data, "costs.jsonl"), "a") as f:
                f.write('{"t": "20')
            s = subtrans.stats()
        self.assertEqual((s["luna_checks"]["checked"], s["luna_checks"]["failed"]), (3, 2))
        self.assertEqual(s["eur_month"], round(subtrans.EUR_PER_USD, 3))

    def test_settings_are_plain_json(self):
        s = json.loads(json.dumps(subtrans.settings()))
        self.assertEqual(s["steps"], {str(t): m for t, m in subtrans.TIERS.items()})
        self.assertEqual(s["best_first_eur"], subtrans.BEST_FIRST_EUR)


if __name__ == "__main__":
    unittest.main()
