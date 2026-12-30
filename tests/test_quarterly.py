"""Unit tests for the parts of the quarterly benchmark that decide something. No network."""
import json
import os
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "bench"))
import quarterly as q  # noqa: E402


def model(name, price, created=100, **extra):
    return {"id": name, "canonical_slug": name + "-1", "created": created, "architecture": {"output_modalities": ["text"]},
            "pricing": {"prompt": str(price / 1e6), "completion": str(price / 1e6)}, **extra}


def judged(name, scores):
    return [{"judge": j, "model": name, "segment": i, "overall": s} for i, s in enumerate(scores) for j in q.judge.JUDGES]


class Candidates(unittest.TestCase):
    MODELS = [model("openai/gpt-6-luna", 0.3), model("google/gemini-3.7-flash", 2.0),
              model("a/cheap", 0.2, reasoning={"supported_efforts": ["high", "low"]}), model("a/dear", 9),
              model("a/old", 0.2, created=1), model("a/old-popular", 0.2, created=1), model("a/going", 0.2, expiration_date="2027-01-01"),
              model("a/cheap:free", 0.2), model("google/gemini-3.8-flash", 2.1, created=101)]

    def pick(self):
        with mock.patch.object(q.subtrans, "TIERS", {1: "openai/gpt-6-luna", 2: "google/gemini-3.7-flash"}):
            return q.candidates(self.MODELS, {"a/old-popular-1": 3}, {"a/cheap-1": 40}, since=50, limit=9)

    def test_new_or_popular_and_affordable(self):
        self.assertEqual(self.pick()[1], ["a/cheap@low", "a/old-popular"])

    def test_the_successor_of_a_model_in_use_comes_first(self):
        self.assertEqual(self.pick()[2][0], "google/gemini-3.8-flash@low")


class Rankings(unittest.TestCase):
    def test_reads_usage_and_index_from_the_page(self):
        data = ('{"data":[{"date":"d","model_permaslug":"a","variant":"standard","total_prompt_tokens":1},'
                '{"date":"d","model_permaslug":"b","variant":"standard","total_prompt_tokens":5}]}'
                '{"intelligenceIndex":[{"permaslug":"a","score":12},{"permaslug":"a","score":20}]}')
        html = f"<script>self.__next_f.push([1,{json.dumps(data)}])</script>"
        self.assertEqual(q.rankings(html), ({"b": 1, "a": 2}, {"a": 20}))

    def test_a_changed_page_gives_nothing(self):
        self.assertEqual(q.rankings("<html>new design</html>"), ({}, {}))


class Verdict(unittest.TestCase):
    BASE = {"failed": 0, "passages": 8, "eur_per_episode": 0.1}

    def decide(self, scores, price, failed=0):
        d = q.compare(judged("new", scores) + judged("base", [70, 75, 80, 70, 75, 80, 70, 75]), "new", "base")
        return q.verdict({"failed": failed, "passages": 8, "eur_per_episode": price}, self.BASE, d)

    def test_clearly_better(self):
        self.assertEqual(self.decide([75, 80, 85, 76, 80, 86, 75, 80], 0.1), "better")
        self.assertEqual(self.decide([75, 80, 85, 76, 80, 86, 75, 80], 0.3), "better but dearer")

    def test_as_good_for_less(self):
        self.assertEqual(self.decide([70, 76, 79, 70, 75, 81, 70, 74], 0.05), "as good and cheaper")
        self.assertEqual(self.decide([70, 76, 79, 70, 75, 81, 70, 74], 0.09), "keep")

    def test_a_noisy_lead_is_not_better(self):
        self.assertEqual(self.decide([90, 60, 95, 55, 90, 70, 85, 70], 0.1), "keep")

    def test_failed_checks_rule_a_model_out(self):
        self.assertEqual(self.decide([75, 80, 85, 76, 80, 86, 75, 80], 0.05, failed=2), "keep")

    def test_a_judge_does_not_count_for_its_own_makers_models(self):
        rows = [{"judge": j, "model": m, "segment": i, "overall": s} for i in range(8) for j, m, s in (
            ("openai/gpt-6-sol", "openai/new", 95), ("openai/gpt-6-sol", "openai/base", 80),
            ("anthropic/claude-sonnet-5.5", "openai/new", 80), ("anthropic/claude-sonnet-5.5", "openai/base", 80))]
        self.assertEqual(q.compare(rows, "openai/new", "openai/base")["diff"], 0)

    def test_only_passages_every_judge_scored_count(self):
        one = [r for r in judged("new", [80, 80]) if not (r["segment"] == 1 and r["judge"] == q.judge.JUDGES[0])]
        self.assertEqual(q.score_per_passage(one, "new"), {0: 80})


class Finalists(unittest.TestCase):
    def test_the_best_and_the_best_affordable(self):
        self.assertEqual(q.finalists({"a": 90, "b": 85, "c": 80}, {"a": 1.0, "b": 0.1, "c": 0.1}, 0.1), ["a", "b"])
        self.assertEqual(q.finalists({"a": 90, "b": 85}, {"a": 0.1, "b": 0.1}, 0.1), ["a"])


class Refused(unittest.TestCase):
    def calls(self, message, refusals):
        answers = [RuntimeError(message)] * refusals + [{"ok": 1}]
        with mock.patch.object(q.bench, "http_json", side_effect=answers), mock.patch.object(q.bench.time, "sleep") as sleep:
            return q.bench.openrouter({}), sleep.call_count

    def test_waits_while_credit_is_reserved(self):
        self.assertEqual(self.calls("HTTP 402: ... given your current in-flight requests", 2), ({"ok": 1}, 2))

    def test_a_real_refusal_is_not_repeated(self):
        with self.assertRaises(RuntimeError):
            self.calls("HTTP 402: requires more credits, or fewer max_tokens", 1)


class Budget(unittest.TestCase):
    def test_an_error_drops_the_waiting_jobs(self):
        ran = []

        def job(n):
            ran.append(n)
            if n == 0:
                raise RuntimeError("stop")
            time.sleep(0.02)
        with self.assertRaises(RuntimeError):
            for _ in q.bench.in_parallel(job, range(200), 2):
                pass
        self.assertLess(len(ran), 20)

    def test_spending_can_be_read_while_results_are_written(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "judge.json")
            rows = [{"usd": 0.01, "note": "x" * 2000}] * 200
            q.bench.write_json(path, rows)
            q.bench.write_json(os.path.join(folder, "m__0.json"), {"usd": 5, "reused": True})
            writer = threading.Thread(target=lambda: [q.bench.write_json(path, rows) for _ in range(150)])
            writer.start()
            while writer.is_alive():
                self.assertAlmostEqual(q.spent(folder), 2.0)
            writer.join()


if __name__ == "__main__":
    unittest.main()
