"""Unit tests for the parts of the quarterly benchmark that decide something. No network."""
import contextlib
import io
import json
import os
import re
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
        self.assertEqual(q.scores(one, "new"), {0: 80})


class Finalists(unittest.TestCase):
    def test_the_best_and_the_best_affordable(self):
        self.assertEqual(q.finalists({"a": 90, "b": 85, "c": 80}, {"a": 1.0, "b": 0.1, "c": 0.1}, 0.1), ["a", "b"])
        self.assertEqual(q.finalists({"a": 90, "b": 85}, {"a": 0.1, "b": 0.1}, 0.1), ["a"])


class Refused(unittest.TestCase):
    def calls(self, message, refusals):
        answers = [RuntimeError(message)] * refusals + [{"choices": [{"message": {"content": "ok"}}], "usage": {"cost": 1}}]
        with mock.patch.object(q.subtrans, "post", side_effect=answers), mock.patch.object(q.bench.time, "sleep") as sleep:
            return q.bench.openrouter({}), sleep.call_count

    def test_waits_while_credit_is_reserved(self):
        self.assertEqual(self.calls("HTTP 402: ... given your current in-flight requests", 2), (("ok", 1.0), 2))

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


class WholeRun(unittest.TestCase):
    """quarterly.py from start to report, with a fake OpenRouter."""
    MODELS = [model("openai/gpt-6-luna", 0.3), model("openai/gpt-6.2-sol", 6.0), model("anthropic/claude-sonnet-5.5", 9),
              model("openai/gpt-6-sol", 9), model("x-ai/grok-4.7", 9),
              *(model(f"a/m{i}", 0.2, created=9e9) for i in range(5)), model("a/shifts", 0.2, created=9e9)]
    QUALITY = {"a/m4": 90, "a/m0": 60, "openai/gpt-6.2-sol": 84}

    def setUp(self):
        self.calls, folder = [], tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = folder.name
        with open(self.path("testset.json"), "w") as f:
            json.dump([{"id": i, "round": 1 + i // 8, "title": "x", "ref": "Een regel" if i < 8 else "",
                        "src": [f"{n} " + "word " * (3 + n * 7 % 11) for n in range(100)]} for i in range(12)], f)
        with open(self.path("README.md"), "w") as f:
            f.write(f"before\n{q.MARK[0]}\n{q.MARK[1]}\nafter\n")

    def path(self, *parts):
        return os.path.join(self.folder, *parts)

    def post(self, body, _key, _timeout):
        self.calls.append(body["model"])
        user = body["messages"][1]["content"]
        if "DUTCH SUBTITLE" in user:
            made_by = re.search(r"\[(.+?)\]", user)
            text = json.dumps({"overall": self.QUALITY.get(made_by[1], 75) if made_by else 65})
        else:
            left_out = 50 if body["model"] == "a/shifts" else 0
            text = json.dumps([{"index": x["index"], "content": f"[{body['model']}] " + x["content"].replace("word", "wat")}
                               for x in json.loads(user)[left_out:]])
        return {"choices": [{"message": {"content": text}}], "usage": {"cost": 0.001}}

    def run_it(self, *extra):
        argv = ["quarterly.py", "--testset", self.path("testset.json"), "--out", self.path("out"), "--run", "r",
                "--results", self.path("results"), "--readme", self.path("README.md"), *extra]
        self.calls.clear()
        with mock.patch.object(sys, "argv", argv), mock.patch.object(q.bench, "OR_KEY", "k"), \
                mock.patch.object(q.subtrans, "post", self.post), contextlib.redirect_stdout(io.StringIO()), \
                mock.patch.object(q, "get", lambda path: json.dumps({"data": self.MODELS}) if "models" in path else ""):
            q.main()
        return len(self.calls)

    def test_from_candidates_to_readme(self):
        self.assertEqual(self.run_it("--dry-run"), 0)
        self.assertGreater(self.run_it(), 0)
        with open(self.path("results", "r.json")) as f:
            rows = {r["model"]: r for r in json.load(f)["models"]}
        self.assertEqual(next(iter(rows)), "a/m4")  # the best one was found by the first look, not by chrF
        self.assertEqual((rows["a/m4"]["judged_passages"], rows["a/m4"]["third_passages"]), (12, 12))
        self.assertIsNone(rows["a/m0"]["judges"])  # stopped at the first look
        self.assertEqual(rows["a/m0"]["first_look"], 60)
        self.assertIsNone(rows["a/shifts"]["first_look"])  # stopped at the free checks
        with open(self.path("README.md")) as f:
            readme = f.read()
        self.assertTrue(readme.startswith("before") and readme.endswith("after\n"))
        self.assertIn("a/m4", readme)
        self.assertNotIn("a/m0", readme)
        self.assertEqual(self.run_it("--dry-run"), 0)  # also with a stored plan
        self.assertEqual(self.run_it("--report-only"), 0)
        self.assertEqual(self.run_it(), 0)  # nothing is paid for twice
        self.assertGreater(self.run_it("--extra", "2=a/m0"), 0)  # named models go through every stage
        with open(self.path("results", "r.json")) as f:
            self.assertEqual({r["model"]: r for r in json.load(f)["models"]}["a/m0"]["judged_passages"], 12)

    def test_the_budget_stops_new_calls(self):
        self.assertLess(self.run_it("--budget", "0.02"), 20 + q.bench.WORKERS)


if __name__ == "__main__":
    unittest.main()
