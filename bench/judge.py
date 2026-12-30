"""Blind LLM judges for quarterly.py.

A judge sees the English passage (numbered lines) and ONE Dutch version, a model's or the human subtitle ("human", the
anchor), never which one it is. It scores accuracy, fluency, style and overall 0-100 and lists at most 5 errors.
"""
import json
import os
import random
import re
import time

import bench

JUDGES = ["anthropic/claude-sonnet-5.5", "openai/gpt-6-sol"]  # of October 2026: keep them, or runs don't compare
THIRD = "x-ai/grok-4.7"  # from a maker without a model in the race
RUBRIC = """You are a senior Dutch subtitle editor reviewing a Dutch subtitle for a TV series, against the English
original. The Dutch may be made by a human subtitler or by software; judge only the result.

Score 0-100 each:
- accuracy: meaning preserved, including context ("I do." answering "know what you're doing?"), idioms, tone, who is
  addressed; omissions that a good subtitler would make for brevity are fine, wrong meaning is not
- fluency: natural spoken Dutch as on Dutch television, no anglicisms or literal word order
- style: usable as subtitles: concise, readable, consistent names and forms of address (je/u), nothing left in English
  that should be Dutch
- overall: 90+ professional broadcast quality; 80 good, a few minor issues; 70 understandable but clearly
  machine-like or with a couple of meaning errors; 60 several meaning errors; below 50 misleading or broken

List at most 5 of the most serious problems (line number of the English line, short note in English).
Answer ONLY with JSON: {"accuracy": n, "fluency": n, "style": n, "overall": n,
 "problems": [{"line": n, "type": "meaning|fluency|style|untranslated", "note": "..."}]}"""


def call(judge, prompt):
    body = {"model": judge, "usage": {"include": True}, "temperature": 0, "max_tokens": 8000,
            "messages": [{"role": "system", "content": RUBRIC}, {"role": "user", "content": prompt}]}
    if not judge.startswith("anthropic/"):
        body["reasoning"] = {"effort": "low"}  # keep the judge's own thinking (cost) small
    error, usd = None, 0.0
    for attempt in range(3):
        try:
            text, cost = bench.openrouter(body, timeout=300)
            usd += cost
            return json.loads(re.search(r"\{.*\}", text, re.S).group(0)), usd
        except Exception as e:  # noqa: BLE001
            error = str(e)[:150]
            time.sleep(10 * (attempt + 1))
    return {"error": error}, usd


def run(folder, segs, models, judges, stop=lambda: False):
    """Judge every model on every passage of segs; returns all judgements of the run. Judgements already in
    judge.json are kept and not paid for again. stop() is asked before each call (budget)."""
    path = os.path.join(folder, "judge.json")
    out = []
    if os.path.exists(path):
        with open(path) as f:
            out = [r for r in json.load(f) if isinstance(r.get("overall"), (int, float))]
    done = {(r["judge"], r["model"], r["segment"]) for r in out}
    jobs = []
    for s in segs:
        english = "\n".join(f"{i + 1}. {t.replace(chr(10), ' / ')}" for i, t in enumerate(s["src"]))
        for m in models:
            if m == "human":
                dutch = (s.get("ref") or "").replace("\n\n", "\n")
            else:
                f = bench.result_file(folder, m, s["id"])
                if not os.path.exists(f):
                    continue
                with open(f) as fh:
                    dutch = "\n".join(x.replace("\n", " / ") for x in json.load(fh)["lines"])
            if not dutch.strip():
                continue
            prompt = f"ENGLISH:\n{english}\n\nDUTCH SUBTITLE (same passage):\n{dutch}"
            jobs += [(j, m, s["id"], prompt) for j in judges if (j, m, s["id"]) not in done]
    random.Random(48).shuffle(jobs)  # no fixed order per model

    def one(job):
        j, m, sid, prompt = job
        if stop():
            return {"judge": j, "model": m, "segment": sid, "usd": 0.0, "error": "budget reached"}
        res, usd = call(j, prompt)
        return {"judge": j, "model": m, "segment": sid, "usd": usd, **res}

    for r in bench.in_parallel(one, jobs, 6):
        out.append(r)
        print(json.dumps({k: r.get(k) for k in ("judge", "model", "segment", "overall", "usd", "error")}), flush=True)
        bench.write_json(path, out, indent=1)
    return out
