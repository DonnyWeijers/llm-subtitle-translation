"""One model on one passage: the test set, the call, chrF and the files. quarterly.py runs the benchmark.

A model is an OpenRouter id, "<model>@<effort>" sets the reasoning effort and "<model>+<name>" uses another prompt from
PROMPTS. Every model gets the request the service sends: its prompt and a JSON list of 100 lines.
"""
import concurrent.futures as cf
import glob
import json
import os
import re
import sys
import time
from collections import Counter

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "subtrans"))
import subtrans  # noqa: E402  the service's own prompt, parser and call, so the benchmark tests what runs

LINES, STARTS = 100, (0.3, 0.7)  # two 100-line passages per episode
EP_CHARS = 26000  # an average episode, in Dutch characters
WORKERS = int(os.environ.get("WORKERS", 6))
MAX_TOKENS = int(os.environ.get("MAX_TOKENS", subtrans.MAX_TOKENS))  # lower both for dear models on a small balance


def read_key():
    """OPENROUTER_KEY, or the content of the file OPENROUTER_KEY_FILE points to. Give the benchmark a key with its own
    monthly cap, so a run can't eat the production budget."""
    if os.environ.get("OPENROUTER_KEY_FILE"):
        with open(os.environ["OPENROUTER_KEY_FILE"]) as f:
            return f.read().strip()
    return os.environ.get("OPENROUTER_KEY", "")


OR_KEY = read_key()
PROMPTS = {"": subtrans.INSTRUCTION.format(lang="Dutch"), **{k: v.format(lang="Dutch") for k, v in {
    # "<model>+tv": the same model with this prompt instead of the service's
    "tv": """You are a professional subtitler who translates television subtitles to {lang}.

You receive a JSON list of objects with "index" and "content": consecutive subtitle lines of one episode. Answer with
ONLY a JSON list of the same objects, with "content" translated.

Lines:
- Exactly one object per input object, with the same index. Never merge, split, skip or reorder lines.
- A sentence often runs over several lines. Keep each part on its own line: every line is on screen at the moment it
  is spoken, so never move words to the line before or after.
- Keep line breaks, tags and musical notes where they are.

Language:
- Read all lines first, so you know who speaks to whom, what "it" or "that" refers to and what the tone is.
- Write natural spoken {lang}, as in professional subtitles on {lang} television. Translate what is meant: idioms,
  jokes and swearing get a natural {lang} equivalent, never a literal one.
- Use the informal form of address (Dutch: je/jij) unless the situation is formal, and keep it the same between the
  same people.
- Be concise: leave out filler words, and keep each row under about 42 characters.
- Keep names, and keep terms the same throughout. Leave nothing in the source language that has a {lang} word.
"""}.items()}}


def parse_srt(path):
    with open(path, encoding="utf-8", errors="replace") as f:
        text = f.read()
    out = []
    for b in re.split(r"\n\s*\n", text.strip()):
        parts = b.splitlines()
        idx = next((i for i, p in enumerate(parts[:3]) if "-->" in p), None)
        if idx is None:
            continue
        m = re.match(r"(\d+):(\d+):(\d+)[,.](\d+) --> (\d+):(\d+):(\d+)[,.](\d+)", parts[idx].strip())
        if not m:
            continue
        g = [int(x) for x in m.groups()]
        start, end = g[0] * 3600 + g[1] * 60 + g[2] + g[3] / 1000, g[4] * 3600 + g[5] * 60 + g[6] + g[7] / 1000
        line = re.sub(r"<[^>]+>|\{[^}]+\}", "", "\n".join(parts[idx + 1:])).strip()
        if line:
            out.append((start, end, line))
    return out


def chrf(hyp, ref, n=6, beta=2.0):
    hyp, ref = re.sub(r"\s+", "", hyp.lower()), re.sub(r"\s+", "", ref.lower())
    ps, rs = [], []
    for k in range(1, n + 1):
        h = Counter(hyp[i:i + k] for i in range(len(hyp) - k + 1))
        r = Counter(ref[i:i + k] for i in range(len(ref) - k + 1))
        m = sum((h & r).values())
        ps.append(m / max(sum(h.values()), 1))
        rs.append(m / max(sum(r.values()), 1))
    p, r = sum(ps) / n, sum(rs) / n
    return 100 * (1 + beta ** 2) * p * r / (beta ** 2 * p + r) if p + r else 0.0


def pairs_with_dutch(folder):
    """Two passages from every episode with <name>.en.srt and a human <name>.nl.srt."""
    picked = []
    for en in sorted(glob.glob(os.path.join(folder, "*.en.srt"))):
        nl = en[:-len(".en.srt")] + ".nl.srt"
        if not os.path.exists(nl):
            continue
        e, d = parse_srt(en), parse_srt(nl)
        if len(e) < 300 or len(d) < 250:
            continue
        segs = []
        for start in STARTS:
            i = int(len(e) * start)
            src = e[i:i + LINES]
            t0, t1 = src[0][0], src[-1][1]
            ref = [x[2] for x in d if x[1] > t0 and x[0] < t1]
            if len(ref) >= LINES * 0.6:  # else the Dutch file doesn't cover this part (other cut / out of sync)
                segs.append({"title": os.path.basename(en)[:-len(".en.srt")], "src": [x[2] for x in src],
                             "ref": "\n".join(ref)})
        if len(segs) < len(STARTS):
            continue
        picked += segs
    return picked


def openrouter(body, timeout=600, waits=(20, 40, 60, 90)):
    """One call. Credit is reserved for running calls, so on a small balance a call can be refused until others are done:
    then wait and try again. Other errors, a used-up balance or cap included, go to the caller."""
    for wait in (*waits, None):
        try:
            r = subtrans.post(body, OR_KEY, timeout)
            break
        except RuntimeError as e:
            if wait is None or "in-flight" not in str(e):
                raise
            time.sleep(wait)
    if r["choices"][0].get("finish_reason") == "length":
        raise RuntimeError("the answer reached max_tokens")
    return r["choices"][0]["message"].get("content") or "", float((r.get("usage") or {}).get("cost") or 0)


def translate(model, lines):
    """-> (lines, usd); a line the model left out is empty."""
    model, _, prompt = model.partition("+")
    name, _, effort = model.partition("@")
    batch = json.dumps([{"index": str(i), "content": t} for i, t in enumerate(lines)], ensure_ascii=False)
    body = {"model": name, "usage": {"include": True}, "max_tokens": MAX_TOKENS,
            "messages": [{"role": "system", "content": PROMPTS[prompt]}, {"role": "user", "content": batch}]}
    if effort:
        body["reasoning"] = {"effort": effort}
    text, usd = openrouter(body)
    got = subtrans.parse(text, [str(i) for i in range(len(lines))])
    return [got.get(str(i), "") for i in range(len(lines))], usd


def result_file(out, model, passage):
    return os.path.join(out, f"{model.replace(':', '_').replace('/', '_')}__{passage}.json")


def write_json(path, obj, indent=None):
    """In one step, so another thread never reads half a file."""
    with open(path + ".tmp", "w") as f:
        json.dump(obj, f, ensure_ascii=False, indent=indent)
    os.replace(path + ".tmp", path)


def in_parallel(fn, jobs, workers):
    """Results of fn(job) as they come in. After an error the waiting jobs are dropped: without that the pool first
    finishes, and pays for, everything still in the queue."""
    with cf.ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(fn, job) for job in jobs]
        try:
            for fut in cf.as_completed(futures):
                yield fut.result()
        finally:
            pool.shutdown(wait=False, cancel_futures=True)


def run_one(folder, model, passage):
    """Translate one passage and store the result. One retry on an error or an answer without lines, like the service."""
    usd = 0.0
    for attempt in range(2):
        t0, error = time.time(), None
        try:
            lines, cost = translate(model, passage["src"])
            usd += cost  # a retry costs too
        except Exception as e:  # noqa: BLE001
            lines, error = [""] * len(passage["src"]), str(e)[:200]
        if any(lines):
            break
        if attempt == 0:
            time.sleep(5)
    text = "\n".join(lines)
    res = {"model": model, "episode": passage["id"], "title": passage["title"], "seconds": round(time.time() - t0, 1),
           "error": error, "usd": usd, "lines": lines, "missing": sum(1 for x in lines if not x.strip()),
           "chrF": round(chrf(text, passage["ref"]), 2) if passage.get("ref") else None,  # None: no human Dutch
           "out_chars": len(text.replace("\n", ""))}
    if not error:  # a failed call is not a result: a rerun tries it again
        write_json(result_file(folder, model, passage["id"]), res)
    return res
