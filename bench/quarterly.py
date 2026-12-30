#!/usr/bin/env python3
"""Is there a better or cheaper model than the ones in use? The whole benchmark in one run, for every 3 months.

  OPENROUTER_KEY_FILE=bench.key python3 bench/quarterly.py --testset testset.json --run 2026-12

  1. candidates   new and popular models from OpenRouter's price list and rankings page, under the price of the step
                  they could replace
  2. screening    every candidate translates the passages of round 1. Out: who fails the service's free checks more often
                  than the model in use
  3. first look   one judge scores 3 passages of each; the best few per step go on
  4. judges       two blind judges on round 1; the finalists and the models in use also on round 2, and with a third judge
  5. report       results/<run>.md and .json, and with --readme the summary in the README

Round 1 with its two judges is the method of October 2026: keep it, or runs don't compare. A new way of measuring is added
next to it. chrF (likeness to a human translation) is only reported: in December 2026 it said nothing about the judges'
order.

A rerun with the same --run continues where it stopped and pays for nothing twice. --budget (USD) stops new calls.
The test set is a JSON list of {"id", "round": 1|2, "title", "src": [lines], "ref": "human Dutch, or empty"}, made once with
--make-testset. It holds copyrighted subtitles: never commit it. The results hold scores only.
"""
import argparse
import datetime as dt
import glob
import json
import os
import random
import re
import statistics as st
import sys
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "subtrans")]
import bench  # noqa: E402
import judge  # noqa: E402
import subtrans  # noqa: E402

API = "https://openrouter.ai"
EFFORTS = ["low", "minimal", "medium", "high"]  # the first one a model supports: thinking costs more than it adds
SKIP = re.compile(r"^~|:|router|/auto|lyria|banana|-vl|vision|toolcall|code|legal|lfm|decider")
MARK = ("<!-- benchmark:start -->", "<!-- benchmark:end -->")
FIRST_LOOK = 3  # passages; with Claude alone these gave the order of the full round 1 (rank correlation 0.9)
SHORTLIST = 3  # models per step that go to the judges


def get(path):
    with urllib.request.urlopen(urllib.request.Request(API + path, headers={"User-Agent": "Mozilla/5.0"}), timeout=60) as r:
        return r.read().decode("utf-8", "replace")


def per_million(model):
    p = model.get("pricing") or {}
    return float(p.get("prompt") or 0) * 1e6, float(p.get("completion") or 0) * 1e6


def call_price(model):
    """USD per million tokens for this job, which has about as many tokens out as in."""
    return sum(per_million(model)) / 2


def rankings(html):
    """(usage rank, intelligence index) per canonical slug, read from the data inside the rankings page. A changed
    page gives empty results: then only price and age pick the candidates."""
    text = ""
    for m in re.finditer(r'self\.__next_f\.push\(\[1,("(?:[^"\\]|\\.)*")\]\)', html, re.S):
        try:
            text += json.loads(m.group(1))
        except ValueError:
            pass

    def array(key, start=0):
        i = text.find(key, start)
        if i < 0:
            return []
        try:
            return json.JSONDecoder().raw_decode(text, i + len(key))[0]
        except ValueError:
            return []

    use = {}
    for r in array('"data":', max(0, text.find('"data":[{"date"'))):
        if isinstance(r, dict) and r.get("variant") == "standard" and r.get("model_permaslug"):
            use[r["model_permaslug"]] = use.get(r["model_permaslug"], 0) + \
                (r.get("total_prompt_tokens") or 0) + (r.get("total_completion_tokens") or 0)
    rank = {k: i for i, (k, _) in enumerate(sorted(use.items(), key=lambda kv: -kv[1]), 1)}
    index = {}
    for r in array('"intelligenceIndex":'):
        if isinstance(r, dict) and "score" in r:
            index[r.get("permaslug")] = max(index.get(r.get("permaslug"), 0), r["score"])
    return rank, index


def with_effort(model):
    """OpenRouter id plus the reasoning effort to test it with."""
    known = subtrans.REASONING.get(model["id"])
    if known:
        return f"{model['id']}@{known['effort']}"
    efforts = (model.get("reasoning") or {}).get("supported_efforts") or []
    return next((f"{model['id']}@{e}" for e in EFFORTS if e in efforts), model["id"])


def candidates(models, rank, index, since, limit):
    """{step: [model@effort]}: for each step, models that cost no more than the one in use, new since `since` or
    popular now; the most intelligent first. Newer models of the same maker come before all others: they are the most
    likely successor."""
    by_id, out, seen = {m["id"]: m for m in models}, {}, set()
    for step, current in subtrans.TIERS.items():
        ref = by_id.get(current)
        top = call_price(ref) * 1.25 if ref else {1: 0.4, 2: 3.0}[step]
        found = []
        for m in models:
            slug = m.get("canonical_slug", "")
            if SKIP.search(m["id"]) or m["id"] in subtrans.TIERS.values() or m["id"] in seen or m.get("expiration_date"):
                continue
            if "text" not in m["architecture"]["output_modalities"] or not 0 < call_price(m) <= top:
                continue
            successor = bool(ref) and m["id"].split("/")[0] == current.split("/")[0] and m["created"] > ref["created"]
            if m["created"] < since and slug not in rank and not successor:
                continue
            found.append((not successor, -index.get(slug, 0), rank.get(slug, 999), m["id"]))
        out[step] = [f[-1] for f in sorted(found)[:limit]]
        seen |= set(out[step])
    return {s: [with_effort(by_id[i]) for i in ids] for s, ids in out.items()}


def read_json(path, default=None):
    if not os.path.exists(path):
        return default
    with open(path) as f:
        return json.load(f)


def spent(folder):
    """USD of this run. "reused" results were paid for in an earlier one."""
    calls = [read_json(f) for f in glob.glob(os.path.join(folder, "*__*.json"))]
    calls += read_json(os.path.join(folder, "judge.json"), [])
    return sum(c.get("usd") or 0 for c in calls if not c.get("reused"))


def translate(folder, models, passages, stop):
    todo = [(m, p) for p in passages for m in models if not os.path.exists(bench.result_file(folder, m, p["id"]))]
    for r in bench.in_parallel(lambda job: None if stop() else bench.run_one(folder, *job), todo, bench.WORKERS):
        if r:
            print(json.dumps({k: r[k] for k in ("model", "episode", "usd", "seconds", "missing", "error")}), flush=True)


def measure(folder, model, passages):
    """Figures of one model over the passages it translated, without a judge."""
    src = {p["id"]: p["src"] for p in passages}
    rs = [r for p in passages if (r := read_json(bench.result_file(folder, model, p["id"])))]
    if not rs:
        return None
    failed, shifted = [], []
    for r in rs:
        res, bad = subtrans.checks(list(enumerate(src[r["episode"]])), dict(enumerate(r["lines"])))
        shifted.append(res["shifted"])
        # one or two short sung or shouted lines stay the same in Dutch; under 5 lines that is not a fault
        bad = [b for b in bad if not (b == "untranslated" and res[b] * len(src[r["episode"]]) < 5)]
        if bad:
            failed.append(r["episode"])
    chars = sum(r["out_chars"] for r in rs) or 1
    scored = [r["chrF"] for r in rs if r.get("chrF") is not None]
    return {"model": model, "passages": len(rs), "failed": len(failed), "shifted": round(100 * st.mean(shifted), 2),
            "chrF": round(st.mean(scored), 1) if scored else None,
            "eur_per_episode": round(sum(r["usd"] for r in rs) * subtrans.EUR_PER_USD / chars * bench.EP_CHARS, 4),
            "sec_per_100_lines": round(st.mean(r["seconds"] for r in rs))}


def scores(judgements, model, judges=None):
    """{passage: mean score of these judges}, only passages that all of them scored. Default: the two of October 2026."""
    judges, by = judges or judge.JUDGES, {}
    for r in judgements:
        if r["model"] == model and r["judge"] in judges and isinstance(r.get("overall"), (int, float)):
            by.setdefault(r["segment"], {})[r["judge"]] = r["overall"]
    return {s: st.mean(v.values()) for s, v in by.items() if len(v) == len(judges)}


def mean(per_passage, only=None):
    v = [x for s, x in per_passage.items() if only is None or s in only]
    return round(st.mean(v), 1) if v else None


def compare(judgements, model, base):
    """Mean difference with the model in use on the same passages, with a 95 % bootstrap interval. The third judge counts
    wherever it scored both. Judges of the model's own maker don't count, as a precaution: a bias is possible, not shown."""
    by = {}
    for r in judgements:
        if r["model"] in (model, base) and isinstance(r.get("overall"), (int, float)) \
                and r["judge"].split("/")[0] != model.split("/")[0]:
            by.setdefault(r["segment"], {}).setdefault(r["judge"], {})[r["model"]] = r["overall"]
    d = [st.mean(both) for s in sorted(by) if (both := [v[model] - v[base] for v in by[s].values() if len(v) == 2])]
    if len(d) < 4:
        return None
    rnd = random.Random(1)
    means = sorted(st.mean(rnd.choices(d, k=len(d))) for _ in range(4000))
    return {"passages": len(d), "diff": round(st.mean(d), 1), "low": round(means[100], 1), "high": round(means[-101], 1)}


def verdict(new, base, diff):
    """Quality first, price second: 'better', 'better but dearer' (over 110 % of the price), 'as good and cheaper' (not
    lower on average, surely within 2 points, for at most 70 % of the price) or 'keep'."""
    # a failed passage is repaired in production, so one more is no reason to refuse a better model
    if not diff or new["failed"] / new["passages"] > base["failed"] / base["passages"] + 0.1:
        return "keep"
    if diff["low"] > 0:
        return "better" if new["eur_per_episode"] <= 1.1 * base["eur_per_episode"] else "better but dearer"
    if diff["diff"] >= 0 and diff["low"] > -2 and new["eur_per_episode"] <= 0.7 * base["eur_per_episode"]:
        return "as good and cheaper"
    return "keep"


def finalists(scores, prices, price_in_use):
    """The best candidate, and the best one that costs no more than the model in use (often the same)."""
    ranked = sorted(scores, key=lambda m: -scores[m])
    return list(dict.fromkeys(ranked[:1] + [m for m in ranked if prices[m] <= price_in_use * 1.1][:1]))


def make_testset(folder, out):
    """<name>.en.srt with a human <name>.nl.srt: two passages for round 1. <name>.en.srt alone: one for round 2."""
    passages = [{"round": 1, **p} for p in bench.pairs_with_dutch(folder)]
    for en in sorted(glob.glob(os.path.join(folder, "*.en.srt"))):
        lines = [x[2] for x in bench.parse_srt(en)]
        if len(lines) >= 300 and not os.path.exists(en[:-len(".en.srt")] + ".nl.srt"):
            i = len(lines) // 2
            passages.append({"round": 2, "title": os.path.basename(en)[:-len(".en.srt")], "src": lines[i:i + bench.LINES],
                             "ref": ""})
    if not passages:
        raise SystemExit(f"no usable .srt files in {folder}")
    bench.write_json(out, [{"id": i, **p} for i, p in enumerate(passages)])
    print(f"{len(passages)} passages in {out}: {sum(p['round'] == 1 for p in passages)} in round 1")


def gap(d):
    return f"{d['diff']:+.1f} ({d['low']:+.1f} to {d['high']:+.1f})" if d else "–"


def table(rows, columns):
    """columns: (header, function of a row that gives the text)"""
    out = ["| " + " | ".join(h for h, _ in columns) + " |", "|" + "---|" * len(columns)]
    out += ["| " + " | ".join("–" if (v := f(r)) is None else str(v) for _, f in columns) + " |" for r in rows]
    return "\n".join(out)


def figures(folder, passages, plan, judgements):
    """One row per tested model, best first."""
    first, rows = {p["id"] for p in passages if p["round"] == 1}, []
    for m in dict.fromkeys([*plan["base"].values(), *(m for ms in plan["steps"].values() for m in ms), "human"]):
        r = measure(folder, m, passages) or ({"model": m} if m == "human" else None)
        if not r:
            continue
        per, third = scores(judgements, m), scores(judgements, m, [judge.THIRD])
        look = scores(judgements, m, judge.JUDGES[:1])
        rows.append({**r, "in_use": m in plan["base"].values(), "judges": mean(per), "judged_passages": len(per),
                     "judges_round1": mean(per, first), "third_judge": mean(third), "third_passages": len(third),
                     "first_look": mean(look) if look and not per else None,
                     "against": {s: compare(judgements, m, b) for s, b in plan["base"].items() if b != m and m != "human"}})
    return sorted(rows, key=lambda r: (-(r["judges"] or 0), -(r["first_look"] or 0), -(r.get("chrF") or 0)))


def summary(rows, base, warnings):
    """One line per step in use: every model that would be a change for the better."""
    by, lines = {r["model"]: r for r in rows}, []
    for step, b in base.items():
        if b not in by:
            continue
        wins = {}
        for r in sorted((r for r in rows if r["against"].get(step)), key=lambda r: -r["against"][step]["diff"]):
            v = verdict(r, by[b], r["against"][step])
            if v != "keep":
                wins.setdefault(v, []).append(f"{r['model']} ({r['against'][step]['diff']:+.1f}, €{r['eur_per_episode']:.3f})")
        lines.append(f"- **Step {step}, {b}** (€{by[b]['eur_per_episode']:.3f} per episode): " + (
            "; ".join(f"{v}: {', '.join(ms)}" for v, ms in wins.items()) or "keep, nothing better or as good and cheaper") + ".")
    return "\n".join(lines + [f"- ⚠ {w}" for w in warnings])


def report(args, folder, passages, plan, judgements):
    rows, base = figures(folder, passages, plan, judgements), plan["base"]
    tested = [r["model"] for r in rows if r["model"] != "human"]
    usd = round(spent(folder), 2)
    intro = (f"Run {args.run}: {len({re.split('[@+]', m)[0] for m in tested})} models in {len(tested)} settings, "
             f"{len(passages)} passages, ${usd:.2f}.\n\n" + summary(rows, base, plan["warnings"]))

    def count(key, passages_key):
        return lambda r: f"{r[key]:.1f} ({r[passages_key]})" if r[key] else None
    price = ("€ / episode", lambda r: f"{r['eur_per_episode']:.3f}" if "eur_per_episode" in r else None)
    failed = ("Failed passages", lambda r: f"{r['failed']} of {r['passages']}" if "failed" in r else None)
    short = [("Model", lambda r: f"**{r['model']}**" if r["in_use"] else r["model"]),
             ("Judges", count("judges", "judged_passages")), ("Third judge", count("third_judge", "third_passages")),
             (f"Against {base[1]}", lambda r: "in use" if r["model"] == base[1] else gap(r["against"].get(1)))]
    full = [*short, (f"Against {base[2]}", lambda r: "in use" if r["model"] == base[2] else gap(r["against"].get(2))),
            ("Judges, round 1", lambda r: r["judges_round1"]), ("First look", lambda r: r["first_look"]),
            ("chrF", lambda r: r.get("chrF")), failed, price, ("s / 100 lines", lambda r: r.get("sec_per_100_lines"))]
    legend = ("Bold: in use. `@low` is the reasoning effort, `+tv` another prompt (`PROMPTS` in `bench.py`), human the human "
              "subtitle. Scores 0 to 100, in brackets the passages judged. Against: difference on the same passages with its "
              "95 % interval, without judges of the model's own maker.")
    judged = [r for r in rows if r["judges"]]
    os.makedirs(args.results, exist_ok=True)
    bench.write_json(os.path.join(args.results, f"{args.run}.json"), {
        "run": args.run, "usd": usd, "in_use": base, "judges": judge.JUDGES, "third_judge": judge.THIRD,
        "warnings": plan["warnings"], "models": rows}, indent=1)
    with open(os.path.join(args.results, f"{args.run}.md"), "w") as f:
        f.write(f"# Benchmark {args.run}\n\n{intro}\n\n{table(rows, full)}\n\n{legend} Judges, round 1: the method of October "
                "2026. A model without judges stopped earlier.\n")
    if args.readme:
        with open(args.readme) as f:
            text = f.read()
        a, b = text.index(MARK[0]) + len(MARK[0]), text.index(MARK[1])
        with open(args.readme, "w") as f:
            f.write(f"{text[:a]}\n{intro}\n\n{table(judged, [*short, failed, price])}\n\n{legend} The other "
                    f"{len(rows) - len(judged)} settings are in [the full table](bench/results/{args.run}.md).\n{text[b:]}")
    print(f"{intro}\n\n{table(judged, short)}")


def make_plan(args):
    """The models to test: {"steps": {step: [model@effort]}, "base": {step: the one in use}, "warnings": [...]}"""
    models = json.loads(get("/api/v1/models"))["data"]
    by_id = {m["id"]: m for m in models}
    rank, index = rankings(get("/rankings"))
    if not rank or not index:
        print("warning: could not read the rankings page, candidates are picked on price and age only", flush=True)
    steps = candidates(models, rank, index, dt.datetime.now().timestamp() - args.days * 86400, args.limit)
    for s, ms in steps.items():
        for m in ms:
            i = by_id[m.split("@")[0]]
            price, slug = per_million(i), i.get("canonical_slug")
            print(f"step {s}: {m:48} ${price[0]:.3f} / ${price[1]:.3f}  index {index.get(slug, '-')}"
                  f"  usage rank {rank.get(slug, '-')}")
    warnings = []
    for m in [*subtrans.TIERS.values(), subtrans.JUDGE, *judge.JUDGES, judge.THIRD]:
        end = by_id.get(m, {"expiration_date": "now"}).get("expiration_date")
        if end:
            warnings.append(f"OpenRouter stops serving {m} ({end}): replace it.")
    return {"steps": steps, "base": {s: with_effort(by_id.get(m, {"id": m})) for s, m in subtrans.TIERS.items()},
            "warnings": list(dict.fromkeys(warnings))}


def test_models(args, folder, passages, plan, extra):
    """Screening, first look, judges, finalists. Returns all judgements."""
    def stop():
        return spent(folder) >= args.budget

    first, second = ([p for p in passages if p["round"] == n] for n in (1, 2))
    in_use, steps = [*plan["base"].values()], plan["steps"]
    translate(folder, [*in_use, *(m for ms in steps.values() for m in ms)], first, stop)
    figure = {m: r for m in {*in_use, *(m for ms in steps.values() for m in ms)}
              if (r := measure(folder, m, first)) and r["passages"] == len(first)}
    allowed = {s: max(1, figure[b]["failed"] if b in figure else 0) for s, b in plan["base"].items()}
    passed = {s: [m for m in ms if m in figure and figure[m]["failed"] <= allowed[s]] for s, ms in steps.items()}
    spread = first[::max(1, len(first) // FIRST_LOOK)][:FIRST_LOOK]  # from different episodes
    seen = judge.run(folder, spread, [m for ms in passed.values() for m in ms], judge.JUDGES[:1], stop)
    ids, short = {p["id"] for p in spread}, {}
    for s, ms in passed.items():
        look = {m: mean(scores(seen, m, judge.JUDGES[:1]), ids) for m in ms}
        short[s] = sorted((m for m in ms if look[m]), key=lambda m: -look[m])[:SHORTLIST]
        short[s] += [m for m in ms if m in extra and m not in short[s]]
    print(f"to the judges: {short}", flush=True)
    judgements = judge.run(folder, first, [*in_use, *(m for ms in short.values() for m in ms), "human"], judge.JUDGES, stop)

    final, ids = list(extra), {p["id"] for p in first}
    for s, ms in short.items():  # round 1 only: on a rerun some models have round 2 scores and others don't
        score = {m: v for m in ms if (v := mean(scores(judgements, m), ids))}
        price = {m: figure[m]["eur_per_episode"] for m in score}
        final += finalists(score, price, figure.get(plan["base"][s], {"eur_per_episode": 0})["eur_per_episode"])
    final = list(dict.fromkeys([*in_use, *final]))
    print(f"finalists and in use: {final}", flush=True)
    translate(folder, final, second, stop)
    judge.run(folder, second, final, judge.JUDGES, stop)
    if stop():
        print(f"warning: the budget of ${args.budget} is used up, the results are partial", flush=True)
    return judge.run(folder, passages, final, [judge.THIRD], stop)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--testset", default="testset.json")
    ap.add_argument("--run", default=dt.date.today().strftime("%Y-%m"))
    ap.add_argument("--out", default="out", help="raw answers, one folder per run (holds subtitle text)")
    ap.add_argument("--results", default=os.path.join(HERE, "results"))
    ap.add_argument("--readme", help="README.md to update between the benchmark markers")
    ap.add_argument("--budget", type=float, default=5.0, help="USD for the whole run, earlier parts included")
    ap.add_argument("--limit", type=int, default=8, help="new candidates per step")
    ap.add_argument("--days", type=int, default=100, help="a model is new when it is younger than this")
    ap.add_argument("--extra", default="", help="models that go through every stage: step=model@effort,...")
    ap.add_argument("--dry-run", action="store_true", help="show the models and stop; costs nothing")
    ap.add_argument("--report-only", action="store_true", help="write the report from the stored answers; costs nothing")
    ap.add_argument("--make-testset", metavar="FOLDER", help="make --testset from a folder of .srt files and stop")
    args = ap.parse_args()
    if args.make_testset:
        return make_testset(args.make_testset, args.testset)

    folder = os.path.join(args.out, args.run)
    path = os.path.join(folder, "plan.txt")  # the chosen models, so a rerun tests the same ones
    saved = read_json(path)
    plan = {**saved, **{k: {int(s): v for s, v in saved[k].items()} for k in ("steps", "base")}} if saved else make_plan(args)
    extra = [e.partition("=")[::2] for e in filter(None, args.extra.split(","))]
    for step, m in extra:
        if m not in plan["steps"][int(step)]:
            plan["steps"][int(step)].append(m)
    if args.dry_run:
        return print(json.dumps(plan, indent=1))
    passages = read_json(args.testset)
    if not passages:
        raise SystemExit(f"no test set {args.testset}: make one with --make-testset")
    os.makedirs(folder, exist_ok=True)
    bench.write_json(path, plan)
    if args.report_only:
        judgements = read_json(os.path.join(folder, "judge.json"), [])
    elif bench.OR_KEY:
        judgements = test_models(args, folder, passages, plan, [m for _, m in extra])
    else:
        raise SystemExit("set OPENROUTER_KEY or OPENROUTER_KEY_FILE")
    return report(args, folder, passages, plan, judgements)


if __name__ == "__main__":
    main()
