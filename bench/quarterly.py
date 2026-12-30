#!/usr/bin/env python3
"""The whole benchmark in one run: is there a better or cheaper model than the ones in use? Run it every 3 months.

  OPENROUTER_KEY_FILE=bench.key python3 bench/quarterly.py --testset testset.json --run 2026-12

  1. candidates  new and popular models from OpenRouter's price list and rankings page (which also carries the
                 Artificial Analysis Intelligence Index), under the price of the step they could replace
  2. screen      every candidate translates the passages of round 1; the service's own free checks and chrF
  3. judge       the best few against the models in use: two blind judges on round 1, the finalists also on the
                 passages of round 2. Round 1 alone is the method of October 2026 (same passages, requests, judges and
                 average), so every run has figures that compare with the first one; round 2 and the paired
                 comparison came later, and so did the third judge for the finalists. A new way of measuring is added next to the old one, never instead of it
  4. report      results/<run>.md and .json, a verdict per step, and with --readme the table in the README

A rerun with the same --run continues where it stopped and pays for nothing twice. --budget (USD) stops new calls;
calls already running still finish. --dry-run shows the candidates and spends nothing.

The test set is a JSON list of {"id", "round": 1|2, "title", "src": [lines], "ref": "human Dutch, or empty"}. Keep the
same file every quarter, or runs don't compare; make one with --make-testset. It holds copyrighted subtitles: never
commit it. The results hold scores only.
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
    popular now; the most intelligent first. Newer models of the same maker always take part: they are the most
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


def load_results(folder, model, passages):
    out = []
    for p in passages:
        f = bench.result_file(folder, model, p["id"])
        if os.path.exists(f):
            with open(f) as fh:
                out.append(json.load(fh))
    return out


def spent(folder):
    usd = 0.0
    for f in glob.glob(os.path.join(folder, "*.json")):
        with open(f) as fh:
            d = json.load(fh)
        if os.path.basename(f) == "judge.json":
            usd += sum(r.get("usd") or 0 for r in d)
        elif isinstance(d, dict) and not d.get("reused"):  # reused: translated and paid for in an earlier run
            usd += d.get("usd") or 0
    return usd


def translate(folder, models, passages, stop):
    todo = [(m, p) for p in passages for m in models if not os.path.exists(bench.result_file(folder, m, p["id"]))]

    def one(job):
        if stop():
            return None
        return bench.run_one(*job)

    for r in bench.in_parallel(one, todo, bench.WORKERS):
        if r:
            print(json.dumps({k: r[k] for k in ("model", "episode", "chrF", "usd", "seconds", "missing", "error")}),
                  flush=True)


def measure(folder, model, passages):
    """Screening figures of one model over the passages it translated."""
    src = {p["id"]: p["src"] for p in passages}
    rs = load_results(folder, model, passages)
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
            "eur_per_episode": round(sum(r["usd"] for r in rs) * bench.EUR_PER_USD / chars * bench.EP_CHARS, 4),
            "sec_per_100_lines": round(st.mean(r["seconds"] for r in rs))}


def score_per_passage(judgements, model):
    """{passage: mean of the two judges of October 2026}, only passages that both scored."""
    by = {}
    for r in judgements:
        if r["model"] == model and r["judge"] in judge.JUDGES and isinstance(r.get("overall"), (int, float)):
            by.setdefault(r["segment"], {})[r["judge"]] = r["overall"]
    return {s: st.mean(v.values()) for s, v in by.items() if len(v) == len(judge.JUDGES)}


def third_score(judgements, model):
    v = [r["overall"] for r in judgements if r["model"] == model and r["judge"] == judge.THIRD
         and isinstance(r.get("overall"), (int, float))]
    return f"{st.mean(v):.1f} ({len(v)})" if v else None


def compare(judgements, model, base):
    """Mean difference with the model in use on the same passages, with a 95 % bootstrap interval. Judges of the
    model's own maker don't count: in December 2026 GPT-6 Sol put GPT-6.1 Terra 6 points above GPT-6 Luna, where the
    judge of another maker saw no difference. The third judge counts wherever it scored both."""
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


def make_testset(pairs, out):
    """<name>.en.srt with <name>.nl.srt (human Dutch): two passages for round 1. <name>.en.srt alone: one for round 2."""
    bench.PAIRS, bench.N_EP = pairs, 99
    try:
        passages = [{**p, "round": 1} for p in bench.test_set()]
    except SystemExit:  # no pairs: a set without human Dutch still works, without chrF and anchor
        passages = []
    for en in sorted(glob.glob(os.path.join(pairs, "*.en.srt"))):
        if os.path.exists(en[:-len(".en.srt")] + ".nl.srt"):
            continue
        lines = [x[2] for x in bench.parse_srt(en)]
        i = len(lines) // 2
        if len(lines) >= 300:
            passages.append({"id": len(passages), "round": 2, "title": os.path.basename(en)[:-len(".en.srt")],
                             "src": lines[i:i + bench.LINES], "ref": ""})
    with open(out, "w") as f:
        json.dump(passages, f, ensure_ascii=False)
    print(f"{len(passages)} passages in {out}: {sum(p['round'] == 1 for p in passages)} in round 1")


def table(rows):
    def num(v, form="{}"):
        return "–" if v is None else form.format(v)
    out = ["| Model | Judges, round 1 (October method) | Judges, all passages | Third judge "
           "| Against the model in use (95 % interval) | chrF | Failed passages | € / episode | s / 100 lines |",
           "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        d = r.get("diff")
        diff = "in use" if r.get("in_use") else f"{d['diff']:+} ({d['low']:+} to {d['high']:+})" if d else "–"
        name = f"**{r['model']}**" if r.get("in_use") else r["model"]
        more = f"{r['judges']} ({r['judged_passages']})" if r.get("judges") else "–"
        out.append(f"| {name} | {num(r.get('judges_round1'))} | {more} | {num(r.get('third_judge'))} | {diff} | {num(r.get('chrF'))} | "
                   f"{num(r.get('failed'))}{' of ' + str(r['passages']) if r.get('passages') else ''} | "
                   f"{num(r.get('eur_per_episode'), '{:.3f}')} | {num(r.get('sec_per_100_lines'))} |")
    return "\n".join(out) + ("\n\nBold: in use. `@low` is the reasoning effort, `+tv` another prompt (`PROMPTS` in `bench.py`). "
                             "In brackets: how many passages were judged. The comparison leaves out judges of the model's own maker. Models without a score stopped at the screening.")


def report(args, folder, passages, base, steps, judgements, warnings):
    first = [p for p in passages if p["round"] == 1]
    tested = sorted({m for ms in steps.values() for m in ms} | set(base.values()))
    rows = []
    for m in tested:
        r = measure(folder, m, passages)
        if not r:
            continue
        step = next((s for s, b in base.items() if b == m), None) or next(s for s, ms in steps.items() if m in ms)
        per = score_per_passage(judgements, m)
        old = [v for k, v in per.items() if k in {p["id"] for p in first}]
        r.update(judges_round1=round(st.mean(old), 1) if old else None, step=step, in_use=m in base.values(), judged_passages=len(per),
                 judges=round(st.mean(per.values()), 1) if per else None)
        # against both steps: a model tested for step 2 may be good enough to do step 1 as well
        r["against"] = {s: compare(judgements, m, b) for s, b in base.items() if m != b}
        r["diff"], r["third_judge"] = r["against"].get(step), third_score(judgements, m)
        rows.append(r)
    human = score_per_passage(judgements, "human")
    if human:
        rows.append({"model": "human subtitle (anchor)", "judges_round1": round(st.mean(human.values()), 1), "judges": round(st.mean(human.values()), 1), "passages": None,
                     "judged_passages": len(human), "step": 0})
    by = {r["model"]: r for r in rows}
    lines = []
    for step, b in base.items():
        if b not in by:
            continue
        found = [(verdict(r, by[b], r["against"][step]), r) for r in rows if step in r.get("against", {})]
        wins = [r for v, r in sorted(((v, r) for v, r in found if v != "keep"),
                                     key=lambda vr: -vr[1]["against"][step]["diff"])]
        lines.append(f"- **Step {step}** ({b}): " + ("; ".join(
            f"{r['model']} is {verdict(r, by[b], r['against'][step])}, {r['against'][step]['diff']:+} points on "
            f"{r['against'][step]['passages']} passages for "
            f"€{r['eur_per_episode']:.3f} instead of €{by[b]['eur_per_episode']:.3f} per episode" for r in wins[:4])
            or "keep it, no tested model is better or as good and cheaper") + ".")
    lines += [f"- ⚠ {w}" for w in warnings]
    rows.sort(key=lambda r: (-(r.get("judges_round1") or 0), -(r.get("chrF") or 0)))
    text = (f"Run {args.run}: {len({re.split('[@+#]', m)[0] for m in tested})} models in {len(tested)} settings, {len(first)} passages in round 1 and "
            f"{len(passages) - len(first)} in round 2, ${spent(folder):.2f}.\n\n" + "\n".join(lines) + "\n\n" + table(rows))
    os.makedirs(args.results, exist_ok=True)
    with open(os.path.join(args.results, f"{args.run}.json"), "w") as f:
        json.dump({"run": args.run, "usd": round(spent(folder), 2), "in_use": base, "judges": judge.JUDGES, "third_judge": judge.THIRD,
                   "warnings": warnings, "models": rows}, f, indent=1)
        f.write("\n")
    with open(os.path.join(args.results, f"{args.run}.md"), "w") as f:
        f.write(f"# Benchmark {args.run}\n\n{text}\n")
    if args.readme:
        with open(args.readme) as f:
            readme = f.read()
        a, b = readme.index(MARK[0]) + len(MARK[0]), readme.index(MARK[1])
        with open(args.readme, "w") as f:
            f.write(readme[:a] + "\n" + text + "\n" + readme[b:])
    print(text)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--testset", default="testset.json")
    ap.add_argument("--run", default=dt.date.today().strftime("%Y-%m"))
    ap.add_argument("--out", default="out", help="raw answers, one folder per run (holds subtitle text)")
    ap.add_argument("--results", default=os.path.join(HERE, "results"))
    ap.add_argument("--readme", help="README.md to update between the benchmark markers")
    ap.add_argument("--budget", type=float, default=5.0, help="USD for the whole run")
    ap.add_argument("--limit", type=int, default=8, help="new candidates per step")
    ap.add_argument("--days", type=int, default=100, help="a model is new when it is younger than this")
    ap.add_argument("--extra", default="", help="more models to test: step=model@effort,...")
    ap.add_argument("--only-extra", action="store_true", help="test --extra only, no automatic candidates")
    ap.add_argument("--shortlist", type=int, default=3, help="candidates per step that go to the judges")
    ap.add_argument("--judge", default="", help="models that go to the judges whatever their screening: model@effort,...")
    ap.add_argument("--final", default="", help="models that also go to round 2 whatever their score: model@effort,...")
    ap.add_argument("--third", default="", help="models for the third judge (default: in use and finalists)")
    ap.add_argument("--report-only", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--make-testset", metavar="PAIRS", help="make --testset from a folder of .srt files and stop")
    args = ap.parse_args()
    if args.make_testset:
        return make_testset(args.make_testset, args.testset)

    folder = os.path.join(args.out, args.run)
    os.makedirs(folder, exist_ok=True)
    plan = os.path.join(folder, "plan.txt")  # the chosen models, so a rerun tests the same ones (not .json: no result)
    if os.path.exists(plan):
        with open(plan) as f:
            saved = json.load(f)
        steps, base = ({int(k): v for k, v in saved[n].items()} for n in ("steps", "base"))
        warnings = saved["warnings"]
        for e in filter(None, args.extra.split(",")):  # a rerun can add models to the plan
            step, _, m = e.partition("=")
            if m not in steps[int(step)]:
                steps[int(step)].append(m)
        with open(plan, "w") as f:
            json.dump({"steps": steps, "base": base, "warnings": warnings}, f)
    else:
        models = json.loads(get("/api/v1/models"))["data"]
        by_id = {m["id"]: m for m in models}
        rank, index = rankings(get("/rankings"))
        if not rank or not index:
            print("warning: could not read the rankings page, candidates are picked on price and age only", flush=True)
        since = dt.datetime.now().timestamp() - args.days * 86400
        steps = {1: [], 2: []} if args.only_extra else candidates(models, rank, index, since, args.limit)
        for e in filter(None, args.extra.split(",")):
            step, _, m = e.partition("=")
            if m not in steps[int(step)]:
                steps[int(step)].append(m)
        warnings = []
        for m in [*subtrans.TIERS.values(), subtrans.JUDGE]:
            if m not in by_id:
                warnings.append(f"{m} is no longer on OpenRouter: replace it now.")
            elif by_id[m].get("expiration_date"):
                warnings.append(f"OpenRouter stops serving {m} on {by_id[m]['expiration_date']}: replace it before then.")
        base = {s: with_effort(by_id.get(m, {"id": m})) if m in subtrans.REASONING else m for s, m in subtrans.TIERS.items()}
        for s, ms in steps.items():
            for m in ms:
                i = by_id.get(re.split(r"[@+#]", m)[0], {})
                slug = i.get("canonical_slug")
                print(f"step {s}: {m:48} ${per_million(i)[0]:.3f} / ${per_million(i)[1]:.3f}  index {index.get(slug, '-')}"
                      f"  usage rank {rank.get(slug, '-')}")
        print("\n".join(f"warning: {w}" for w in warnings), flush=True)
        if args.dry_run:
            return None
        with open(plan, "w") as f:
            json.dump({"steps": steps, "base": base, "warnings": warnings}, f)

    with open(args.testset) as f:
        passages = json.load(f)
    first, second = ([p for p in passages if p["round"] == n] for n in (1, 2))

    def stop():
        return spent(folder) >= args.budget

    judgements = []
    if args.report_only:
        if os.path.exists(os.path.join(folder, "judge.json")):
            with open(os.path.join(folder, "judge.json")) as f:
                judgements = json.load(f)
    else:
        if not bench.OR_KEY:
            raise SystemExit("set OPENROUTER_KEY or OPENROUTER_KEY_FILE")
        bench.OUT = folder
        everyone = [*base.values(), *(m for ms in steps.values() for m in ms)]
        translate(folder, everyone, first, stop)
        short = []
        for s, ms in steps.items():
            got = [r for r in (measure(folder, m, first) for m in ms) if r and r["passages"] == len(first)]
            allowed = max(1, (measure(folder, base[s], first) or {"failed": 0})["failed"])
            good = [r for r in got if r["failed"] <= allowed]
            short += [r["model"] for r in sorted(good, key=lambda r: -(r["chrF"] or 0))[:args.shortlist]]
            short += [r["model"] for r in good if "+" in r["model"] and r["model"] not in short]  # another prompt
        short += [m for m in filter(None, args.judge.split(",")) if m not in short]
        print(f"to the judges: {short}", flush=True)
        judgements = judge.run(folder, first, [*base.values(), *short, "human"], judge.JUDGES, stop)
        if second:
            final = []
            for step, ms in steps.items():
                # round 1 only: on a rerun some models already have round 2 scores, on passages the others don't have
                ids = {p["id"] for p in first}
                per = {m: score_per_passage([r for r in judgements if r["segment"] in ids], m) for m in ms if m in short}
                figures = {m: measure(folder, m, first) for m in [base[step], *(m for m in per if per[m])]}
                prices = {m: r["eur_per_episode"] for m, r in figures.items() if r}
                final += finalists({m: st.mean(v.values()) for m, v in per.items() if v and m in prices}, prices,
                                   prices.get(base[step], 0))
            final += [m for m in filter(None, args.final.split(",")) if m not in final]
            print(f"finalists: {final}", flush=True)
            translate(folder, [*base.values(), *final], second, stop)
            judgements = judge.run(folder, second, [*base.values(), *final], judge.JUDGES, stop)
            third = args.third.split(",") if args.third else [*base.values(), *final]
            judgements = judge.run(folder, passages, third, [judge.THIRD], stop)
        if stop():
            print(f"warning: the budget of ${args.budget} is used up, the results are partial", flush=True)
            warnings = [*warnings, f"The budget of ${args.budget} ran out: these results are partial."]
    return report(args, folder, passages, base, steps, judgements, warnings)


if __name__ == "__main__":
    main()
