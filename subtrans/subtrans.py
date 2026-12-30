#!/usr/bin/env python3
"""subtrans: an LLM subtitle translation service with tiered model routing, free quality checks and exact
cost per call. Python standard library only.

It speaks the Lingarr API that Bazarr uses for its "lingarr" translator: Bazarr POSTs /api/translate/content with
{"lines": [{"position": n, "line": "..."}], "title", "sourceLanguage", "targetLanguage", "translatedSubtitlePath", ...}
and expects [{"position": n, "line": "..."}] back.
  - step 1 = TIER1 (cheap model), step 2 = TIER2 (better model), both via OpenRouter, picked with the benchmark in
    ../bench. A file starts at step 2 while the month is within BEST_FIRST_EUR, else at step 1, unless POST /api/tier
    set its step.
  - 100-line batches with the benchmark's prompt; a batch with missing or unparsable lines is retried once, then sent
    to the other step's model, so one bad batch never leaves English on screen.
  - free quality checks on every translation (missing lines, English left in, odd line lengths, text shifted onto
    neighbouring lines; calibrated on the benchmark). Step 1 fails a check -> only the failing batches are redone
    (step 1 at a higher reasoning effort, then step 2), then the whole file with step 2 if it still fails; still
    failing = weak. JUDGE scores a 100-line sample of a random JUDGE_RATE share of translations, for the quality
    figure only.
  - every call's exact cost (OpenRouter usage.cost, USD) is logged to $DATA/costs.jsonl; per file: $DATA/state.json.
GET /api/state (per file), GET /api/stats (totals, this month, per step, OpenRouter key usage), POST /api/tier.
"""
import concurrent.futures as cf
import datetime as dt
import http.server
import json
import os
import random
import re
import threading
import time
import urllib.error
import urllib.request

DATA = os.environ.get("DATA", "/data")
PORT = int(os.environ.get("PORT", 9876))
KEY_FILE = os.environ.get("OPENROUTER_KEY_FILE", "/run/secrets/openrouter/subtitles.key")


def key():
    """Read on every call, so a rotated key works without a restart. Mount the key's folder, not the file: a
    replaced file is a new inode that a single-file bind mount never sees."""
    with open(KEY_FILE) as f:
        return f.read().strip()


TIERS = {1: os.environ.get("TIER1", "openai/gpt-6-luna"), 2: os.environ.get("TIER2", "openai/gpt-6.2-sol")}
# Quality first within a budget: a file starts at step 2 (the better model) until this month's calls have cost this much,
# then at step 1 until the month ends. 0 = always start at step 1. It is a target: a file that has started is finished,
# and failing batches may still go to step 2. The hard limit is the monthly cap of the OpenRouter key.
BEST_FIRST_EUR = float(os.environ.get("BEST_FIRST_EUR", 0))
JUDGE = os.environ.get("JUDGE", "anthropic/claude-sonnet-5.5")
THRESHOLD = int(os.environ.get("THRESHOLD", 72))
JUDGE_RATE = float(os.environ.get("JUDGE_RATE", 0.2))  # spot check: 1 in 5 translations
# free checks: share of lines (shift: of 8-line windows) above which a translation fails. Calibrated on the benchmark:
# good models 0-0.5 % shifted windows, models that shift lines 2-30 %
LIMITS = {"missing": 0.02, "untranslated": 0.03, "odd_length": 0.03, "shifted": 0.015}
# Japanese translated from a speech-to-text transcript (None = measured, never fails): the shift check compares line
# lengths, but a transcript cuts sentences into 2-second cues and Japanese (verb last) moves clauses across them, so
# good translations scored 1.5-9 %. Japanese from normal English subtitles scored about 1 % and keeps the check.
# Transcript sources: file names in $DATA/whisper_sources.json (optional, a JSON list written by whatever made them)
WHISPER_JA_LIMITS = {"shifted": None}
BATCH = 100
# as benchmarked
REASONING = {m: {"effort": "low"} for m in ("openai/gpt-6-luna", "openai/gpt-6.1-terra", "openai/gpt-6.2-sol",
                                            "openai/gpt-6.3-astra", "anthropic/claude-sonnet-5.6", "google/gemini-3.8-flash")}
MAX_TOKENS = 24000  # OpenRouter reserves credit for this much per running call; 100 lines need about 4,000
# retries of failing batches before step 2 (measured per 100 lines: Luna low $0.00085, medium $0.0012, high $0.0017,
# xhigh $0.0027, Gemini 3.7 Flash $0.011). Luna's shifts are random (high shifted a batch that low/medium/xhigh did
# not), so another Luna pass usually comes out clean; more effort is no guarantee
RETRY_EFFORTS = os.environ.get("RETRY_EFFORTS", "medium,high,xhigh").split(",")
EUR_PER_USD = float(os.environ.get("EUR_PER_USD", 0.86))
LANG = {"nl": "Dutch", "en": "English", "ja": "Japanese"}
# odd_length check: allowed translated/English character ratio per target language. Japanese needs far fewer
# characters than English (typically 0.3-0.6x), so the Dutch range would fail almost every line
RATIO = {"Japanese": (0.12, 1.3)}
DEFAULT_RATIO = (0.4, 2.2)
LOCK = threading.Lock()

INSTRUCTION = """You are an assistant that translates subtitles to {lang}.
    You will receive the following JSON type:

    class SubtitleObject(typing.TypedDict):
        index: str
        content: str

    Request: list[SubtitleObject]

    The 'index' key is the index of the subtitle dialog.
    The 'content' key is the dialog to be translated.

    The indices must remain the same in the response as in the request.
    Dialogs must be translated as they are without any changes.
    If a line has a comma or multiple sentences, try to keep one line to about 40-50 characters.
    """
RUBRIC = """You are a senior Dutch subtitle editor reviewing a Dutch subtitle for a TV series, against the English
original. Lines are numbered on both sides and must correspond one to one: Dutch text that belongs to another English
line is a serious meaning error (it appears at the wrong moment on screen).

Score 0-100 each:
- accuracy: meaning preserved, including context, idioms, tone, who is addressed; omissions a good subtitler would
  make for brevity are fine, wrong meaning or text on the wrong line is not
- fluency: natural spoken Dutch as on Dutch television, no anglicisms or literal word order
- style: usable as subtitles: concise, readable, consistent names and forms of address (je/u), nothing left in English
- overall: 90+ professional broadcast quality; 80 good, a few minor issues; 70 understandable but clearly
  machine-like or with a couple of meaning errors; 60 several meaning errors; below 50 misleading or broken

List at most 5 of the most serious problems (line number, short note in English).
Answer ONLY with JSON: {"accuracy": n, "fluency": n, "style": n, "overall": n,
 "problems": [{"line": n, "type": "meaning|fluency|style|untranslated|misaligned", "note": "..."}]}"""


def now():
    return dt.datetime.now().isoformat(timespec="seconds")


def load(name, default):
    try:
        with open(os.path.join(DATA, name)) as f:
            return json.load(f)
    except (OSError, ValueError):
        return default


def save(name, obj):
    tmp = os.path.join(DATA, f".{name}.tmp")
    with open(tmp, "w") as f:
        json.dump(obj, f, ensure_ascii=False)
    os.replace(tmp, os.path.join(DATA, name))


def log_cost(kind, model, usd, title, extra=None):
    with LOCK, open(os.path.join(DATA, "costs.jsonl"), "a") as f:
        f.write(json.dumps({"t": now(), "kind": kind, "model": model, "usd": usd, "title": title, **(extra or {})},
                           ensure_ascii=False) + "\n")


def post(body, api_key, timeout=600):
    """One chat completion. OpenRouter keeps a waiting connection alive with blanks, so the socket's own timeout never
    fires on a call that hangs: the deadline here covers the whole call."""
    req = urllib.request.Request("https://openrouter.ai/api/v1/chat/completions", data=json.dumps(body).encode(),
                                 method="POST", headers={"Content-Type": "application/json",
                                                         "Authorization": f"Bearer {api_key}", "X-Title": "subtrans"})
    deadline, data = time.time() + timeout, b""
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            while chunk := r.read1(65536):
                data += chunk
                if time.time() > deadline:
                    raise RuntimeError(f"no complete answer in {timeout} s")
    except urllib.error.HTTPError as e:  # the reason is in the body
        raise RuntimeError(f"HTTP {e.code}: {e.read().decode('utf-8', 'replace')[:300]}") from None
    answer = json.loads(data)
    if "error" in answer:
        raise RuntimeError(str(answer["error"])[:200])
    return answer


def openrouter(model, system, user, extra=None, timeout=600):
    r = post({"model": model, "usage": {"include": True}, "max_tokens": MAX_TOKENS,
              "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}], **(extra or {})},
             key(), timeout)
    return (r["choices"][0]["message"].get("content") or ""), float((r.get("usage") or {}).get("cost") or 0)


def parse(text, wanted):
    m = re.search(r"\[.*\]", text or "", re.S)
    try:
        items = json.loads(m.group(0)) if m else []
    except ValueError:
        items = []
    got = {str(i.get("index")): (i.get("content") or "").strip() for i in items if isinstance(i, dict)}
    return {k: got[k] for k in wanted if got.get(k)}


def costs(month=""):
    """The logged calls, of one month ("2026-12") or all."""
    calls = []
    try:
        with open(os.path.join(DATA, "costs.jsonl")) as f:
            for line in f:
                try:
                    calls.append(json.loads(line))
                except ValueError:  # a half-written line must not stop a translation
                    pass
    except OSError:
        pass
    return [c for c in calls if c["t"].startswith(month)]


def eur(calls):
    return round(sum(c["usd"] for c in calls) * EUR_PER_USD, 3)


def this_month():
    return dt.date.today().strftime("%Y-%m")


def start_step(lang):
    """The benchmark is Dutch, so other languages always start at step 1."""
    return 2 if BEST_FIRST_EUR and lang == "Dutch" and eur(costs(this_month())) < BEST_FIRST_EUR else 1


def translate_batch(batch, tier, lang, title, effort=None):
    """batch: [(position, line)] -> ({position: dutch}, usd, model used). effort: Luna's reasoning effort override."""
    wanted = [str(p) for p, _ in batch]
    payload = json.dumps([{"index": str(p), "content": line} for p, line in batch], ensure_ascii=False)
    usd, out = 0.0, {}
    for model in (TIERS[tier], TIERS[tier], TIERS[2 if tier == 1 else 1]):  # retry once, then the other model
        try:
            reasoning = {"effort": effort} if effort and model == TIERS[1] else REASONING.get(model)
            text, cost = openrouter(model, INSTRUCTION.format(lang=lang), payload,
                                    {"reasoning": reasoning} if reasoning else None)
        except Exception as e:  # noqa: BLE001
            print(f"{now()} {title}: {model} batch error {str(e)[:250]}", flush=True)
            time.sleep(5)
            continue
        usd += cost
        log_cost("translate", model, cost, title)
        got = parse(text, wanted)
        out.update({int(k): v for k, v in got.items()})  # back to Bazarr's integer positions
        if len(out) >= len(wanted) * 0.98:
            return out, usd, model
    if not out:
        raise RuntimeError("batch failed with both models")
    return out, usd, model


def judge(lines, translated, title):
    """Score a 100-line sample from the middle; returns (score dict, usd)."""
    pos = [p for p, _ in lines]
    mid = max(0, len(pos) // 2 - BATCH // 2)
    sample = lines[mid:mid + BATCH]
    en = "\n".join(f"{i + 1}. {l.replace(chr(10), ' / ')}" for i, (_, l) in enumerate(sample))
    nl = "\n".join(f"{i + 1}. {translated.get(p, '').replace(chr(10), ' / ')}" for i, (p, _) in enumerate(sample))
    try:
        text, usd = openrouter(JUDGE, RUBRIC, f"ENGLISH ({title}):\n{en}\n\nDUTCH SUBTITLE:\n{nl}",
                               {"temperature": 0}, timeout=300)
        m = re.search(r"\{.*\}", text, re.S)
        res = json.loads(m.group(0))
    except Exception as e:  # noqa: BLE001
        return {"overall": None, "error": str(e)[:150]}, 0.0
    log_cost("judge", JUDGE, usd, title)
    return res, usd


def clean(x):
    return re.sub(r"<[^>]+>|\{[^}]+\}", "", x or "").replace("\n", " ").strip()


def corr(a, b):
    n = len(a)
    ma, mb = sum(a) / n, sum(b) / n
    va, vb = sum((x - ma) ** 2 for x in a), sum((y - mb) ** 2 for y in b)
    return sum((x - ma) * (y - mb) for x, y in zip(a, b)) / (va * vb) ** 0.5 if va and vb else 0.0


def checks(lines, translated, lang="Dutch", whisper=False):
    """Free quality checks -> ({name: share}, [failed names]). No LLM involved."""
    lo, hi = RATIO.get(lang, DEFAULT_RATIO)
    n = max(1, len(lines))
    missing = sum(1 for p, _ in lines if not clean(translated.get(p)))
    untr = sum(1 for p, en in lines if len(clean(en).split()) >= 4 and clean(translated.get(p)).lower() == clean(en).lower())
    longs = [(len(clean(en)), len(clean(translated.get(p)))) for p, en in lines if len(clean(en)) >= 25]
    odd = sum(1 for e, d in longs if d and not lo <= d / e <= hi)
    # text shifted to a neighbouring line: in an 8-line window the Dutch lengths follow the English lengths of the
    # line before/after better than their own
    E = [len(clean(en)) for _, en in lines]
    D = [len(clean(translated.get(p))) for p, _ in lines]
    wins = bad = 0
    for s in range(1, len(lines) - 9, 4):
        own = corr(E[s:s + 8], D[s:s + 8])
        near = max(corr(E[s - 1:s + 7], D[s:s + 8]), corr(E[s + 1:s + 9], D[s:s + 8]))
        wins += 1
        bad += near > own + 0.25 and own < 0.6
    res = {"missing": missing / n, "untranslated": untr / n, "odd_length": odd / max(1, len(longs)),
           "shifted": bad / max(1, wins)}
    lim = {**LIMITS, **(WHISPER_JA_LIMITS if whisper and lang == "Japanese" else {})}
    return {k: round(v, 4) for k, v in res.items()}, [k for k, v in res.items() if lim[k] is not None and v > lim[k]]


def batches(lines):
    return [lines[i:i + BATCH] for i in range(0, len(lines), BATCH)]


def translate_all(lines, tier, lang, title, effort=None):
    translated, usd, models = {}, 0.0, set()
    with cf.ThreadPoolExecutor(max_workers=3) as pool:
        for out, cost, model in pool.map(lambda b: translate_batch(b, tier, lang, title, effort), batches(lines)):
            translated.update(out)
            usd += cost
            models.add(model)
    return translated, usd, models


def repair(lines, translated, start, lang, title, whisper):
    """Redo what fails the free checks, right away; changes `translated`. Returns (redo log, usd, models, last step).

    A shift or a skipped stretch usually sits in one or two batches, so only the batches that fail on their own are redone:
    by step 1 at each of RETRY_EFFORTS, then step 2 (step 2 first when the file started there). The whole file is checked
    after each pass; if it still fails at the end, the step that didn't start redoes all of it."""
    def faults(part, tr):
        """How far a translation is over the limits, all checks together; 0 = passes."""
        res, bad = checks(part, tr, lang, whisper)
        return sum(res[k] / LIMITS[k] for k in bad)

    cheap, strong = [(1, e, False) for e in RETRY_EFFORTS if e], [(2, None, False)]
    passes = (cheap + strong if start == 1 else strong + cheap) + [(3 - start, None, True)]
    log, usd, models, last = [], 0.0, set(), start
    for step, effort, whole in passes:
        check, failed = checks(lines, translated, lang, whisper)
        if not failed:
            break
        parts = [lines] if whole else [b for b in batches(lines) if faults(b, translated)]
        if not parts:
            continue
        print(f"{now()} {title}: {failed} {check}, redo {'the whole file' if whole else f'{len(parts)} batches'} with "
              f"{TIERS[step]}{' ' + effort if effort else ''}", flush=True)
        try:
            fixed, cost, used = translate_all([x for part in parts for x in part], step, lang, title, effort)
        except RuntimeError:  # OpenRouter refuses both models: keep the translation there is, marked weak
            break
        for part in parts:  # a retry can come out worse than what it replaces: keep the version that fails less
            new = {p: fixed.get(p) or translated.get(p, "") for p, _ in part}
            if faults(part, new) <= faults(part, translated):
                translated.update({p: v for p, v in new.items() if v})
        usd, models, last = usd + cost, models | used, step
        log.append({"model": TIERS[step], "effort": effort, "batches": "all" if whole else len(parts),
                    "failed": checks(lines, translated, lang, whisper)[1]})
    return log, usd, models, last


def handle_translate(req):
    lines = [(int(x["position"]), x["line"]) for x in req.get("lines", []) if str(x.get("line", "")).strip()]
    title = req.get("title") or "?"
    lang = LANG.get((req.get("targetLanguage") or "nl")[:2], req.get("targetLanguage") or "Dutch")
    # state is kept per translated file; without a path, per title and language, so two languages don't share one entry
    path = req.get("translatedSubtitlePath") or (title if lang == "Dutch" else f"{title} [{lang}]")
    before = load("state.json", {}).get(path) or {}
    tier = start = int(before.get("next_tier") or start_step(lang))
    # the source subtitle's file name comes after " · " in the title Bazarr sends
    whisper = title.split(" · ")[-1] in load("whisper_sources.json", [])
    t0 = time.time()
    translated, usd, models = translate_all(lines, start, lang, title)
    check, failed = checks(lines, translated, lang, whisper)
    first = None
    if failed:
        first = {"model": TIERS[start], "checks": check, "failed": failed}
        first["redo"], more, used, tier = repair(lines, translated, start, lang, title, whisper)
        usd, models = usd + more, models | used
        check, failed = checks(lines, translated, lang, whisper)
    missing = len(lines) - len(translated)
    # the judge rubric is for Dutch; other target languages only get the free checks
    score, judge_usd = (judge(lines, translated, title) if lang == "Dutch" and random.random() < JUDGE_RATE
                        else ({}, 0.0))
    overall = score.get("overall")
    entry = {"title": title, "lang": lang, "tier": tier, "model": TIERS[tier], "models_used": sorted(models),
             "lines": len(lines), "missing": missing, "whisper_source": whisper, "checks": check,
             "failed_checks": failed, "start": start, "step1": first if start == 1 else None,
             "step2": first if start == 2 else None,
             "score": overall, "accuracy": score.get("accuracy"), "fluency": score.get("fluency"),
             "problems": (score.get("problems") or [])[:5], "weak": bool(failed), "usd": round(usd, 5),
             "judge_usd": round(judge_usd, 5), "seconds": round(time.time() - t0), "at": now(),
             "history": (before.get("history") or [])[-4:]
             + [{"tier": tier, "score": overall, "failed": failed, "at": now()}]}
    with LOCK:
        state = load("state.json", {})
        state[path] = entry
        save("state.json", state)
    print(f"{now()} {title}: step {tier} {TIERS[tier]} {len(lines)} lines, {missing} missing, checks "
          f"{'OK' if not failed else failed}, score {overall}, "
          f"${usd + judge_usd:.4f}, {entry['seconds']} s", flush=True)
    # untranslated lines keep their English text (Bazarr only replaces positions it gets back)
    return [{"position": p, "line": translated[p]} for p, _ in lines if p in translated]


_balance = {"at": 0, "data": {}}


def balance():
    if time.time() - _balance["at"] > 600:
        try:
            req = urllib.request.Request("https://openrouter.ai/api/v1/key", headers={"Authorization": f"Bearer {key()}"})
            d = json.load(urllib.request.urlopen(req, timeout=20)).get("data", {})
            _balance.update(at=time.time(), data={k: d.get(k) for k in ("usage", "usage_monthly", "usage_daily",
                                                                         "limit", "limit_remaining")})
        except Exception as e:  # noqa: BLE001
            _balance["data"]["error"] = str(e)[:100]
    return _balance["data"]


def first_checks(cur, days=30):
    """How often the first translation of a file fails a free check, whichever step made it, over the last `days` days.
    /test paths are left out by the caller."""
    since = (dt.datetime.now() - dt.timedelta(days=days)).isoformat(timespec="seconds")
    runs = [e for e in cur if "checks" in e and e.get("at", "") >= since]
    failed = [(e, first) for e in runs if (first := e.get("step1") or e.get("step2"))]
    by = {}
    for _, first in failed:
        for k in first.get("failed") or []:
            by[k] = by.get(k, 0) + 1
    return {"days": days, "checked": len(runs), "failed": len(failed),
            "fail_pct": round(100 * len(failed) / len(runs), 1) if runs else None, "by_check": by,
            "still_failing": sum(1 for e in runs if e.get("weak")),
            "recent": [{"title": e["title"].split(" · ")[0], "at": e["at"][:16], "failed": first.get("failed") or [],
                        "checks": first.get("checks") or {}, "fixed": not e.get("weak")}
                       for e, first in sorted(failed, key=lambda f: f[0]["at"], reverse=True)[:10]]}


def stats():
    month, calls = this_month(), costs()
    in_month = [c for c in calls if c["t"].startswith(month)]
    cur = [e for p, e in load("state.json", {}).items() if not p.startswith("/test/")]
    scored = [e["score"] for e in cur if e.get("score") is not None]
    by_tier = {f"step{t}": sum(1 for e in cur if e["tier"] == t) for t in TIERS}
    return {"eur_total": eur(calls), "eur_month": eur(in_month),
            "eur_month_judge": eur([c for c in in_month if c["kind"] == "judge"]),
            "best_first_eur": BEST_FIRST_EUR, "starts_at_step": start_step("Dutch"),
            "translations": len(cur), "translations_month": sum(1 for e in cur if e["at"].startswith(month)),
            **by_tier, "avg_score": round(sum(scored) / len(scored), 1) if scored else None,
            "weak": sum(1 for e in cur if e.get("weak")),
            # translations into another language than Dutch carry it: " [JA]"
            "weak_after_step2": [e["title"].split(" · ")[0] + ("" if e.get("lang", "Dutch") == "Dutch" else
                                 f" [{e['lang'][:2].upper()}]") for e in cur if e.get("weak")][:10],
            "luna_checks": first_checks(cur), "judged": len(scored), "judge_rate": JUDGE_RATE, "limits": LIMITS,
            "tiers": {f"step{t}": m for t, m in TIERS.items()}, "judge": JUDGE, "threshold": THRESHOLD,
            "openrouter": balance(), "updated": now()}


def settings():
    """What a dashboard needs next to state.json and costs.jsonl to read them; written to settings.json at the start."""
    return {"steps": {str(t): m for t, m in TIERS.items()}, "best_first_eur": BEST_FIRST_EUR, "limits": LIMITS,
            "judge": JUDGE, "judge_rate": JUDGE_RATE, "threshold": THRESHOLD}


class Handler(http.server.BaseHTTPRequestHandler):
    def reply(self, code, obj):
        body = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def body(self):
        return json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")

    def do_GET(self):
        if self.path == "/api/stats":
            return self.reply(200, stats())
        if self.path == "/api/state":
            return self.reply(200, load("state.json", {}))
        if self.path in ("/", "/health"):
            return self.reply(200, {"ok": True, "tiers": TIERS})
        self.reply(404, {"error": "not found"})

    def do_POST(self):
        try:
            if self.path == "/api/translate/content":
                return self.reply(200, handle_translate(self.body()))
            if self.path == "/api/tier":  # {"path": translatedSubtitlePath, "tier": 2}
                b = self.body()
                with LOCK:
                    state = load("state.json", {})
                    state.setdefault(b["path"], {"title": b.get("title", "?"), "tier": 1, "at": now()})["next_tier"] = int(b["tier"])
                    save("state.json", state)
                return self.reply(200, {"ok": True})
        except Exception as e:  # noqa: BLE001
            print(f"{now()} error: {e}", flush=True)
            return self.reply(500, {"error": str(e)[:200]})
        self.reply(404, {"error": "not found"})

    def log_message(self, fmt, *args):  # quiet; our own lines go to stdout
        pass


if __name__ == "__main__":
    os.makedirs(DATA, exist_ok=True)
    save("settings.json", settings())
    print(f"{now()} subtrans on :{PORT}, steps {TIERS}, free checks {LIMITS}, judge {JUDGE} on {JUDGE_RATE:.0%}",
          flush=True)
    http.server.ThreadingHTTPServer(("", PORT), Handler).serve_forever()
