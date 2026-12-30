# LLM subtitle translation

[![Tests](https://github.com/DonnyWeijers/llm-subtitle-translation/actions/workflows/tests.yml/badge.svg)](https://github.com/DonnyWeijers/llm-subtitle-translation/actions/workflows/tests.yml)

A small, production-running service that translates subtitles (English → Dutch, also Japanese) with LLMs, and the benchmark used to
pick its models. It works as a minimal **AI gateway**: tiered model routing with fallback to another model, free
automated quality gates, an LLM judge on a sample, per-app API keys with a monthly cap, and **exact cost per call**.

- `subtrans/`: the service (Python, standard library only), compatible with the Lingarr API that
  [Bazarr](https://www.bazarr.media/) uses as a translator.
- `bench/`: the benchmark, one command to repeat every 3 months: it picks new models, translates the same passages with
  all of them, and scores them with chrF, the service's own checks and blind LLM judges.
- `spend/`: spend and budget per app and per model, as one JSON status for a dashboard.
- `tests/`: unit tests for parsing and the quality checks.

In production since October 2026: about 1,900 translation calls in the first three weeks, for under €3 in total.

## How a translation flows

![How a translation flows](diagrams/flow.svg)

- **Quality first, within a budget**: with `BEST_FIRST_EUR` a file starts with the better model (step 2) until the month has
  cost that much, then with the cheap one (step 1). The monthly cap of the API key is the hard limit.
- **Routing and fallback**: a batch with missing or unparsable lines is retried once, then sent to the other step's
  model, so one bad batch never leaves English on screen. A retry only replaces a batch if it fails the checks less.
- **Quality gates without an LLM**: four cheap checks run on every translation (below). Only what fails is redone.
- **LLM judge for the quality figure only**: another model family (Claude Sonnet 5.5) scores a 100-line sample of
  one in five translations. It reports quality; it doesn't decide anything, because on every file it would cost
  more than the translation itself.
- **Cost attribution**: every call's exact cost (OpenRouter `usage.cost`) goes to `costs.jsonl` with its kind
  (translate/judge), model and title. `GET /api/stats` gives totals, this month, per step, the step-1 failure rate
  and the API key's usage against its cap.
- **Budget isolation**: each app has its own OpenRouter key with a monthly cap (translations, benchmarks, other
  apps), so a runaway benchmark can't stop production. The key file is read on every call, so a rotated key works
  without a restart.

## Spend and budgets

`spend/openrouter-spend.py` runs from cron and writes one JSON status (no secrets) that a dashboard reads:

- **Per key, so per app**: monthly cap, remaining, spend today, this week and this month, and a projected month-end.
  Benchmarks are one-offs, so they're counted once instead of extrapolated.
- **Per model**: from the service's own per-call log, with the exact cost OpenRouter reports.
- **Account balance**, and the key that must not stop (the production app), for a single "is production safe" tile.
- If a key was deleted mid-month, its spend disappears from the key totals; the per-call log then gives the fuller
  picture, and the status says which source it used.

```sh
KEYS="Subtitles=subtitles.key,Benchmarks=bench.key" COSTS=data/costs.jsonl OUT=status.json python3 spend/openrouter-spend.py
```

## The free quality checks

| Check | Fails above | Catches |
|---|---|---|
| missing | 2 % of lines empty or not returned | dropped lines |
| untranslated | 3 % of lines (≥ 4 words) identical to the English | English left on screen |
| odd_length | 3 % of lines (English ≥ 25 characters) with a Dutch/English length ratio outside 0.4–2.2 | merged or split lines |
| shifted | 1.5 % of 8-line windows where the Dutch line lengths follow the English of the line before or after better than their own | text on the wrong line, which appears at the wrong moment on screen |

Japanese as target language (`targetLanguage: ja`) uses a length ratio of 0.12–1.3, gets no judge (the rubric is
for Dutch), and skips `shifted` when the English source is a speech-to-text transcript (file names listed in
`$DATA/whisper_sources.json`): its 2-second cues make good Japanese translations look shifted.

The limits were calibrated on the benchmark output: every model the benchmark flagged for shifting or dropping
lines fails them, every model it rated well passes (GPT-6 Luna: 0.5 % shifted windows).

## The benchmark

**Question:** which model gives the best Dutch subtitles for the money?

**Test set:** 16 passages of 100 lines. Round 1: two passages each from 4 US series (drama and comedy) that also have a
human Dutch subtitle. Round 2, since December 2026: one passage each from 3 dramas, 3 reality shows, a film and a
documentary. Every model gets exactly the request the service sends (its system prompt + a JSON list of lines).

**Measures:**
1. **chrF** against the human Dutch lines of the same time window (standard MT metric).
2. **Failed passages**: passages that fail one of the service's free checks. In October: *shifted lines*, whose text
   matches the other models' consensus for the line before or after better than for its own. chrF misses this.
3. **Blind judges**: Claude Sonnet 5.5 and GPT-6 Sol (different families, neither judging alone) score each Dutch
   passage against the English (accuracy, fluency, subtitle style, overall 0–100) without knowing who made it.
   The **human subtitle** of the same window is judged too, as an anchor. Since December 2026 a third judge (Grok 4.7),
   from a maker without a model in the race, scores the finalists.
4. **Cost**: exact per call, scaled to an average episode (26,000 Dutch characters).
5. **The difference with the model in use**, passage by passage, with a 95 % interval (since December 2026). A model is
   *better* when the whole interval is above zero, without the judges of its own maker.
6. In October: a blind by-eye review of the 24 lines where the models disagreed most.

A new way of measuring comes next to the old one, so every run compares with the first. Amounts are in euros;
OpenRouter bills in US dollars, converted at 0.86.

### Results

<!-- benchmark:start -->
Run 2026-12: 28 models in 34 settings, 8 passages in round 1 and 8 in round 2, $11.17.

- **Step 1** (openai/gpt-6-luna@low): openai/gpt-6.3-astra@low is better but dearer, +5.1 points on 16 passages for €0.624 instead of €0.008 per episode; openai/gpt-6.2-sol@low is better but dearer, +3.7 points on 16 passages for €0.163 instead of €0.008 per episode; anthropic/claude-sonnet-5.6@low is better but dearer, +3.4 points on 16 passages for €0.266 instead of €0.008 per episode; openai/gpt-6.2-sol@low+tv is better but dearer, +2.1 points on 16 passages for €0.175 instead of €0.008 per episode.
- **Step 2** (google/gemini-3.7-flash): openai/gpt-6.3-astra@low is better but dearer, +7.8 points on 15 passages for €0.624 instead of €0.104 per episode; openai/gpt-6.2-sol@low is better but dearer, +5.2 points on 15 passages for €0.163 instead of €0.104 per episode; openai/gpt-6.2-sol@low+tv is better but dearer, +4.5 points on 15 passages for €0.175 instead of €0.104 per episode; anthropic/claude-sonnet-5.6@low is better but dearer, +3.3 points on 15 passages for €0.266 instead of €0.104 per episode.
- ⚠ OpenRouter stops serving google/gemini-3.7-flash on 2027-01-28: replace it before then.

| Model | Judges, round 1 (October method) | Judges, all passages | Third judge | Against the model in use (95 % interval) | chrF | Failed passages | € / episode | s / 100 lines |
|---|---|---|---|---|---|---|---|---|
| openai/gpt-6.3-astra@low | 85.6 | 85.6 (16) | – | +7.8 (+5.2 to +10.5) | 73.4 | 2 of 16 | 0.624 | 26 |
| openai/gpt-6.1-terra@low | 83.6 | 82.5 (15) | – | +3.1 (+1.1 to +5) | 74.4 | 1 of 16 | 0.079 | 21 |
| openai/gpt-6.2-sol@low | 83.3 | 83.7 (16) | 84.2 (15) | +5.2 (+1.9 to +8.5) | 73.1 | 2 of 16 | 0.163 | 21 |
| openai/gpt-6.1-terra@low+tv | 83.3 | 83.0 (16) | 83.5 (11) | +2.5 (-0.5 to +5.7) | 68.8 | 1 of 16 | 0.086 | 20 |
| openai/gpt-6.2-sol@low+tv | 83.2 | 84.1 (16) | – | +4.5 (+2.3 to +7) | 68.3 | 1 of 16 | 0.175 | 21 |
| anthropic/claude-sonnet-5.6@low | 82.5 | 82.3 (16) | 82.5 (13) | +3.3 (+1.5 to +5.1) | 74.4 | 1 of 16 | 0.266 | 17 |
| google/gemini-3.8-flash@low+tv | 80.7 | 81.2 (16) | 77.2 (13) | +2.8 (+0.8 to +4.7) | 73.8 | 3 of 16 | 0.083 | 14 |
| openai/gpt-6-luna@low+tv | 79.2 | 80.3 (16) | – | +0.6 (-1.6 to +3.1) | 69.8 | 0 of 16 | 0.008 | 12 |
| **google/gemini-3.7-flash** | 78.4 | 78.2 (15) | – | in use | 78.5 | 2 of 16 | 0.104 | 19 |
| **openai/gpt-6-luna@low** | 78.2 | 79.6 (16) | 78.0 (13) | in use | 72.3 | 1 of 16 | 0.008 | 11 |
| google/gemini-3.8-flash@low | 77.2 | 77.2 (8) | – | -1.1 (-3.6 to +1.3) | 77.1 | 0 of 8 | 0.097 | 16 |
| deepseek/deepseek-v4.1-flash-1214@none+tv | 74.5 | 74.5 (8) | – | -3.7 (-7.1 to -0.8) | 70.5 | 0 of 8 | 0.006 | 10 |
| subquadratic/subq-savant-1.5@low | 73.8 | 73.8 (8) | – | -4.4 (-6.8 to -1.8) | 73.8 | 1 of 8 | 0.011 | 33 |
| deepseek/deepseek-v4.1-flash@low | 72.6 | 72.6 (8) | – | -5.6 (-9.4 to -2.0) | 75.0 | 0 of 8 | 0.022 | 79 |
| deepseek/deepseek-v4.1-flash-1214@none | 69.6 | 69.6 (8) | – | -8.6 (-11.1 to -5.9) | 71.8 | 0 of 8 | 0.005 | 10 |
| anthropic/claude-haiku-5.5@low | 68.6 | 68.6 (8) | – | -9.8 (-11.2 to -8.2) | 73.7 | 0 of 8 | 0.017 | 14 |
| human subtitle (anchor) | 67.5 | 67.5 (8) | – | – | – | – | – | – |
| google/gemini-4-hydrogen@low | – | – | – | – | 76.3 | 0 of 8 | 0.266 | 20 |
| google/gemini-helium@minimal | – | – | – | – | 75.7 | 0 of 8 | 0.144 | 24 |
| deepseek/deepseek-v4.1-flash-1017@low | – | – | – | – | 73.6 | 0 of 8 | 0.023 | 33 |
| minimax/minimax-m4@low | – | – | – | – | 73.0 | 0 of 8 | 0.090 | 20 |
| openai/gpt-6-luna-pro@low | – | – | – | – | 72.4 | 1 of 8 | 0.018 | 15 |
| deepseek/deepseek-v4.1-flash-1214@low | – | – | – | – | 72.3 | 0 of 8 | 0.011 | 21 |
| tencent/hy4@low | – | – | – | – | 72.2 | 0 of 8 | 0.204 | 77 |
| mistralai/mistral-5-flash@low | – | – | – | – | 72.1 | 1 of 8 | 0.016 | 35 |
| meta/muse-ember-1.1@low | – | – | – | – | 71.8 | 0 of 8 | 0.013 | 9 |
| z-ai/glm-5.3-flash@low | – | – | – | – | 71.7 | 1 of 8 | 0.009 | 30 |
| moonshotai/kimi-k3.2-flash@low | – | – | – | – | 70.8 | 0 of 8 | 0.025 | 12 |
| tencent/hy4.1-flash@none | – | – | – | – | 70.1 | 0 of 8 | 0.005 | 19 |
| meta/muse-glimmer-1.5@low | – | – | – | – | 68.9 | 1 of 8 | 0.031 | 14 |
| mistralai/mistral-5-nano@low | – | – | – | – | 68.9 | 0 of 8 | 0.007 | 22 |
| upstage/solar-mini-4-5@low | – | – | – | – | 65.9 | 1 of 8 | 0.007 | 42 |
| amazon/ergo-1.0 | – | – | – | – | 63.9 | 1 of 8 | 0.786 | 81 |
| qwen/qwen4-35b-a3b@low | – | – | – | – | 60.6 | 1 of 8 | 0.005 | 9 |
| stepfun/step-5@low | – | – | – | – | 50.9 | 2 of 8 | 0.098 | 8 |

Bold: in use. `@low` is the reasoning effort, `+tv` another prompt (`PROMPTS` in `bench.py`). In brackets: how many passages were judged. The comparison leaves out judges of the model's own maker. Models without a score stopped at the screening.
<!-- benchmark:end -->

**Conclusions, December 2026**

1. **GPT-6.2 Sol is the new step 2.** It is above GPT-6 Luna with all three judges (+2.9, +5.4 and +6.1), so a file starts
   there until the month's budget is spent.
2. **GPT-6 Luna stays step 1.** No cheap model comes near it: the best other one is 3.7 points lower.
3. **Gemini 3.7 Flash, the old step 2, was no better than Luna** (−1.6, a tie) at 13 times the price, and OpenRouter stops
   serving it in January 2027. Gemini 3.8 Flash doesn't replace it: the third judge puts it below Luna.
4. **GPT-6.1 Terra is the runner-up, and the judges disagree about it.** With the `+tv` prompt GPT-6 Sol put it 6.5 points
   above Luna and Grok 5.9, Claude Sonnet 5.5 only 0.4. Against GPT-6.2 Sol it is a tie (0.8 lower, −0.8 to 2.2) at half
   the price. As a precaution a judge doesn't count for models of its own maker; this run doesn't prove such a bias.
5. **8 passages were too few.** Terra led Luna by 5.4 points on the October passages and tied with it on the 7 new ones that were scored.
6. **Intelligence rankings don't predict subtitles.** Claude Haiku 5.5 and DeepSeek V4.1 Flash 1214 have two to three times
   Luna's score on the Artificial Analysis index and end up 4 to 10 points below it here.
7. GPT-6.3 Astra is the best translator of all, at 80 times Luna's price.

The third judge scored 11 to 15 of the 16 passages per finalist: the API key reached its cap. The comparison uses only
passages that a judge scored for both models.

### Results, October 2026

The first run, with two judges and 8 passages. The round 1 column above uses the same method.

| Model | Judges (overall) | chrF | Shifted lines | € / episode | s / 100 lines |
|---|---|---|---|---|---|
| **GPT-6 Luna** | **79.4** | 72.0 | 0.1 % | **0.008** | 13 |
| **Gemini 3.7 Flash** (Google direct) | **80.3** | **78.1** | 0.3 % | 0.185 | 10 |
| Gemini 3.7 Flash via OpenRouter | 79.2 | 78.4 | – | 0.112 | 20 |
| Gemini 3.8 Flash | 79.7 | 76.9 | 0.4 % | 0.183 | 11 |
| Claude Sonnet 5.5 (as translator) | 77.6 | 74.1 | – | 0.276 | 20 |
| DeepSeek V4.1 Flash (thinking) | 76.6 | 73.9 | 0 % | 0.040 | 97 |
| DeepSeek V4.1 Flash (no thinking) | 69.1 | 70.4 | 0 % | 0.013 | 17 |
| Gemini 3.5 Flash-Lite | 69.7 | 71.6 | 3.1 % ❌ | 0.093 | 7 |
| DeepSeek V4 Flash | 69.2 | 72.2 | 3.3 % ❌ | 0.007 | 39 |
| *Human subtitle (anchor)* | *68.6* | – | – | – | – |
| GLM 5.3 Flash | 64.7 | 70.7 | 1.1 % | 0.010 | 26 |
| Gemma 4 31B | 63.1 | 71.3 | 0 % | 0.007 | 51 |
| Claude Haiku 4.5 | 59.3 | 67.7 | 4.1 % ❌ | 0.126 | 21 |
| Llama 3.3 70B / Mistral Small | – | ~69 | 4 % / 30 % ❌ | 0.015 | – |
| GPT-5 mini | – | 61.4 | 7.4 % ❌ | 0.044 | 16 |
| Local qwen3:30b (Ollama, CPU) | – | – | – | 0 | > 1000 |

#### Conclusions

1. **GPT-6 Luna is the price/quality winner**: within a point of Gemini on both judges, no shifted lines, fast,
   at about 1/23 of Gemini's direct price.
2. **Gemini 3.7 Flash has the best quality**, and via OpenRouter it is 40 % cheaper than through Google directly
   (Google's invoice came out at 1.63× its list price). That makes it the second step.
3. Paying more doesn't buy better subtitles here: Sonnet 5.5 is the most *accurate* but less natural. Humans score
   lower because they condense on purpose.
4. **chrF alone would have picked the wrong models**: two models with good chrF shift text onto the wrong line.
   Line alignment has to be checked, which led to the `shifted` check.
5. Free and local models weren't practical: rate limits, and CPU inference took over 18 minutes per 100 lines.

**Caveats:** 1,600 lines separate tiers, not models a point apart (within ~2 points is a tie). The judges are LLMs; that's
mitigated by three makers, a blind and shuffled order and a human anchor. Nobody has reviewed the December
translations by eye. Prices change; the service records the real cost per call.

## Running it

```sh
# the service
cp subtrans/compose.example.yaml compose.yaml   # put your OpenRouter key in ./secrets/subtitles.key
docker compose up -d
curl -s localhost:8791/api/stats

# the benchmark, every 3 months. The test set is made once from your own subtitles in ./pairs (not included: copyrighted):
# <name>.en.srt with a human <name>.nl.srt goes to round 1, <name>.en.srt alone to round 2
python3 bench/quarterly.py --make-testset pairs --testset testset.json
python3 bench/quarterly.py --dry-run                                  # the candidates; costs nothing
OPENROUTER_KEY_FILE=secrets/bench.key python3 bench/quarterly.py --testset testset.json --readme README.md

# tests
python3 -m unittest discover tests
```

The benchmark stops at `--budget` (USD 5) and continues where it stopped when you run it again. It writes the scores to
`bench/results/` and the table above; the conclusions are yours to write.

Settings (environment): `TIER1`, `TIER2`, `BEST_FIRST_EUR`, `JUDGE`, `JUDGE_RATE`, `RETRY_EFFORTS`, `OPENROUTER_KEY_FILE`, `DATA`,
`PORT`. In Bazarr: translator `lingarr`, URL `http://subtrans:9876`.

The API has no login. Keep it on an internal Docker network or on localhost, as the example does: anyone who
can reach the port can spend the key's budget.

## License

MIT
