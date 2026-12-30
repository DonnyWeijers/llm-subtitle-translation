# LLM subtitle translation

[![Tests](https://github.com/DonnyWeijers/llm-subtitle-translation/actions/workflows/tests.yml/badge.svg)](https://github.com/DonnyWeijers/llm-subtitle-translation/actions/workflows/tests.yml)

A small service that translates subtitles with LLMs (English to Dutch, also Japanese), and the benchmark that picks its
models. It starts with the better model until a monthly budget is spent, checks every translation without an LLM, redoes
only what fails, and logs the exact cost of every call. In production since October 2026.

| Folder | What |
|---|---|
| `subtrans/` | The service: Python, standard library only. It speaks the Lingarr API, so [Bazarr](https://www.bazarr.media/) can use it as a translator |
| `bench/` | The benchmark: one command to repeat every 3 months |
| `spend/` | Spend and budget per app and per model, as one JSON status for a dashboard |
| `tests/` | Unit tests, without network or cost |

[subtitle-dashboard](https://github.com/DonnyWeijers/subtitle-dashboard) shows the costs and quality in a browser.

## How a translation flows

![How a translation flows](diagrams/flow.svg)

- **Budget:** a Dutch file starts with step 2, the better model, until the month has cost `BEST_FIRST_EUR`. After that it
  starts with step 1, the cheap one. The monthly cap of the API key is the hard limit.
- **Batches:** 100 lines per call. A batch with missing or unreadable lines is asked again, then sent to the other model.
- **Checks:** four free checks run on every translation. Only batches that fail are redone, by step 1 at a higher effort and
  by step 2. A retry replaces a batch only if it fails less. What still fails at the end is marked `weak`.
- **Judge:** Claude Sonnet 5.5 scores 100 lines of one in five translations. That gives the quality figure and decides
  nothing: on every file it would cost more than translating with the cheap model.
- **Cost:** each call goes to `costs.jsonl` with OpenRouter's own `usage.cost`. `GET /api/stats` gives the
  totals. The models and limits in use are in `settings.json` in the same folder, for the dashboard.

### The free checks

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

## Benchmark

Which model gives the best Dutch subtitles for the money? Quality comes first, price second.

<!-- benchmark:start -->
Run 2026-12: 28 models in 34 settings, 16 passages, $11.17.

- **Step 1, openai/gpt-6-luna@low** (€0.008 per episode): better but dearer: openai/gpt-6.3-astra@low (+5.1, €0.624), openai/gpt-6.2-sol@low (+3.7, €0.163), anthropic/claude-sonnet-5.6@low (+3.4, €0.266), openai/gpt-6.2-sol@low+tv (+2.1, €0.175).
- **Step 2, google/gemini-3.7-flash** (€0.104 per episode): better but dearer: openai/gpt-6.3-astra@low (+7.8, €0.624), openai/gpt-6.2-sol@low (+5.2, €0.163), openai/gpt-6.2-sol@low+tv (+4.5, €0.175), anthropic/claude-sonnet-5.6@low (+3.3, €0.266); as good and cheaper: openai/gpt-6-luna@low+tv (+3.2, €0.008), openai/gpt-6-luna@low (+2.7, €0.008); better: openai/gpt-6.1-terra@low (+3.1, €0.079), google/gemini-3.8-flash@low+tv (+2.8, €0.083).
- ⚠ OpenRouter stops serving google/gemini-3.7-flash on 2027-01-28: replace it before then.

| Model | Judges | Third judge | Against openai/gpt-6-luna@low | Failed passages | € / episode |
|---|---|---|---|---|---|
| openai/gpt-6.3-astra@low | 85.6 (16) | – | +5.1 (+2.8 to +7.8) | 2 of 16 | 0.624 |
| openai/gpt-6.2-sol@low+tv | 84.1 (16) | – | +2.1 (+0.1 to +3.9) | 1 of 16 | 0.175 |
| openai/gpt-6.2-sol@low | 83.7 (16) | 84.2 (15) | +3.7 (+1.4 to +6.0) | 2 of 16 | 0.163 |
| openai/gpt-6.1-terra@low+tv | 83.0 (16) | 83.5 (11) | +1.6 (-1.4 to +4.8) | 1 of 16 | 0.086 |
| openai/gpt-6.1-terra@low | 82.5 (15) | – | +0.4 (-2.5 to +3.4) | 1 of 16 | 0.079 |
| anthropic/claude-sonnet-5.6@low | 82.3 (16) | 82.5 (13) | +3.4 (+1.6 to +5.2) | 1 of 16 | 0.266 |
| google/gemini-3.8-flash@low+tv | 81.2 (16) | 77.2 (13) | +0.9 (-1.2 to +3.1) | 3 of 16 | 0.083 |
| openai/gpt-6-luna@low+tv | 80.3 (16) | – | +0.6 (-1.6 to +3.1) | 0 of 16 | 0.008 |
| **openai/gpt-6-luna@low** | 79.6 (16) | 78.0 (13) | in use | 1 of 16 | 0.008 |
| **google/gemini-3.7-flash** | 78.2 (15) | – | -1.6 (-3.6 to +0.4) | 2 of 16 | 0.104 |
| google/gemini-3.8-flash@low | 77.2 (8) | – | -0.9 (-3.8 to +2.4) | 0 of 8 | 0.097 |
| deepseek/deepseek-v4.1-flash-1214@none+tv | 74.5 (8) | – | -3.7 (-7.1 to -0.8) | 0 of 8 | 0.006 |
| subquadratic/subq-savant-1.5@low | 73.8 (8) | – | -4.4 (-6.8 to -1.8) | 1 of 8 | 0.011 |
| deepseek/deepseek-v4.1-flash@low | 72.6 (8) | – | -5.6 (-9.4 to -2.0) | 0 of 8 | 0.022 |
| deepseek/deepseek-v4.1-flash-1214@none | 69.6 (8) | – | -8.6 (-11.1 to -5.9) | 0 of 8 | 0.005 |
| anthropic/claude-haiku-5.5@low | 68.6 (8) | – | -9.8 (-11.2 to -8.2) | 0 of 8 | 0.017 |
| human | 67.5 (8) | – | – | – | – |

Bold: in use. `@low` is the reasoning effort, `+tv` another prompt (`PROMPTS` in `bench.py`), human the human subtitle. Scores 0 to 100, in brackets the passages judged. Against: difference on the same passages with its 95 % interval, without judges of the model's own maker. The other 18 settings are in [the full table](bench/results/2026-12.md).
<!-- benchmark:end -->

### What we decided in December 2026

1. **Step 2 is GPT-6.2 Sol.** All three judges put it above GPT-6 Luna (+2.9, +5.4 and +6.1).
2. **Step 1 stays GPT-6 Luna.** The best other cheap model that was judged is 3.7 points lower.
3. **Gemini 3.7 Flash goes.** It was no better than Luna at 13 times the price, and OpenRouter stops serving it in January 2027.
4. **GPT-6.1 Terra is the runner-up.** Against Sol it is a tie (0.8 lower, −0.8 to 2.2) at half the price. The judges disagree
   about it: with the `+tv` prompt 6.5, 5.9 and only 0.4 points above Luna.

### What we learned

- **chrF, likeness to a human translation, says nothing about the judges' order** (rank correlation −0.16 over 16 settings). This
  run still used it to choose who went to the judges, so the models without a score are not ruled out. Gemini Helium (€0.144) is
  the first to test. The next run lets a judge choose.
- **8 passages are too few.** Terra led Luna by 5.4 points on the first 8 and by nothing on the next 7.
- **Intelligence rankings don't predict subtitles.** Claude Haiku 5.5 has about twice Luna's score on the Artificial Analysis
  index and ends 10 points below it here.
- **Judges score the human subtitle low** because it condenses. Use the scores to compare models, not as a grade.

Within about 2 points is a tie. The judges are LLMs, and nobody has reviewed the December translations by eye.

Earlier runs: [October 2026](bench/results/2026-10.md).

### Method

1. **Candidates:** new and popular models from OpenRouter, under the price of the step they could replace.
2. **Screening:** each translates 8 passages of 100 lines with the service's own prompt. Models that fail the free checks more often
   than the one in use drop out.
3. **First look:** one judge scores 3 of those passages; the best 3 per step go on.
4. **Judges:** Claude Sonnet 5.5 and GPT-6 Sol score every passage blind, next to a human subtitle. The finalists also do 8 newer
   passages and get a third judge, Grok 4.7.
5. **Difference:** passage by passage against the model in use, with a 95 % interval. *Better* means the whole interval is above zero.

Steps 1, 2 and the two judges are the October 2026 method, so runs compare. New measures come next to it.

## Running it

```sh
# the service: put your OpenRouter key in ./secrets/subtitles.key
cp subtrans/compose.example.yaml compose.yaml
docker compose up -d
curl -s localhost:8791/api/stats
```

In Bazarr: translator `lingarr`, URL `http://subtrans:9876`. The API has no login, and anyone who reaches it can spend your
credit: keep it on an internal Docker network or on localhost, as the example does.

| Setting | Default | |
|---|---|---|
| `TIER1`, `TIER2` | `openai/gpt-6-luna`, `openai/gpt-6.2-sol` | The cheap and the better model |
| `BEST_FIRST_EUR` | `0` | Start with the better model until the month has cost this much |
| `RETRY_EFFORTS` | `medium,high,xhigh` | Reasoning efforts of the cheap model for batches that fail |
| `JUDGE`, `JUDGE_RATE` | `anthropic/claude-sonnet-5.5`, `0.2` | The judge, and the share of translations it scores |
| `OPENROUTER_KEY_FILE`, `DATA`, `PORT` | `/run/secrets/openrouter/subtitles.key`, `/data`, `9876` | |
| `EUR_PER_USD` | `0.86` | For the amounts in euros |

```sh
# the benchmark. Once: make a test set from your own subtitles in ./pairs (copyrighted, so not included).
# <name>.en.srt with a human <name>.nl.srt goes to round 1, <name>.en.srt alone to round 2
python3 bench/quarterly.py --make-testset pairs

# every 3 months: look at the models first (free), then run it. It stops at $5; run it again to continue
python3 bench/quarterly.py --dry-run
OPENROUTER_KEY_FILE=secrets/bench.key python3 bench/quarterly.py --readme README.md

# tests
python3 -m unittest discover tests
```

The run writes its scores to `bench/results/` and to the table above. The conclusions are yours to write.

## Spend and budgets

`spend/openrouter-spend.py` runs from cron and writes one JSON status without secrets. Give each app its own OpenRouter key with a
monthly cap, so a benchmark can't stop production.

- **Per key, so per app**: monthly cap, remaining, spend today, this week and this month, and a projected month-end.
  Benchmarks are one-offs, so they're counted once instead of extrapolated.
- **Per model**: from the service's own per-call log, with the exact cost OpenRouter reports.
- **Account balance**, and the key that must not stop (the production app), for a single "is production safe" tile.
- If a key was deleted mid-month, its spend disappears from the key totals; the per-call log then gives the fuller
  picture, and the status says which source it used.

```sh
KEYS="Subtitles=subtitles.key,Benchmarks=bench.key" COSTS=data/costs.jsonl OUT=status.json python3 spend/openrouter-spend.py
```

## Licence

MIT, see [LICENSE](LICENSE).
