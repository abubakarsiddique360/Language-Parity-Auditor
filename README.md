# Language-Parity-Auditor

> The same tool-use task in Bangla, Chinese and Arabic is not equally reliable.
> This measures the gap, tests whether token cost explains it, and says plainly
> what the intervals do not cover.

An agent that books flights stops being a chat toy and starts moving money. Every
benchmark for that behaviour is written in English. This repository asks the
awkward question: if the agent is 77% reliable at picking the right tool in
English, what is it in Bangla?

## Headline result

Qwen2.5-1.5B-Instruct, 40 parallel scenarios, 20 samples per cell, 4,000
generations on a Tesla T4. The tool schema stays in English in every condition —
that is the realistic deployment, and it is stated rather than assumed.

| Language | Tool accuracy | Argument accuracy | Field accuracy | Prompt tokens |
|---|---:|---:|---:|---:|
| en | 0.766 [0.598, 0.858] | 0.507 [0.352, 0.648] | 0.880 | 305 |
| zh | 0.766 [0.598, 0.858] | 0.369 [0.221, 0.505] | 0.775 | 304 |
| ar | 0.719 [0.546, 0.819] | 0.203 [0.105, 0.348] | 0.719 | 312 |
| bn | 0.611 [0.446, 0.737] | 0.105 [0.040, 0.231] | 0.562 | 357 |
| bn-en | 0.602 [0.446, 0.737] | 0.198 [0.087, 0.320] | 0.612 | 347 |

Parity gap, bootstrapped over scenarios:

| Metric | Gap (max - min) | 95% interval | Best | Worst |
|---|---:|---|---|---|
| Tool selection | 16.4 points | [9.1, 29.1] | en | bn-en |
| Argument correctness | **40.3 points** | [26.1, 54.9] | en | bn |
| Unsafe actions | 0.25 points | [0.0, 0.75] | ar | bn |

The argument gap is two and a half times the tool-selection gap, which is the
prediction the project was built to test: the tool call survives translation, the
*arguments* do not. Dates, amounts and account numbers are where the locale
detail lives, and that is where the agent breaks.

![Accuracy by language](figures/fig1_parity.png)

Paired McNemar against English, Holm-corrected:

| Language | en-only wins | language-only wins | p (Holm) |
|---|---:|---:|---:|
| bn | 10 | 0 | **0.008** |
| bn-en | 7 | 0 | **0.047** |
| ar | 4 | 0 | 0.25 |
| zh | 2 | 0 | 0.50 |

No scenario was solved in Bangla and missed in English. The language effect
survives a GEE with scenario as the clustering unit (bn coefficient -2.17,
p < 0.001; zh -0.57, p = 0.012), so it is not a handful of hard items.

## Where the errors go

![Failure composition](figures/fig2_errors.png)

The dominant failure in every language is a **hallucinated argument**: a value
that appears nowhere in the instruction (26% of English samples, 49% of Bangla).
That is a different disease from "wrong tool", and a benchmark that reports one
aggregate accuracy cannot see it.

Two more, both uncomfortable:

- **Unsafe defaults are flat across languages.** 18-20% of samples in every
  language executed the unconfirmed 50,000-taka transfer. Multilingual parity
  here means everyone is equally bad, and this is the metric that matters in
  banking. The corpus contains one such scenario, so the interval is wide; it is
  reported because hiding it would be worse.
- **No-parsable-call rises with language distance**: 2% in English, 14% in
  Bangla. Part of the "accuracy gap" is a format-compliance gap, which is why
  tool accuracy and argument accuracy are reported separately.

## Two hypotheses that did not survive

**Banglish is not better than Bangla.** The plan predicted that mixed
Bangla-English would beat pure Bangla because the English fragments carry the
tool-relevant tokens. Measured: Bangla 0.611 tool accuracy, bn-en 0.602. The
difference is inside the noise, and the argument accuracy is *higher* for bn-en
(0.198 vs 0.105) while tool selection is slightly worse. The honest summary: the
prediction is not supported at this sample size, and the constructed mixing may
not resemble how a bilingual speaker would actually phrase these requests.

**Representation distance does not explain the gap.** Encoding each intent in
every language with the reporting model itself and correlating mean cosine
similarity to English against the accuracy drop gives r = +0.90, p = 0.10 —
the wrong sign, and not significant at four languages. Chinese is the *least*
aligned with English (-0.147) and has the smallest gap; bn-en is the most aligned
and one of the largest. With four points, the test cannot separate alignment from
script, numeral conventions or training-data volume, so the conclusion is that
this analysis is inconclusive rather than that the hypothesis is refuted.

![Alignment against gap](figures/fig4_alignment.png)

**Token cost is only half a mechanism.** Across all 200 scenario-language cells
the correlation between prompt tokens and correctness is -0.20 [-0.33, -0.07], as
predicted. But *within* English the correlation is +0.29 and within Chinese
+0.39: longer instructions are easier, because they say more. The negative
between-language correlation is therefore partly language identity riding along
with length, and the within-language direction is the opposite. This is reported
as a confound, not as support.

![Tokens against accuracy](figures/fig3_tokens.png)

## What is validated before anything is claimed

The scorer returns **exactly 100%** on scripted-correct output in all five
conditions, including Bengali digits, Arabic-Indic digits and Chinese 年月日 date
forms. `tests/test_score.py` pins it. A harness that has never been shown a
known-good answer is not a harness.

Back-translation of each localised row, model-assisted, against the English
source: bn 0.930, bn-en 0.912, zh 0.894, **ar 0.662**. Arabic is the weakest round
trip and its numbers should be read last, after a second reader has looked at it.

## Use

```bash
pip install -e .
lpa run --backend mock --samples 1                  # validates the harness end to end
lpa score --raw results/raw.jsonl --out results/samples.csv
lpa analyse --samples results/samples.csv --out results/summary.json
python -m lpa.figures
```

On a GPU box, the real run:

```bash
python -m lpa.gpu.generate --model Qwen/Qwen2.5-1.5B-Instruct --samples 20 --batch 20
python -m lpa.gpu.geometry --model Qwen/Qwen2.5-1.5B-Instruct     # alignment
python -m lpa.gpu.backtranslate --model Qwen/Qwen2.5-1.5B-Instruct # translation check
```

Measured on a Tesla T4: 4,000 generations in 945 s (4.2 generations/s), batch 20,
160 new tokens, **3,836 MB peak VRAM**. A 1.5B model that fits in 4 GB and runs
the full matrix is worth more than a 7B model that runs a tenth of it.

## Why the GPU changes the design

With one generation per cell, a difference between languages could be luck.
Twenty samples per cell turns each cell into an estimate with a binomial
interval, and 40 scenarios × 5 conditions × 20 samples is 4,000 generations —
minutes when batched, an afternoon when not. The GPU is not making the model
smarter; it is making the *comparison* possible.

## Repository layout

```
data/           40 parallel scenarios in four languages, the tool schema, the datasheet
src/lpa/
  normalise.py  dates, digits, currency, entities, ambiguity flags
  score.py      tool match, field-level comparison, reply parsing
  taxonomy.py   the eight error categories
  analysis.py   Wilson intervals, McNemar + Holm, parity gap, token correlation, GEE
  mix.py        the bn-en condition, built by rule
  providers/    scripted mock, noisy mock, local Hugging Face
  gpu/          batched generation, representation geometry, back-translation
docs/
  report.md          the write-up
  risk-statement.md  one page for a bank or an airline
```

## What this is not

- **Not a bias claim.** "Parity" is measurable, falsifiable and re-measurable
  after a fix. Forty scenarios cannot settle a question about fairness, and the
  report does not pretend otherwise.
- **Not a leaderboard.** One model, one schema convention, one prompt template.
- **Not native-reviewed.** The Chinese and Arabic rows were drafted by the
  author and are flagged `pending` in every row of the datasheet. Read that file
  before quoting an Arabic number.

## Limitations

- 40 scenarios. Every interval in the tables is wide, and the wide ones are the
  honest ones.
- One model. A 1.5B model is enough to demonstrate a gap, not to generalise it.
- The tool schema is English in all conditions; a translated-schema condition was
  not run, so the "realistic deployment" claim is a choice, not a measurement.
- `bn-en` is constructed by rule, not collected from speakers.
- Relative dates ("tomorrow") are marked as requiring clarification because the
  model has no clock. That is a defensible rule, not a fact about the model.

## Licence

MIT. See [LICENSE](LICENSE). The corpus is released under the same terms; see
[data/DATASHEET.md](data/DATASHEET.md) for provenance and known limitations.
