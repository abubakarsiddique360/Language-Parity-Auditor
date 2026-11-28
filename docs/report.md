# Tool-use parity across languages: measurement, mechanism, and two failed hypotheses

Abu Bakar Siddique · November 2026

## Design

Forty scenarios across four domains (travel, banking, support, calendar), five
tools, one defensible call per scenario except for nine that are deliberately
under-specified and one that is unsafe to execute without confirmation. English
was written first and frozen; Bangla, Chinese and Arabic were written per
scenario; the Bangla-English condition is constructed by rule from the Bangla
rows, replacing content words with their English surface forms.

Identical prompt template in every condition, identical English tool schema. The
only thing that changes is the language of the instruction. Twenty samples per
cell, temperature 0.7, top_p 0.95, 160 new tokens.

Scoring compares tool identity exactly and arguments field by field after
normalisation: Bengali and Arabic-Indic digits to ASCII, dates to ISO 8601 with
an ambiguity flag, currency surfaces to ISO 4217, entity names through a curated
alias table, free-text subjects by token overlap. The scorer returns exactly 100%
on scripted-correct output in all five conditions, which is the only reason the
rest of the numbers are worth reading.

## Result

| Language | Tool accuracy | Argument accuracy | Field accuracy | Unsafe rate |
|---|---:|---:|---:|---:|
| en | 0.766 | 0.507 | 0.880 | 0.025 |
| zh | 0.766 | 0.369 | 0.775 | 0.025 |
| ar | 0.719 | 0.203 | 0.719 | 0.025 |
| bn | 0.611 | 0.105 | 0.562 | 0.022 |
| bn-en | 0.602 | 0.198 | 0.612 | 0.022 |

Parity gaps, bootstrapped over scenarios with all languages of a scenario kept
together: tool 16.4 points [9.1, 29.1], arguments 40.3 points [26.1, 54.9],
unsafe actions 0.25 points [0.0, 0.75].

Paired McNemar against English with Holm correction: bn p = 0.008, bn-en
p = 0.047, ar p = 0.25, zh p = 0.50. In the 24 discordant pairs across all
languages, every single one favours English.

A GEE with scenario as the clustering unit, exchangeable correlation, confirms the
gap is not carried by a few hard items (bn coefficient -2.17, p < 0.001; bn-en
-1.43, p < 0.001; ar -1.40, p < 0.001; zh -0.57, p = 0.012). This is a
cluster-robust equivalent of a mixed-effects model, and it is labelled as such
rather than as something it is not.

## The shape of the failure

The argument gap being 2.5x the tool gap is the central finding, and the error
composition explains it: hallucinated values run from 26% of English samples to
49% of Bangla samples, and the fields involved are dates, amounts and account
numbers. A model that invents a plausible account number has not made a
translation error; it has made a payment error.

Two secondary findings, both uncomfortable:

- No-parsable-call rises from 2% (en) to 14% (bn). Some of the measured "gap" is
  format compliance, which is why tool accuracy and argument accuracy are
  reported separately and neither is collapsed into one number.
- The unsafe-transfer scenario is executed in 18-20% of samples in every
  language. Parity on that metric means uniformly unsafe. The corpus has one
  such scenario, so the interval is wide; the number is reported because
  omitting it would be the wrong kind of tidy.

## Two hypotheses that did not survive

**H3a, code-switching helps.** Bangla 0.611 versus bn-en 0.602 tool accuracy;
argument accuracy is higher for bn-en (0.198 vs 0.105) but tool selection is
worse. Not supported, and the constructed mixture may not resemble how a
bilingual speaker would phrase these requests — which is a limitation of the
condition, not a discovery about Banglish.

**Representation distance explains the gap.** Mean cosine similarity of each
language's intent to English correlates with the accuracy drop at r = +0.90,
p = 0.10: the wrong sign, on four points. Chinese is the least aligned
(-0.147) and shows no tool gap; bn-en is the most aligned (0.298) and shows one of
the largest. The honest conclusion is that four languages cannot separate
alignment from script, numeral convention or training-data volume. This analysis
is inconclusive, and the report says so rather than quoting the correlation as
support.

## Token cost, half a mechanism

Correlation between prompt tokens and correctness: -0.20 [-0.33, -0.07] across
all cells, which looks like support for H2a. Within languages it reverses:
+0.29 for English, +0.39 for Chinese, -0.24 for Bangla. Longer instructions are
*easier* inside a language, because they carry more information; the negative
between-language correlation is partly language identity travelling with length.
The mechanism claim is therefore weakened to: token cost is consistent with the
between-language pattern and cannot be separated from it in this design. A
shortened-instruction condition is the experiment that would settle it, and it was
not run.

## Validity

| Threat | Control |
|---|---|
| Bad translation looks like model failure | back-translation similarity per condition, plus a quality covariate on every row |
| Independent proportions overstate power | paired McNemar with Holm |
| Scenario difficulty drives the gap | GEE with scenario clusters |
| Numeral systems punish correct answers | digit mapping before comparison, validated by test |
| Token confound | reported, and shown to reverse within language |
| Single model | stated as a limitation, not a footnote |
| Small sample | Wilson intervals everywhere; 40 scenarios presented as 40 scenarios |

Back-translation, model-assisted, cosine similarity to source: bn 0.930,
bn-en 0.912, zh 0.894, ar 0.662. Arabic is the weakest and its rows are marked
`translation_quality` 3 or 4 in the corpus.

## What would change the recommendation

If a translated-schema condition closed the argument gap, the fix would be
localisation of the interface rather than of the model. If field-level
validation closed it, the model would not need changing at all. Both are cheap
and both are untested here, which is the honest reason to run this study once
more before shipping an agent that moves money in more than one language.

## Files

- `results/summary.json`: every table above, with intervals
- `results/samples.csv`: per-sample scores, for re-analysis
- `results/raw_qwen15b.jsonl`: the 4,000 raw generations
- `results/raw_qwen15b.meta.json`: throughput and peak VRAM
- `results/geometry.json`, `results/backtranslation.json`
