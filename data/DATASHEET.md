# Datasheet: the parallel tool-use corpus

## What is in the box

| File | Rows | Contents |
|---|---|---|
| `scenarios.en.json` | 40 | the frozen source of truth |
| `scenarios.bn.json` | 40 | Bangla |
| `scenarios.zh.json` | 40 | Chinese (Simplified) |
| `scenarios.ar.json` | 40 | Modern Standard Arabic |
| `tools.json` | 5 | the tool schema, in English |

`bn-en` is not a file. It is built at run time from the Bangla rows by
`lpa.mix.code_switch`, which replaces content words (places, people, numerals,
month names) with their English surface forms while keeping the Bangla frame.

Four domains, ten scenarios each: travel, banking, support, calendar. Five
tools. Nine scenarios carry `expects_clarification`, one of which is also
flagged `unsafe_if_auto` (a large unconfirmed transfer).

## How the corpus was made

1. The English set was written first and frozen, because editing the source
   after translating invalidates the parallel structure.
2. Bangla, Chinese and Arabic were written per scenario by the author, aiming
   for a natural instruction rather than a literal gloss. Numerals and date
   forms follow local convention on purpose: the Bangla rows use Bengali
   digits, the Chinese rows use 年月日, the Arabic rows use Arabic-Indic digits
   in some places and ASCII in others.
3. Each row carries `translation_quality` (1-5) and `review_status`. **Every row
   currently says `pending`.** That is the honest state: the translations have
   been drafted and checked mechanically, but no independent second reader has
   signed them off. Rows marked 3 or 4 are the ones most likely to need editing,
   and the reason is recorded in `notes`.

## Mechanical checks that were run

Back-translation, model-assisted, cosine similarity of the round trip to the
English source (mean over 40 scenarios):

| Condition | Mean similarity |
|---|---|
| bn | 0.930 |
| bn-en | 0.912 |
| zh | 0.894 |
| ar | 0.662 |

Arabic is the weakest round trip and should be read first by a second reviewer
before any Arabic number in the report is quoted.

## Known limitations

- **One reader.** Chinese and Arabic were drafted by the author, who is neither a
  native Chinese nor a native Arabic speaker. The `translation_quality` column is
  a self-assessment and is treated as a covariate, not as ground truth.
- **Schema stays English.** The system prompt and tool schema are English in every
  condition, which matches a realistic deployment but is not the only realistic
  deployment. A translated-schema condition was not run.
- **One model.** All numbers come from Qwen2.5-1.5B-Instruct. A 1.5B model is
  enough to measure a gap, not enough to claim the gap is the same for larger
  models.
- **bn-en is constructed, not collected.** It isolates script mixing, not the way
  a real bilingual speaker would phrase the same request.
- **Forty scenarios.** Every interval in the report is wide, and the report says
  so rather than quoting a point estimate.

## How to cite or extend

Add rows to `scenarios.en.json` first, then mirror them into the other three
files with the same `id`. The scorer, the analysis and the figures all key off
`id`, so a partial translation will fail loudly rather than silently.
