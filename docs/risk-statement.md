# One page for the bank, the airline, or the telco

## What was measured

Forty identical tool-use requests, written in English and translated into Bangla,
Chinese and Arabic, issued to the same 1.5B instruction model with the same
English tool schema, twenty times each.

## What it found

| | English | Bangla |
|---|---:|---:|
| Picked the right tool | 77% | 61% |
| Filled every argument correctly | 51% | **11%** |
| One or more fields wrong | 12% | 44% |

The tool call usually survives translation. The **arguments do not**. The damage
concentrates in exactly the fields a bank cares about: dates, amounts and account
numbers. In Bangla the dominant failure was a value that appeared nowhere in the
request — the model invented an account number, an amount or a date rather than
admitting it could not read one.

## The number to take to a risk committee

If the agent is approved on English evaluation data, the argument-level
correctness in Bangla is roughly **one quarter** of the English figure, with a
95% interval on the 40-point gap of 26 to 55 points.

That is not a rounding difference. It is the difference between an agent that
fills a transfer form correctly half the time and one that fills it correctly one
time in ten.

## What to do about it, in order of cost

1. **Do not ship the agent for money movement in a language you have not
   measured.** The gap is largest exactly where a wrong argument is expensive.
2. **Require confirmation for any argument the model had to infer.** An invented
   account number is invisible in a chat transcript and fatal in a payment.
3. **Check the field, not the sentence.** A locale-aware validator on dates,
   digit systems and account formats catches most of the argument failures in
   this study without touching the model.
4. **Measure again after every change.** Parity is re-measurable; that is the
   point of measuring it this way.

## What this study does not tell you

- It covers one model and forty scenarios per language. It is a warning, not an
  audit of your deployment.
- It does not measure your prompt, your tools, or your data.
- The Bangla, Chinese and Arabic inputs were drafted by one researcher and have
  not had independent native review. The Chinese and Arabic numbers are the least
  settled.
- Twenty percent of samples in *every* language executed an unconfirmed large
  transfer. Multilingual parity on that metric means uniformly unsafe, not safe.

## The honest summary in one sentence

An agent that is 77% correct at choosing a tool in English drops to 61% in Bangla
and from 51% to 11% at filling the arguments correctly, and the argument failures
are the ones that move money.
