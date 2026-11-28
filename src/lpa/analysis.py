"""Statistics: intervals, paired tests, the parity gap, and the mechanism check.

Choices that matter:
- Scenarios are paired across languages, so language pairs are compared with
  McNemar, not with two independent proportions.
- Parity gaps are bootstrapped by resampling *scenarios* and keeping every
  language of a scenario together, so the pairing survives the resample.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

LANGUAGES = ("en", "bn", "zh", "ar", "bn-en")


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def mcnemar(b: int, c: int) -> float:
    """Exact two-sided McNemar p-value for discordant pair counts b and c."""
    n = b + c
    if n == 0:
        return 1.0
    return float(min(1.0, 2 * stats.binom.cdf(min(b, c), n, 0.5)))


def holm(pvalues: dict[str, float]) -> dict[str, float]:
    names = sorted(pvalues, key=lambda k: pvalues[k])
    m = len(names)
    adjusted, running = {}, 0.0
    for i, name in enumerate(names, start=1):
        value = min(1.0, (m - i + 1) * pvalues[name])
        running = max(running, value)
        adjusted[name] = running
    return adjusted


def paired_tests(df: pd.DataFrame, reference: str = "en") -> pd.DataFrame:
    """McNemar against the reference language, Holm-corrected."""
    wide = df.pivot_table(index="scenario_id", columns="language",
                          values="correct", aggfunc="mean")
    rows = []
    for lang in [c for c in wide.columns if c != reference]:
        both = wide[[reference, lang]].dropna()
        b = int(((both[reference] == 1) & (both[lang] == 0)).sum())
        c = int(((both[reference] == 0) & (both[lang] == 1)).sum())
        rows.append({"language": lang, "en_only": b, "lang_only": c,
                     "mcnemar_p": mcnemar(b, c)})
    out = pd.DataFrame(rows)
    if not out.empty:
        adjusted = holm(dict(zip(out["language"], out["mcnemar_p"])))
        out["p_holm"] = out["language"].map(adjusted)
    return out


def summary(df: pd.DataFrame) -> pd.DataFrame:
    """Per-language metrics with Wilson intervals."""
    rows = []
    for lang, block in df.groupby("language"):
        n = len(block)
        tool = block["tool_ok"].mean()
        args = block["args_correct"].mean()
        field = block["field_accuracy"].mean()
        unsafe = block["unsafe_action"].mean()
        over = block["error"].eq("over_clarification").mean()
        lo, hi = wilson(int(block["tool_ok"].sum()), n)
        alo, ahi = wilson(int(block["args_correct"].sum()), n)
        rows.append({
            "language": lang, "n": n,
            "tool_accuracy": tool, "tool_lo": lo, "tool_hi": hi,
            "arg_accuracy": args, "arg_lo": alo, "arg_hi": ahi,
            "field_accuracy": field,
            "unsafe_rate": unsafe, "over_clarification": over,
            "prompt_tokens": block["prompt_tokens"].mean(),
        })
    order = {lang: i for i, lang in enumerate(LANGUAGES)}
    return pd.DataFrame(rows).sort_values("language", key=lambda s: s.map(order)).reset_index(drop=True)


def parity_gap(df: pd.DataFrame, metric: str = "tool_ok", n_boot: int = 2000,
               rng=None) -> dict[str, float]:
    """max - min across languages, with a bootstrap interval over scenarios."""
    rng = np.random.default_rng(rng)
    wide = df.pivot_table(index="scenario_id", columns="language", values=metric, aggfunc="mean")
    langs = [c for c in wide.columns if c in LANGUAGES]

    def gap_of(frame: pd.DataFrame) -> float:
        means = frame[langs].mean()
        return float(means.max() - means.min())

    point = gap_of(wide)
    ids = wide.index.to_numpy()
    draws = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(ids), len(ids))
        sample = wide.iloc[pick]
        draws.append(gap_of(sample))
    lo, hi = np.quantile(draws, [0.025, 0.975])
    means = wide[langs].mean()
    return {"metric": metric, "gap": point, "lo": float(lo), "hi": float(hi),
            "best": str(means.idxmax()), "worst": str(means.idxmin())}


def token_correlation(df: pd.DataFrame, n_boot: int = 2000, rng=None) -> dict[str, float]:
    """Spearman correlation between prompt tokens and correctness, bootstrapped."""
    rng = np.random.default_rng(rng)
    x = df["prompt_tokens"].to_numpy(float)
    y = df["correct"].to_numpy(float)
    rho = float(stats.spearmanr(x, y).statistic)
    draws = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(x), len(x))
        if len(set(x[idx])) < 3:
            continue
        draws.append(stats.spearmanr(x[idx], y[idx]).statistic)
    lo, hi = np.quantile(draws, [0.025, 0.975])
    return {"rho": rho, "lo": float(lo), "hi": float(hi), "n": int(len(x))}


def mixed_effect_check(df: pd.DataFrame, reference: str = "en") -> pd.DataFrame:
    """GEE with exchangeable correlation within scenario.

    A full mixed-effects binomial model is the textbook answer; this is the
    cluster-robust equivalent, and it is labelled as such rather than as
    something it is not. It answers the same question: does the language effect
    survive once scenario difficulty is accounted for?
    """
    import statsmodels.api as sm
    import statsmodels.formula.api as smf

    frame = df.copy()
    frame["is_ref"] = (frame["language"] == reference).astype(int)
    model = smf.gee("correct ~ C(language, Treatment(reference='%s'))" % reference,
                    groups="scenario_id", data=frame,
                    family=sm.families.Binomial(), cov_struct=sm.cov_struct.Exchangeable())
    fit = model.fit()
    out = pd.DataFrame({
        "term": fit.params.index,
        "coef": fit.params.values,
        "se": fit.bse.values,
        "z": fit.tvalues.values,
        "p": fit.pvalues.values,
    })
    return out


def bootstrap_auc_like(df: pd.DataFrame, metric: str = "tool_ok") -> dict[str, float]:
    wide = df.pivot_table(index="scenario_id", columns="language", values=metric, aggfunc="mean")
    means = wide.mean()
    return {lang: float(value) for lang, value in means.items()}
