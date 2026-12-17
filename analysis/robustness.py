"""Pre-registered outputs not produced by analysis.stats, plus the patching validity check.

ANALYSIS_PLAN.md names these and they had no code yet:
  H3            Spearman(patching depth at recovery >= 0.5, lens d_soft) on valid patched
                questions, per model (section 5). l_star_cyc, the primary metric, is reported too.
  pageviews     Wikipedia pageviews as the entity-frequency measure, on questions whose entity
                has an English article (section 7). Same model and estimators as analysis.stats.
  breakdowns    median depth per attribute and per question type with bootstrap CIs (section 7).
Not in the plan (requested after the run):
  validity      which patching questions are invalid (clean answer wrong, or corruption effect
                < 1 logit), broken down by state, attribute, question type, frequency tier and
                rotation-averaged correctness, with permutation chi-square tests; and whether
                valid and invalid questions differ in lens depth.

Outputs: results/gpu_extra/*.csv.

  python -m analysis.robustness
"""

from __future__ import annotations

import argparse
import logging
import warnings

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, mannwhitneyu, spearmanr

from analysis.stats import (
    EQUIV_BOUND,
    STATS_CFG,
    TERMS,
    build_frame,
    coef_row,
    fit_mixed,
    fit_ols,
    holm,
    metric_rows,
)
from crystal.io import load_freq, load_prompts, load_run_config, resolve
from crystal.log import setup_logging

log = logging.getLogger(__name__)
MODELS = ("llama31_8b", "qwen25_7b", "gemma2_9b")
METRICS = ("d_soft", "l_star_cyc", "d_margin", "l_star_cal_mean", "l_star_mean")
N_PERM_CHI2 = 10_000


def patch_table(model: str) -> pd.DataFrame:
    d = resolve("results") / f"patch_{model}_prompt"
    df = pd.concat(pd.read_parquet(p) for p in sorted(d.glob("shard_*.parquet")))
    df["reason"] = np.where(df.valid, "valid", np.where(df.ld_clean <= 0, "clean answer wrong", "effect < 1 logit"))
    return df


def boot_ci(x: np.ndarray, y: np.ndarray, n_boot: int, rng) -> tuple[float, float]:
    rs = []
    for _ in range(n_boot):
        i = rng.integers(0, len(x), len(x))
        rs.append(spearmanr(x[i], y[i])[0])
    return float(np.nanquantile(rs, 0.025)), float(np.nanquantile(rs, 0.975))


def h3(models, rng, n_boot) -> pd.DataFrame:
    rows = []
    for m in models:
        p = patch_table(m)
        agg = pd.read_parquet(resolve("results") / f"depth_{m}_cyc_logit_agg.parquet")
        j = p[p.valid].merge(agg[["qid", "d_soft", "l_star_cyc", "L"]], on="qid", suffixes=("", "_agg"))
        for lens in ("d_soft", "l_star_cyc"):
            k = j[j.patch_l50.notna() & j[lens].notna()]
            x, y = k.patch_l50.astype(float).to_numpy(), k[lens].astype(float).to_numpy()
            rho, pv = spearmanr(x, y)
            lo, hi = boot_ci(x, y, n_boot, rng)
            rows.append(
                {
                    "model": m,
                    "lens_metric": lens,
                    "registered": lens == "d_soft",
                    "n_valid": int(p.valid.sum()),
                    "n_patch_l50_defined": int(j.patch_l50.notna().sum()),
                    "n": len(k),
                    "spearman": rho,
                    "p": pv,
                    "ci_low": lo,
                    "ci_high": hi,
                    "median_patch_l50_frac": float(np.median(x / k.L.to_numpy())),
                    "median_lens_frac": float(np.median(y / k.L.to_numpy())),
                }
            )
    return pd.DataFrame(rows)


def pageviews(models) -> pd.DataFrame:
    fr = load_freq()[["qid", "wiki_pageviews_en", "wiki_exists_en"]]
    rows = []
    for m in models:
        df = build_frame(m, "cyc").merge(fr, on="qid", how="left")
        for metric in METRICS:
            d = metric_rows(df, metric, "raw")
            d = d[d.wiki_exists_en.fillna(False).astype(bool) & d.wiki_pageviews_en.notna()].copy()
            x = np.log1p(d.wiki_pageviews_en.astype(float))
            d["z_freq"] = (x - x.mean()) / x.std()
            ols = fit_ols(d)
            mixed, status = fit_mixed(d)
            base = {"model": m, "freq_measure": "pageviews", "metric": metric, "n": len(d), "L": int(d.L.iloc[0])}
            base["mixed_status"] = status
            for term in [t for t in TERMS if t in ols.params and t == "z_freq"]:
                if mixed is not None:
                    rows.append({**base, **coef_row(mixed, term, "mixedlm_state_re", d.y.std())})
                rows.append({**base, **coef_row(ols, term, "ols_cluster_state", d.y.std())})
    out = pd.DataFrame(rows)
    out["beta_layers"] = out.beta * out.L
    out["p_holm"] = out.groupby(["model", "estimator"]).p.transform(holm)
    out["equivalence_bound"] = EQUIV_BOUND
    return out


def breakdowns(models, rng, n_boot) -> pd.DataFrame:
    rows = []
    for m in models:
        df = build_frame(m, "cyc")
        for metric in ("l_star_cyc", "d_soft"):
            d = metric_rows(df, metric, "raw")
            for by in ("attribute", "question_type"):
                for level, g in d.groupby(by):
                    y = g.y.to_numpy()
                    boots = np.median(rng.choice(y, (n_boot, len(y)), replace=True), axis=1)
                    rows.append(
                        {
                            "model": m,
                            "metric": metric,
                            "by": by,
                            "level": level,
                            "n": len(y),
                            "median_d": float(np.median(y)),
                            "ci_low": float(np.quantile(boots, 0.025)),
                            "ci_high": float(np.quantile(boots, 0.975)),
                            "median_layers": float(np.median(y) * g.L.iloc[0]),
                        }
                    )
    return pd.DataFrame(rows)


def perm_chi2(invalid: np.ndarray, cat: np.ndarray, rng, n_perm: int) -> tuple[float, float, float, int]:
    """Chi-square statistic of invalid x category, p from permuting the invalid labels (valid with
    sparse cells, unlike the asymptotic p), and Cramer's V."""
    tab = pd.crosstab(cat, invalid)
    if tab.shape[0] < 2 or tab.shape[1] < 2:
        return np.nan, np.nan, np.nan, tab.shape[0]
    obs = chi2_contingency(tab, correction=False)[0]
    null = np.empty(n_perm)
    for i in range(n_perm):
        null[i] = chi2_contingency(pd.crosstab(cat, rng.permutation(invalid)), correction=False)[0]
    v = np.sqrt(obs / (len(cat) * (min(tab.shape) - 1)))
    return obs, (1 + np.sum(null >= obs)) / (1 + n_perm), v, tab.shape[0]


def validity(models, rng, n_perm) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    pr = load_prompts()[["qid", "question_type"]]
    breakdown, tests, depth = [], [], []
    for m in models:
        p = patch_table(m).merge(pr, on="qid", how="left")
        agg = pd.read_parquet(resolve("results") / f"depth_{m}_cyc_logit_agg.parquet")
        p = p.merge(agg[["qid", "correct_cyc_final", "d_frac_d_soft", "d_frac_l_star_cyc"]], on="qid", how="left")
        p["correct_rotations"] = p.correct_cyc_final.map({True: "correct", False: "wrong"}).fillna("missing")
        p["invalid"] = ~p.valid
        for by in ("state", "attribute", "question_type", "tier", "correct_rotations"):
            g = p.groupby(by).agg(n=("qid", "size"), n_invalid=("invalid", "sum"))
            for reason in ("clean answer wrong", "effect < 1 logit"):
                g[f"n_{reason.split()[0]}"] = p[p.reason == reason].groupby(by).size()
            g = g.fillna(0).reset_index().rename(columns={by: "level"})
            g.insert(0, "by", by)
            g.insert(0, "model", m)
            g["share_invalid"] = g.n_invalid / g.n
            breakdown.append(g)
            for subset, q in (("all", p), ("clean correct", p[p.ld_clean > 0])):
                chi, pv, v, k = perm_chi2(q.invalid.to_numpy(), q[by].astype(str).to_numpy(), rng, n_perm)
                tests.append(
                    {
                        "model": m,
                        "variable": by,
                        "subset": subset,
                        "n": len(q),
                        "n_invalid": int(q.invalid.sum()),
                        "levels": k,
                        "chi2": chi,
                        "p_perm": pv,
                        "cramers_v": v,
                    }
                )
        for metric in ("d_frac_d_soft", "d_frac_l_star_cyc"):
            q = p[p.correct_cyc_final.fillna(False).astype(bool)]
            a = q[q.valid][metric].astype(float).dropna()
            b = q[~q.valid][metric].astype(float).dropna()
            u = mannwhitneyu(a, b) if len(a) and len(b) else (np.nan, np.nan)
            depth.append(
                {
                    "model": m,
                    "metric": metric,
                    "subset": "correct under the rotation average",
                    "n_valid": len(a),
                    "n_invalid": len(b),
                    "median_valid": float(a.median()),
                    "median_invalid": float(b.median()),
                    "mannwhitney_p": float(u[1]),
                    "auc_valid_gt_invalid": float(u[0] / (len(a) * len(b))) if len(a) and len(b) else np.nan,
                }
            )
    tests = pd.DataFrame(tests)
    tests["p_holm"] = tests.groupby(["model", "subset"]).p_perm.transform(holm)
    return pd.concat(breakdown), tests, pd.DataFrame(depth)


def main(argv=None):
    setup_logging()
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--models", nargs="+", default=list(MODELS))
    ap.add_argument("--n-boot", type=int, default=STATS_CFG["n_boot"])
    ap.add_argument("--n-perm", type=int, default=N_PERM_CHI2)
    ap.add_argument("--out", default="results/gpu_extra")
    args = ap.parse_args(argv)
    seed = load_run_config()["seed"]
    out = resolve(args.out)
    out.mkdir(parents=True, exist_ok=True)

    h = h3(args.models, np.random.default_rng(seed), args.n_boot)
    h.to_csv(out / "h3_patching_vs_lens.csv", index=False)
    log.info("H3\n" + h.round(3).to_string(index=False))
    pv = pageviews(args.models)
    pv.to_csv(out / "frequency_pageviews.csv", index=False)
    log.info("pageviews\n" + pv[pv.estimator == "ols_cluster_state"].round(4).to_string(index=False))
    b = breakdowns(args.models, np.random.default_rng(seed), args.n_boot)
    b.to_csv(out / "depth_by_attribute_and_question_type.csv", index=False)
    vb, vt, vd = validity(args.models, np.random.default_rng(seed), args.n_perm)
    vb.to_csv(out / "patch_validity_breakdown.csv", index=False)
    vt.to_csv(out / "patch_validity_tests.csv", index=False)
    vd.to_csv(out / "patch_validity_lens_depth.csv", index=False)
    log.info("validity tests\n" + vt.round(4).to_string(index=False))
    log.info("valid vs invalid lens depth\n" + vd.round(4).to_string(index=False))
    log.info(f"wrote {out}")


if __name__ == "__main__":
    main()
