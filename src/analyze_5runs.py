"""
Statistical Analyzer for Multi-Trial Benchmark Results (VerifOpt V3, Fixes B22).

Fixes V2's missing sqrt(n) in Welch SE (`sigma_ratio` understated by 2.236x):
  - True Welch Standard Error SE = sqrt(sa^2/na + sb^2/nb), Welch t-stat, Satterthwaite df
  - 95% confidence interval [delta - t_{0.975,df}*SE, delta + t_{0.975,df}*SE]
  - Hedges' g (small-sample bias-corrected effect size)
  - Holm-Bonferroni family-wise error rate (FWER) adjusted p-values
  - Consistent verdicts derived SOLELY from adjusted p-values (zero p-value/verdict contradiction!)
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from scipy.stats import t as student_t, ttest_ind


def mean_sd(vals: list[float]) -> tuple[float, float]:
    n = len(vals)
    if n == 0:
        return 0.0, 0.0
    m = sum(vals) / n
    sd = math.sqrt(sum((x - m) ** 2 for x in vals) / (n - 1)) if n > 1 else 0.0
    return m, sd


def compare(vals_a: list[float], vals_b: list[float]) -> dict:
    """Compare model `vals_a` against reference `vals_b` using true Welch SE, 95% CI, and Hedges' g."""
    na, nb = len(vals_a), len(vals_b)
    ma, sda = mean_sd(vals_a)
    mb, sdb = mean_sd(vals_b)
    delta = ma - mb
    va = (sda * sda) / max(na, 1)
    vb = (sdb * sdb) / max(nb, 1)
    se = math.sqrt(va + vb)

    if se > 1e-12:
        t_stat = delta / se
        denom_df = (va * va) / max(na - 1, 1) + (vb * vb) / max(nb - 1, 1)
        df = ((va + vb) ** 2) / denom_df if denom_df > 1e-24 else float(max(na + nb - 2, 1))
        _, pval = ttest_ind(vals_a, vals_b, equal_var=False)
        pval = float(pval) if math.isfinite(float(pval)) else 1.0
        t_crit = float(student_t.ppf(0.975, max(df, 1.0)))
        ci_lo, ci_hi = delta - t_crit * se, delta + t_crit * se
    else:
        t_stat = 0.0 if abs(delta) < 1e-12 else math.copysign(99.9, delta)
        df = float(max(na + nb - 2, 1))
        pval = 1.0 if abs(delta) < 1e-12 else 0.0
        ci_lo, ci_hi = delta, delta

    # Hedges' g (bias-corrected standardized mean difference)
    dof_pool = max(na + nb - 2, 1)
    sd_pool = math.sqrt(((na - 1) * sda * sda + (nb - 1) * sdb * sdb) / dof_pool) if (na > 1 or nb > 1) else 0.0
    j_corr = 1.0 - 3.0 / max(4.0 * dof_pool - 1.0, 1.0)
    hedges_g = (delta / sd_pool) * j_corr if sd_pool > 1e-12 else 0.0

    verdict = "Strong (p<0.01)" if pval < 0.01 else ("Significant (p<0.05)" if pval < 0.05 else "n.s.")
    return {
        "mean": round(ma, 2),
        "sd": round(sda, 2),
        "n": na,
        "delta": round(delta, 2),
        "se_welch": round(se, 3),
        "t_welch": round(t_stat, 2),
        "df_welch": round(df, 2),
        "ci95": [round(ci_lo, 2), round(ci_hi, 2)],
        "hedges_g": round(hedges_g, 2),
        "p_value": round(pval, 4),
        "p_holm": round(pval, 4),  # Populated by apply_holm_bonferroni over family
        "verdict": verdict,
    }


def apply_holm_bonferroni(entries: list[dict]) -> None:
    """Apply Holm-Bonferroni FWER adjustment in-place and derive verdict strictly from p_holm."""
    m = len(entries)
    if m == 0:
        return
    order = sorted(range(m), key=lambda i: entries[i]["p_value"])
    running_max = 0.0
    for rank, idx in enumerate(order):
        adj = min(1.0, (m - rank) * entries[idx]["p_value"])
        running_max = max(running_max, adj)
        entries[idx]["p_holm"] = round(running_max, 4)
        entries[idx]["verdict"] = (
            "Strong (p_adj<0.01)" if running_max < 0.01
            else ("Significant (p_adj<0.05)" if running_max < 0.05 else "n.s.")
        )


def load_bench_r5(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    raw = path.read_bytes()
    txt = raw.decode("utf-16") if raw.startswith((b"\xff\xfe", b"\xfe\xff")) else raw.decode("utf-8-sig")
    rows = json.loads(txt)
    out: dict[str, dict] = {}
    for r in rows:
        name = Path(r["model_filename"]).name
        key = "pp512" if r.get("n_prompt", 0) > 0 else "tg128"
        samples = r.get("samples_ts") or [r["avg_ts"]]
        warm = samples[1:] if len(samples) > 2 else samples
        m, sd = mean_sd(warm)
        out.setdefault(name, {})[key] = {"mean": round(m, 1), "sd": round(sd, 1), "samples": samples}
    return out


def analyze_group(title: str, model_specs: list[tuple[str, str, str]], bench_path: Path, ref_bf16: str, ref_q4: str) -> dict:
    bench = load_bench_r5(bench_path)
    records = {}
    for tag, slug, fname in model_specs:
        r5_p = Path(f"results/r5_{slug}.json")
        tb_p = Path(f"results/tb21_r5_{slug}.json")
        rec: dict = {"tag": tag, "bench": bench.get(fname, {})}
        if r5_p.exists():
            d = json.loads(r5_p.read_text(encoding="utf-8"))
            rec["gpqa"] = d.get("gpqa_stats", {}).get("runs", [])
            rec["mif_avg"] = d.get("multi_if_avg_stats", {}).get("runs", [])
            rec["mif_inst"] = d.get("multi_if_inst_stats", {}).get("runs", [])
        if tb_p.exists():
            d = json.loads(tb_p.read_text(encoding="utf-8"))
            rec["tb_full"] = d.get("full_pass_stats", {}).get("runs", [])
            rec["tb_sub"] = d.get("subtest_stats", {}).get("runs", [])
        records[tag] = rec

    summary = {}
    fam_bf16: list[dict] = []
    fam_q4: list[dict] = []
    for tag, rec in records.items():
        row: dict = {"bench": rec["bench"]}
        for metric in ("gpqa", "mif_avg", "mif_inst", "tb_full", "tb_sub"):
            vals = rec.get(metric, [])
            if not vals:
                continue
            m, sd = mean_sd(vals)
            entry: dict = {"mean": round(m, 2), "sd": round(sd, 2), "runs": vals}
            if tag != ref_bf16 and ref_bf16 in records and records[ref_bf16].get(metric):
                c = compare(vals, records[ref_bf16][metric])
                entry["vs_bf16"] = c
                fam_bf16.append(c)
            if tag != ref_q4 and ref_q4 in records and records[ref_q4].get(metric):
                c = compare(vals, records[ref_q4][metric])
                entry["vs_q4"] = c
                fam_q4.append(c)
            row[metric] = entry
        summary[tag] = row

    apply_holm_bonferroni(fam_bf16)
    apply_holm_bonferroni(fam_q4)

    print(f"\n================ {title} (Welch t + 95% CI + Hedges' g + Holm-Bonferroni) ================")
    for tag, row in summary.items():
        g = row.get("gpqa", {})
        ma = row.get("mif_avg", {})
        vb = g.get("vs_bf16", {})
        print(
            f"{tag:24s} | GPQA={g.get('mean','-')}±{g.get('sd','-')} "
            f"(t={vb.get('t_welch','-')}, g={vb.get('hedges_g','-')}, p_adj={vb.get('p_holm','-')}, {vb.get('verdict','-')}) "
            f"| MIF_avg={ma.get('mean','-')}±{ma.get('sd','-')}"
        )
    return summary


def main():
    lfm3_specs = [
        ("LFM3-Base-BF16", "lfm3_base_bf16", "LFM3-1.7B-BF16.gguf"),
        ("LFM3-V2-BF16", "lfm3_v2_bf16", "LFM3-V2-BF16.gguf"),
        ("LFM3-Base-Q4_K_M", "lfm3_base_q4_k_m", "LFM3-1.7B-Q4_K_M.gguf"),
        ("LFM3-V1-CertMix505", "lfm3_v1_certmix505", "LFM3-OptPo2-CertMix505.gguf"),
        ("LFM3-V2-CertMix505", "lfm3_v2_certmix505", "LFM3-V2-CertMix505.gguf"),
    ]
    lfm2_specs = [
        ("LFM2-BF16", "lfm2_bf16", "LFM2-2.6B-Exp-BF16.gguf"),
        ("LFM2-V2-BF16", "lfm2_v2_bf16", "LFM2-2.6B-Exp-VerifOptV2-BF16.gguf"),
        ("LFM2-Liquid-Q4_K_M", "lfm2_liquid_q4_k_m", "LFM2-2.6B-Exp-Liquid-Q4_K_M.gguf"),
        ("LFM2-Plain-Q4_K_M", "lfm2_plain_q4_k_m", "LFM2-2.6B-Exp-Plain-Q4_K_M.gguf"),
        ("LFM2-Unsloth-Q4_K_M", "lfm2_unsloth_q4_k_m", "LFM2-2.6B-Exp-Unsloth-Q4_K_M.gguf"),
        ("LFM2-V2-CertMix487", "lfm2_v2_certmix487", "LFM2-2.6B-Exp-VerifOptV2-CertMix487.gguf"),
        ("LFM2-V2-CertMix445", "lfm2_v2_certmix445", "LFM2-2.6B-Exp-VerifOptV2-Shorten445.gguf"),
        ("LFM2-V2-CertMix420", "lfm2_v2_certmix420", "LFM2-2.6B-Exp-VerifOptV2-Shorten420.gguf"),
    ]
    out = {
        "lfm3": analyze_group("LFM3-1.7B", lfm3_specs, Path("results/bench_r5_lfm3.json"), "LFM3-Base-BF16", "LFM3-Base-Q4_K_M"),
        "lfm2": analyze_group("LFM2-2.6B-Exp", lfm2_specs, Path("results/bench_r5_lfm2.json"), "LFM2-BF16", "LFM2-Unsloth-Q4_K_M"),
    }
    Path("results/stats_5runs_summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("\nSaved results/stats_5runs_summary.json")


if __name__ == "__main__":
    main()
