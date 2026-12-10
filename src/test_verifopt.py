"""Assert-based self-check & algorithmic micro-benchmark suite for VerifOpt V2."""
import subprocess
import time
from pathlib import Path

import torch
from verif_opt import (
    bf16_exponent_bounds_strict,
    gpu_verify_bf16_bit_exact,
    make_walsh_hadamard,
    optimize_attn_vo,
    optimize_norm_linear,
    optimize_shortconv,
    optimize_swiglu,
    verify_attn_vo_equiv,
    verify_shortconv_equiv,
    verify_swiglu_equiv,
)
from cert_mix_quant import sensitivity_weight, solve_mckp
from why3_cert import verify_certificates
from eval_suite import extract_mc_choice, verify_instruction


def _solve_mckp_naive(items: list[dict], target_bpw: float) -> dict[str, str]:
    """Reference O(N^2*M) solver for equivalence verification against O(N*M*log N) Heap-MCKP."""
    budget = sum(it["numel"] for it in items) * target_bpw / 8.0
    choice = {it["name"]: 0 for it in items}
    cur = sum(it["options"][0]["bytes"] for it in items)
    while True:
        best_s, best_m = -1.0, None
        for it in items:
            n, c0, opts = it["name"], choice[it["name"]], it["options"]
            for c1 in range(c0 + 1, len(opts)):
                db = opts[c1]["bytes"] - opts[c0]["bytes"]
                de = opts[c0]["w_err"] - opts[c1]["w_err"]
                if db > 0 and de > 0 and cur + db <= budget and (de / db) > best_s:
                    best_s, best_m = de / db, (n, c1, db)
        if best_m is None:
            break
        n, c1, db = best_m
        choice[n] = c1
        cur += db
    return {it["name"]: it["options"][choice[it["name"]]]["qtype"] for it in items}


def test_exact_gauge_and_strict_2d_bit_verifier():
    torch.manual_seed(0)
    dev = "cpu"
    D, K = 256, 512

    fn = torch.rand(D, device=dev) + 0.2
    w1 = (torch.randn(K, D, device=dev) * 0.05).to(torch.bfloat16).float()
    w3 = (torch.randn(K, D, device=dev) * 0.05).to(torch.bfloat16).float()
    w2 = (torch.randn(D, K, device=dev) * 0.05).to(torch.bfloat16).float()
    imp_in = torch.exp(torch.randn(D, device=dev) * 1.5)
    imp_dn = torch.exp(torch.randn(K, device=dev) * 1.5)

    fn_n, [w1_s, w3_s], s_fn, k_fn, l0, l1, _ = optimize_norm_linear(fn, [w1, w3], imp_in, po2_only=True)
    w1_n, w3_n, w2_n, k_sw, sw0, sw1, sw_meta = optimize_swiglu(w1_s, w3_s, w2, imp_in / (s_fn * s_fn), imp_dn, po2_only=True)
    assert l1 <= l0 + 1e-9 and sw1 <= sw0 + 1e-9
    err_bf16 = verify_swiglu_equiv(
        fn, w1, w3, w2, fn_n, w1_n.to(torch.bfloat16).float(), w3_n.to(torch.bfloat16).float(), w2_n.to(torch.bfloat16).float()
    )
    assert err_bf16 < 1e-6, f"SwiGLU Po2 BF16 not bit-exact: {err_bf16}"

    p = sw_meta["perm"]
    net_k3 = k_fn[None, :] - k_sw[p][:, None]
    ok1, _ = gpu_verify_bf16_bit_exact(w1.to(torch.bfloat16)[p], w1_n.to(torch.bfloat16), k_fn, axis=1)
    ok2, _ = gpu_verify_bf16_bit_exact(w2.to(torch.bfloat16)[:, p], w2_n.to(torch.bfloat16), k_sw[p], axis=1)
    ok3, _ = gpu_verify_bf16_bit_exact(w3.to(torch.bfloat16)[p], w3_n.to(torch.bfloat16), net_k3, axis=None)
    assert ok1 and ok2 and ok3, "Unified 1D/2D BF16 bit-exactness check failed!"

    # Bug #6 negative tests: sign flip, subnormal, Inf must ALL be REJECTED!
    w_sign_flipped = w3_n.to(torch.bfloat16).clone()
    w_sign_flipped[0, 0] = -w_sign_flipped[0, 0]
    ok_sf, _ = gpu_verify_bf16_bit_exact(w3.to(torch.bfloat16)[p], w_sign_flipped, net_k3, axis=None)
    assert not ok_sf, "Bug #6 regression: sign flip was not rejected!"

    w_sub = torch.tensor([[1]], dtype=torch.uint16).view(torch.bfloat16)
    ok_sub, _ = gpu_verify_bf16_bit_exact(w_sub, w_sub, torch.zeros((1, 1), dtype=torch.int32), axis=None)
    assert not ok_sub, "Bug #6 regression: subnormal was not rejected!"

    w_inf = torch.tensor([[float("inf")]], dtype=torch.bfloat16)
    ok_inf, _ = gpu_verify_bf16_bit_exact(w_inf, w_inf, torch.zeros((1, 1), dtype=torch.int32), axis=None)
    assert not ok_inf, "Bug #6 regression: Inf was not rejected!"

    # ShortConv (width 3 for LFM2 & width 7 for LFM3) + GQA V-O Po2 (no attn_gate)
    for width in (3, 7):
        an = torch.rand(D, device=dev) + 0.2
        win = (torch.randn(3 * D, D, device=dev) * 0.05).to(torch.bfloat16).float()
        wc = torch.randn(D, width, device=dev) * 0.2
        wout = (torch.randn(D, D, device=dev) * 0.05).to(torch.bfloat16).float()
        an_n, [win_s], s_an, _, _, _, _ = optimize_norm_linear(an, [win], imp_in, po2_only=True)
        win_n, wc_n, wout_n, _, sc0, sc1, _ = optimize_shortconv(win_s, wc, wout, imp_in / (s_an * s_an), imp_in, po2_only=True)
        assert sc1 <= sc0 + 1e-9
        assert verify_shortconv_equiv(an, win, wc, wout, an_n, win_n.to(torch.bfloat16).float(), wc_n, wout_n.to(torch.bfloat16).float()) < 1e-6

    an = torch.rand(D, device=dev) + 0.2
    wq = (torch.randn(D, D, device=dev) * 0.05).to(torch.bfloat16).float()
    wk = (torch.randn(64, D, device=dev) * 0.05).to(torch.bfloat16).float()
    wv = (torch.randn(64, D, device=dev) * 0.05).to(torch.bfloat16).float()
    wo = (torch.randn(D, D, device=dev) * 0.05).to(torch.bfloat16).float()
    an_n, [wq_n, wk_n, wv_s], s_an, _, _, _, _ = optimize_norm_linear(an, [wq, wk, wv], imp_in, po2_only=True)
    wv_n, wo_n, _, vo0, vo1, _ = optimize_attn_vo(wv_s, wo, imp_in / (s_an * s_an), imp_in, 4, 1, 64, True, False)
    assert vo1 <= vo0 + 1e-9
    assert verify_attn_vo_equiv(an, wq, wk, wv, wo, None, an_n, wq_n.to(torch.bfloat16).float(), wk_n.to(torch.bfloat16).float(), wv_n.to(torch.bfloat16).float(), wo_n.to(torch.bfloat16).float(), None, 4, 1, 64) < 1e-6
    H = make_walsh_hadamard(128, device=dev)
    assert (H.T @ H - torch.eye(128, device=dev)).abs().max().item() < 1e-6


def test_heap_mckp_equivalence_and_speed():
    assert sensitivity_weight("blk.31.ffn_down.weight", 32) > sensitivity_weight("blk.15.ffn_down.weight", 32)
    assert sensitivity_weight("blk.79.attn_v.weight", 80) > sensitivity_weight("blk.40.attn_v.weight", 80)

    # Exact equivalence between O(N*M*log N) Heap-MCKP and O(N^2*M) Naive MCKP on 200 items
    items = []
    for i in range(200):
        base = 0.01 + ((i * 37) % 97) * 0.001
        items.append({
            "name": f"blk.{i}.ffn_down",
            "numel": 1000 * (1 + (i % 4)),
            "options": [
                {"qtype": "q4_K", "bpw": 4.5, "bytes": 562.5 * (1 + (i % 4)), "lat_cost": 562.5, "w_err": base * 4.0},
                {"qtype": "q5_K", "bpw": 5.5, "bytes": 687.5 * (1 + (i % 4)), "lat_cost": 687.5, "w_err": base * 2.0},
                {"qtype": "q6_K", "bpw": 6.5, "bytes": 812.5 * (1 + (i % 4)), "lat_cost": 812.5, "w_err": base * 0.7},
                {"qtype": "q8_0", "bpw": 8.5, "bytes": 1062.5 * (1 + (i % 4)), "lat_cost": 1062.5, "w_err": base * 0.1},
            ],
        })
    t0 = time.perf_counter()
    alloc_naive = _solve_mckp_naive(items, 5.2)
    t_naive = (time.perf_counter() - t0) * 1000.0
    t1 = time.perf_counter()
    alloc_heap, feasible = solve_mckp(items, 5.2)
    t_heap = (time.perf_counter() - t1) * 1000.0
    assert feasible and alloc_heap == alloc_naive, "Heap-MCKP differed from naive MCKP!"

    # Scale test: 10,000 tensors (DeepSeek-671B MoE scale)
    big_items = [{**it, "name": f"t_{k}"} for k in range(10000) for it in [items[k % 200]]]
    t2 = time.perf_counter()
    _, f_big = solve_mckp(big_items, 5.2)
    t_big = (time.perf_counter() - t2) * 1000.0
    assert f_big
    print(f"  [Heap-MCKP] 200 items: naive={t_naive:.2f}ms vs heap={t_heap:.2f}ms ({t_naive/max(t_heap,0.01):.1f}x) | 10,000 items (671B MoE): {t_big:.1f}ms")

    _, feasible_bad = solve_mckp(items[:4], 3.0)
    assert not feasible_bad


def test_reflection_and_strict_rust_parse():
    certs = [{
        "layer": 0,
        "exp_bounds": {"ffn_down": {"min_exp": 110, "max_exp": 135, "min_k": -2, "max_k": 3, "has_subnormal": False, "has_nonfinite": False}},
        "max_fwd_rel_err": 1e-7, "fwd_tol": 1e-5, "awq_err_before": 10.0, "awq_err_after": 8.0,
    }]
    res = verify_certificates(certs, "_unit_test_v2", backend="fast")
    assert res["all_valid"] and res["goals_valid"] == 1 and res["goals_failed"] == 0

    # Bug #9 negative test: corrupted TSV must be REJECTED (exit code != 0) by verif_checker.exe!
    bad_tsv = Path("why3/_bad_parse_test.tsv")
    bad_tsv.write_text("0\tffn\tCORRUPT\t135\t-1\t1\t0\t0\t1e-7\t1e-5\t10\t8\n", encoding="utf-8")
    r = subprocess.run(["tools/verif_checker.exe", str(bad_tsv), "4"], capture_output=True, text=True)
    bad_tsv.unlink(missing_ok=True)
    assert r.returncode != 0 and "parse_error" in r.stdout, f"Bug #9 regression: malformed TSV accepted! {r.stdout}"


def test_benchmark_parsers():
    assert extract_mc_choice("<think>reasoning B</think>\nTherefore the answer is \\boxed{D}.") == "D"
    assert verify_instruction("change_case:english_lowercase", {}, "<think>UPPER</think>hello world")
    assert not verify_instruction("punctuation:no_comma", {}, "wait, comma here")


if __name__ == "__main__":
    test_exact_gauge_and_strict_2d_bit_verifier()
    test_heap_mckp_equivalence_and_speed()
    test_reflection_and_strict_rust_parse()
    test_benchmark_parsers()
    print("[test_verifopt V2] ALL ASSERTIONS PASSED!")
