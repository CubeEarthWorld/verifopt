//! VerifOpt 100% Rust Mixed-Precision Quantization Engine:
//!   1. Exact Graham-scan lower convex hull, 1D Pareto-frontier solver, 2D Heap-MCKP fixed-lambda
//!      solver, (Error, Latency, Bytes) dominance pruning, and 2D Primal Swap Polish.
//!   2. Multi-threaded strict-IEEE-754 GGML block quantizers, simulators, and dequantizers
//!      (Q8_0, Q4_0, MXFP4, IQ4_NL, Q4_K, Q5_K, Q6_K, Q3_K, IQ4_XS, IQ3_S, IQ3_XXS).

use std::cmp::Ordering;
use std::collections::BinaryHeap;

use crate::numerics::{e8m0_to_f32_half, f16_to_f32, f32_to_f16_safe, num_threads};

// ============================================================================
// 1. Mixed-Precision Solvers (1D Pareto Frontier + 2D MCKP + Dominance + Polish)
// ============================================================================

#[derive(Copy, Clone, Debug)]
struct HeapEdge {
    slope: f64,
    item: usize,
    next_hull_idx: usize,
}

impl PartialEq for HeapEdge {
    fn eq(&self, other: &Self) -> bool {
        self.slope.to_bits() == other.slope.to_bits()
            && self.item == other.item
            && self.next_hull_idx == other.next_hull_idx
    }
}
impl Eq for HeapEdge {}

impl PartialOrd for HeapEdge {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for HeapEdge {
    fn cmp(&self, other: &Self) -> Ordering {
        self.slope
            .total_cmp(&other.slope)
            .then_with(|| other.item.cmp(&self.item))
            .then_with(|| other.next_hull_idx.cmp(&self.next_hull_idx))
    }
}

/// Exact Graham-scan lower convex hull of `(cost, err)` points returning local option indices.
/// Guarantees strictly increasing costs, strictly decreasing errors, and strictly decreasing slopes.
pub fn lower_convex_hull_indices(costs: &[f64], errs: &[f64]) -> Vec<usize> {
    let n = costs.len().min(errs.len());
    if n == 0 {
        return Vec::new();
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| costs[a].total_cmp(&costs[b]).then_with(|| errs[a].total_cmp(&errs[b])));

    let mut pareto: Vec<usize> = Vec::with_capacity(n);
    for idx in order {
        let c = costs[idx];
        let e = errs[idx];
        if let Some(&last) = pareto.last() {
            if e >= errs[last] - 1e-18 {
                continue;
            }
            if (c - costs[last]).abs() <= 1e-12 {
                *pareto.last_mut().unwrap() = idx;
                continue;
            }
        }
        pareto.push(idx);
    }

    let mut hull: Vec<usize> = Vec::with_capacity(pareto.len());
    for idx in pareto {
        while hull.len() >= 2 {
            let a = hull[hull.len() - 2];
            let b = hull[hull.len() - 1];
            let dc1 = costs[b] - costs[a];
            let de1 = errs[a] - errs[b];
            let dc2 = costs[idx] - costs[b];
            let de2 = errs[b] - errs[idx];
            if de1 * dc2 <= de2 * dc1 + 1e-18 {
                hull.pop();
            } else {
                break;
            }
        }
        hull.push(idx);
    }
    hull
}

/// Exact 1D/2D Active-Edge Max-Heap MCKP on lower convex hulls for composite cost `C(lam) = bytes + lam * lat_us`.
/// Returns `Ok((tot_bytes, tot_lat, tot_err, min_bytes, max_bytes))` or `Err(code)` (`-2` = bytes infeasible, `-3` = lat infeasible).
pub fn solve_mckp_fixed_lambda_impl(
    item_offsets: &[usize],
    opt_bytes: &[f64],
    opt_lat: &[f64],
    opt_err: &[f64],
    budget_bytes: f64,
    lam: f64,
    budget_lat_us: Option<f64>,
    out_chosen_local: &mut [usize],
) -> Result<(f64, f64, f64, f64, f64), i32> {
    if item_offsets.len() < 2 {
        return Ok((0.0, 0.0, 0.0, 0.0, 0.0));
    }
    let n_items = item_offsets.len() - 1;
    let mut hulls: Vec<Vec<(usize, f64)>> = Vec::with_capacity(n_items);
    let mut cur_h = vec![0usize; n_items];
    let mut cur_bytes = 0.0f64;
    let mut cur_lat = 0.0f64;
    let mut cur_err = 0.0f64;
    let mut max_bytes = 0.0f64;

    for i in 0..n_items {
        let s = item_offsets[i];
        let e = item_offsets[i + 1];
        if s >= e {
            return Err(-1);
        }
        let m = e - s;
        let mut costs = Vec::with_capacity(m);
        for k in 0..m {
            let c = opt_bytes[s + k] + lam * opt_lat[s + k];
            if !(c > 0.0 && c.is_finite()) {
                return Err(-1);
            }
            costs.push(c);
        }
        let h_idx = lower_convex_hull_indices(&costs, &opt_err[s..e]);
        if h_idx.is_empty() {
            return Err(-1);
        }
        let h: Vec<(usize, f64)> = h_idx.into_iter().map(|loc| (loc, costs[loc])).collect();
        let first_loc = h[0].0;
        let last_loc = h[h.len() - 1].0;
        cur_bytes += opt_bytes[s + first_loc];
        cur_lat += opt_lat[s + first_loc];
        cur_err += opt_err[s + first_loc];
        max_bytes += opt_bytes[s + last_loc];
        hulls.push(h);
    }
    let min_bytes = cur_bytes;
    if cur_bytes > budget_bytes + 1e-6 {
        return Err(-2);
    }
    if let Some(bl) = budget_lat_us {
        if cur_lat > bl + 1e-6 {
            return Err(-3);
        }
    }

    let mut heap = BinaryHeap::with_capacity(n_items);
    for i in 0..n_items {
        let h = &hulls[i];
        if h.len() > 1 {
            let s = item_offsets[i];
            let dc = h[1].1 - h[0].1;
            let de = opt_err[s + h[0].0] - opt_err[s + h[1].0];
            if dc > 0.0 && de > 0.0 {
                heap.push(HeapEdge { slope: de / dc.max(1e-12), item: i, next_hull_idx: 1 });
            }
        }
    }

    while let Some(edge) = heap.pop() {
        let i = edge.item;
        let nxt = edge.next_hull_idx;
        let cur = cur_h[i];
        if nxt != cur + 1 {
            continue;
        }
        let s = item_offsets[i];
        let h = &hulls[i];
        let l0 = h[cur].0;
        let l1 = h[nxt].0;
        let db = opt_bytes[s + l1] - opt_bytes[s + l0];
        let dl = opt_lat[s + l1] - opt_lat[s + l0];
        if cur_bytes + db > budget_bytes + 1e-6 {
            continue;
        }
        if let Some(bl) = budget_lat_us {
            if cur_lat + dl > bl + 1e-6 {
                continue;
            }
        }
        cur_h[i] = nxt;
        cur_bytes += db;
        cur_lat += dl;
        cur_err += opt_err[s + l1] - opt_err[s + l0];
        if nxt + 1 < h.len() {
            let dc2 = h[nxt + 1].1 - h[nxt].1;
            let de2 = opt_err[s + h[nxt].0] - opt_err[s + h[nxt + 1].0];
            if dc2 > 0.0 && de2 > 0.0 {
                heap.push(HeapEdge { slope: de2 / dc2.max(1e-12), item: i, next_hull_idx: nxt + 1 });
            }
        }
    }

    for i in 0..n_items {
        out_chosen_local[i] = hulls[i][cur_h[i]].0;
    }
    Ok((cur_bytes, cur_lat, cur_err, min_bytes, max_bytes))
}

/// 2-pass exact `(err, lat, bytes)` & `(err, lat)` dominance pruning with byte-feasibility guard.
/// Writes `1` (keep) or `0` (prune) into `out_keep` and returns total pruned count.
pub fn prune_speed_dominated_impl(
    item_offsets: &[usize],
    opt_bytes: &[f64],
    opt_lat: &[f64],
    opt_err: &[f64],
    opt_is_copy: &[u8],
    budget_bytes: f64,
    prune_el_dominated: bool,
    out_keep: &mut [u8],
) -> usize {
    if item_offsets.len() < 2 {
        return 0;
    }
    let n_items = item_offsets.len() - 1;
    let total_opts = item_offsets[n_items];
    out_keep[..total_opts].fill(0);

    let mut stage1_indices: Vec<Vec<usize>> = Vec::with_capacity(n_items);
    let mut n_pruned = 0usize;

    for i in 0..n_items {
        let s = item_offsets[i];
        let e = item_offsets[i + 1];
        let mut kept = Vec::with_capacity(e - s);
        for a in s..e {
            if opt_is_copy[a] != 0 {
                kept.push(a);
                continue;
            }
            let mut dom3 = false;
            for b in s..e {
                if a == b { continue; }
                if opt_err[b] <= opt_err[a] + 1e-15
                    && opt_lat[b] <= opt_lat[a] + 1e-9
                    && opt_bytes[b] <= opt_bytes[a] + 1e-6
                    && (opt_err[b] < opt_err[a] - 1e-15
                        || opt_lat[b] < opt_lat[a] - 1e-9
                        || opt_bytes[b] < opt_bytes[a] - 1e-6)
                {
                    dom3 = true;
                    break;
                }
            }
            if dom3 {
                n_pruned += 1;
            } else {
                kept.push(a);
            }
        }
        if kept.is_empty() {
            kept.extend(s..e);
        }
        stage1_indices.push(kept);
    }

    if !prune_el_dominated {
        for kept in &stage1_indices {
            for &idx in kept {
                out_keep[idx] = 1;
            }
        }
        return n_pruned;
    }

    let mut el_indices: Vec<Vec<usize>> = Vec::with_capacity(n_items);
    let mut min_bytes_after = 0.0f64;
    for kept1 in &stage1_indices {
        let mut kept2 = Vec::with_capacity(kept1.len());
        for &a in kept1 {
            if opt_is_copy[a] != 0 {
                kept2.push(a);
                continue;
            }
            let mut dom_el = false;
            for &b in kept1 {
                if a == b { continue; }
                if opt_err[b] <= opt_err[a] + 1e-15
                    && opt_lat[b] <= opt_lat[a] + 1e-9
                    && (opt_err[b] < opt_err[a] - 1e-15 || opt_lat[b] < opt_lat[a] - 1e-9)
                {
                    dom_el = true;
                    break;
                }
            }
            if !dom_el {
                kept2.push(a);
            }
        }
        if kept2.is_empty() {
            kept2.extend_from_slice(kept1);
        }
        let mb = kept2.iter().map(|&idx| opt_bytes[idx]).fold(f64::INFINITY, f64::min);
        min_bytes_after += mb;
        el_indices.push(kept2);
    }

    if min_bytes_after <= budget_bytes + 1e-6 {
        let mut n_el = 0usize;
        for (k1, k2) in stage1_indices.iter().zip(el_indices.iter()) {
            n_el += k1.len() - k2.len();
            for &idx in k2 {
                out_keep[idx] = 1;
            }
        }
        return n_pruned + n_el;
    }

    let mut n_el = 0usize;
    for (k1, k2) in stage1_indices.iter().zip(el_indices.iter()) {
        let mut kept = k2.clone();
        let min_b_idx = *k1
            .iter()
            .min_by(|&&a, &&b| opt_bytes[a].total_cmp(&opt_bytes[b]).then_with(|| opt_lat[a].total_cmp(&opt_lat[b])))
            .unwrap();
        if !kept.contains(&min_b_idx) {
            kept.push(min_b_idx);
        }
        n_el += k1.len() - kept.len();
        for &idx in &kept {
            out_keep[idx] = 1;
        }
    }
    n_pruned + n_el
}

/// 2D Latency-Aware Primal Swap Polish closing discrete Lagrangian duality gaps.
/// Mutates `chosen_local` in-place and returns `(tot_b, tot_l, tot_e)`.
pub fn primal_polish_2d_impl(
    item_offsets: &[usize],
    opt_bytes: &[f64],
    opt_lat: &[f64],
    opt_tg: &[f64],
    opt_err: &[f64],
    chosen_local: &mut [usize],
    budget_bytes: f64,
    target_lat_us: f64,
    target_tg_us: Option<f64>,
) -> (f64, f64, f64) {
    if item_offsets.len() < 2 {
        return (0.0, 0.0, 0.0);
    }
    let n_items = item_offsets.len() - 1;
    let mut tot_b = 0.0f64;
    let mut tot_l = 0.0f64;
    let mut tot_tg = 0.0f64;
    let mut tot_e = 0.0f64;
    for i in 0..n_items {
        let idx = item_offsets[i] + chosen_local[i];
        tot_b += opt_bytes[idx];
        tot_l += opt_lat[idx];
        tot_tg += opt_tg[idx];
        tot_e += opt_err[idx];
    }

    let mut donors: Vec<(f64, usize, usize, f64, f64, f64, f64)> = Vec::new();
    let mut used = vec![0u32; n_items];
    let mut stamp = 0u32;

    for _ in 0..(n_items * 2) {
        let slack_l = target_lat_us - tot_l;
        let slack_b = budget_bytes - tot_b;
        let slack_tg = target_tg_us.map(|t| t - tot_tg).unwrap_or(f64::INFINITY);
        if slack_l <= 1e-6 && slack_b <= 1e-6 {
            break;
        }

        donors.clear();
        for i in 0..n_items {
            let s = item_offsets[i];
            let e = item_offsets[i + 1];
            let cur = s + chosen_local[i];
            let cb = opt_bytes[cur];
            let cl = opt_lat[cur];
            let ctg = opt_tg[cur];
            let ce = opt_err[cur];
            for k in 0..(e - s) {
                let ao = s + k;
                let fb = cb - opt_bytes[ao];
                let fl = cl - opt_lat[ao];
                if fb <= 1e-6 && fl <= 1e-6 {
                    continue;
                }
                let al = opt_lat[ao] - cl;
                let atg = opt_tg[ao] - ctg;
                let ae = opt_err[ao] - ce;
                if al <= slack_l + 1e-6 && atg <= slack_tg + 1e-6 {
                    let denom = if fb > 1e-6 { fb.max(1.0) } else { (fl * 500_000.0).max(1.0) };
                    donors.push((ae / denom, i, k, fb, al, atg, ae));
                }
            }
        }
        donors.sort_by(|a, b| a.0.total_cmp(&b.0));

        let mut best_score = f64::NEG_INFINITY;
        let mut best_j = usize::MAX;
        let mut best_u = 0usize;
        let mut best_picked: Vec<(usize, usize)> = Vec::new();
        let mut best_deltas = (0.0f64, 0.0f64, 0.0f64, 0.0f64);

        for j in 0..n_items {
            let s = item_offsets[j];
            let e = item_offsets[j + 1];
            let cur = s + chosen_local[j];
            let cb = opt_bytes[cur];
            let cl = opt_lat[cur];
            let ctg = opt_tg[cur];
            let ce = opt_err[cur];
            for k in 0..(e - s) {
                let uo = s + k;
                let de = ce - opt_err[uo];
                if de <= 1e-12 {
                    continue;
                }
                let db = opt_bytes[uo] - cb;
                let dl = opt_lat[uo] - cl;
                let dtg = opt_tg[uo] - ctg;
                if db <= slack_b + 1e-6 && dl <= slack_l + 1e-6 && dtg <= slack_tg + 1e-6 {
                    let score = de / dl.max(1e-3);
                    if score > best_score {
                        best_score = score;
                        best_j = j;
                        best_u = k;
                        best_picked.clear();
                        best_deltas = (db, dl, dtg, de);
                    }
                } else {
                    let need_b = (db - slack_b).max(0.0);
                    let need_l = (dl - slack_l).max(0.0);
                    let need_tg = (dtg - slack_tg).max(0.0);
                    stamp = stamp.wrapping_add(1);
                    if stamp == 0 {
                        used.fill(0);
                        stamp = 1;
                    }
                    used[j] = stamp;
                    let mut picked: Vec<(usize, usize)> = Vec::new();
                    let (mut acc_b, mut acc_l, mut acc_tg, mut acc_e) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
                    for &(_, di, dk, fb, al, atg, ae) in &donors {
                        if used[di] == stamp { continue; }
                        if need_l > 0.0 && al >= 0.0 { continue; }
                        if need_tg > 0.0 && atg >= 0.0 { continue; }
                        if need_b > 0.0 && fb <= 0.0 { continue; }
                        if dl + acc_l + al > slack_l + 1e-6 && al > 0.0 { continue; }
                        if dtg + acc_tg + atg > slack_tg + 1e-6 && atg > 0.0 { continue; }
                        used[di] = stamp;
                        picked.push((di, dk));
                        acc_b += fb;
                        acc_l += al;
                        acc_tg += atg;
                        acc_e += ae;
                        if acc_b >= need_b - 1e-6
                            && dl + acc_l <= slack_l + 1e-6
                            && dtg + acc_tg <= slack_tg + 1e-6
                        {
                            break;
                        }
                    }
                    if !picked.is_empty()
                        && acc_b >= need_b - 1e-6
                        && dl + acc_l <= slack_l + 1e-6
                        && dtg + acc_tg <= slack_tg + 1e-6
                    {
                        let net_de = de - acc_e;
                        let net_dl = dl + acc_l;
                        if net_de > 1e-12 {
                            let score = net_de / net_dl.max(1e-3);
                            if score > best_score {
                                best_score = score;
                                best_j = j;
                                best_u = k;
                                best_picked = picked;
                                best_deltas = (db - acc_b, net_dl, dtg + acc_tg, net_de);
                            }
                        }
                    }
                }
            }
        }

        if best_j == usize::MAX {
            break;
        }
        for &(di, dk) in &best_picked {
            chosen_local[di] = dk;
        }
        chosen_local[best_j] = best_u;
        tot_b += best_deltas.0;
        tot_l += best_deltas.1;
        tot_tg += best_deltas.2;
        tot_e -= best_deltas.3;
    }

    (tot_b, tot_l, tot_e)
}

// ============================================================================
// 2. Multi-Threaded Strict-IEEE-754 GGML Block Quantizer, Simulator & Dequant
// ============================================================================

#[repr(u32)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum GgmlQtype {
    Q8_0 = 0,
    Q4_0 = 1,
    Mxfp4 = 2,
    Iq4Nl = 3,
    Q4K = 4,
    Q5K = 5,
    Q6K = 6,
    Q3K = 7,
    Iq4Xs = 8,
}

impl GgmlQtype {
    pub fn from_u32(v: u32) -> Option<Self> {
        match v {
            0 => Some(Self::Q8_0),
            1 => Some(Self::Q4_0),
            2 => Some(Self::Mxfp4),
            3 => Some(Self::Iq4Nl),
            4 => Some(Self::Q4K),
            5 => Some(Self::Q5K),
            6 => Some(Self::Q6K),
            7 => Some(Self::Q3K),
            8 => Some(Self::Iq4Xs),
            _ => None,
        }
    }

    pub fn from_gguf_type_id(code: u32) -> Option<Self> {
        match code {
            8 => Some(Self::Q8_0),
            2 => Some(Self::Q4_0),
            39 => Some(Self::Mxfp4),
            20 => Some(Self::Iq4Nl),
            12 => Some(Self::Q4K),
            13 => Some(Self::Q5K),
            14 => Some(Self::Q6K),
            11 => Some(Self::Q3K),
            23 => Some(Self::Iq4Xs),
            _ => None,
        }
    }

    #[inline]
    pub const fn gguf_type_id(self) -> u32 {
        match self {
            Self::Q8_0 => 8,
            Self::Q4_0 => 2,
            Self::Mxfp4 => 39,
            Self::Iq4Nl => 20,
            Self::Q4K => 12,
            Self::Q5K => 13,
            Self::Q6K => 14,
            Self::Q3K => 11,
            Self::Iq4Xs => 23,
        }
    }

    #[inline]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Q8_0 => "q8_0",
            Self::Q4_0 => "q4_0",
            Self::Mxfp4 => "mxfp4",
            Self::Iq4Nl => "iq4_nl",
            Self::Q4K => "q4_K",
            Self::Q5K => "q5_K",
            Self::Q6K => "q6_K",
            Self::Q3K => "q3_K",
            Self::Iq4Xs => "iq4_xs",
        }
    }

    #[inline]
    pub fn bpw(self) -> f64 {
        (self.type_size() as f64) * 8.0 / (self.block_size() as f64)
    }

    #[inline]
    pub const fn is_packable(self) -> bool {
        !matches!(self, Self::Q3K)
    }

    #[inline]
    pub fn block_size(self) -> usize {
        match self {
            Self::Q8_0 | Self::Q4_0 | Self::Mxfp4 | Self::Iq4Nl => 32,
            Self::Q4K | Self::Q5K | Self::Q6K | Self::Q3K | Self::Iq4Xs => 256,
        }
    }

    #[inline]
    pub fn type_size(self) -> usize {
        match self {
            Self::Q8_0 => 34,
            Self::Q4_0 => 18,
            Self::Mxfp4 => 17,
            Self::Iq4Nl => 18,
            Self::Q4K => 144,
            Self::Q5K => 176,
            Self::Q6K => 210,
            Self::Q3K => 110,
            Self::Iq4Xs => 136,
        }
    }
}

const IQ4_NL_KVALUES: [f32; 16] = [
    -127.0, -104.0, -83.0, -65.0, -49.0, -35.0, -22.0, -10.0,
    1.0, 13.0, 25.0, 38.0, 53.0, 69.0, 89.0, 113.0,
];
const IQ4_NL_MIDS: [f32; 15] = [
    -115.5, -93.5, -74.0, -57.0, -42.0, -28.5, -16.0, -4.5,
    7.0, 19.0, 31.5, 45.5, 61.0, 79.0, 101.0,
];

const MXFP4_KVALUES: [f32; 16] = [
    0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0,
    0.0, -1.0, -2.0, -3.0, -4.0, -6.0, -8.0, -12.0,
];
const MXFP4_SORTED_VALS: [f32; 15] = [
    -12.0, -8.0, -6.0, -4.0, -3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0,
];
const MXFP4_SORTED_CODES: [u8; 15] = [
    15, 14, 13, 12, 11, 10, 9, 0, 1, 2, 3, 4, 5, 6, 7,
];
const MXFP4_MIDS: [f32; 14] = [
    -10.0, -7.0, -5.0, -3.5, -2.5, -1.5, -0.5, 0.5, 1.5, 2.5, 3.5, 5.0, 7.0, 10.0,
];

#[inline(always)]
fn safe_inv(x: f32) -> f32 {
    if x.abs() > 1e-30 { 1.0 / x } else { 0.0 }
}

#[inline(always)]
fn bucketize_15(x: f32, mids: &[f32; 15]) -> usize {
    let mut lo = 0usize;
    let mut hi = 15usize;
    while lo < hi {
        let mid = (lo + hi) >> 1;
        if x > mids[mid] {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    lo
}

#[inline(always)]
fn bucketize_14(x: f32, mids: &[f32; 14]) -> usize {
    let mut lo = 0usize;
    let mut hi = 14usize;
    while lo < hi {
        let mid = (lo + hi) >> 1;
        if x > mids[mid] {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    lo
}

#[inline(always)]
fn read_f16_le(b: &[u8]) -> f32 {
    f16_to_f32(u16::from_le_bytes([b[0], b[1]]))
}

#[inline(always)]
fn write_f16_le(b: &mut [u8], h: u16) {
    let le = h.to_le_bytes();
    b[0] = le[0];
    b[1] = le[1];
}

#[inline(always)]
fn unpack_q4k_scales(sc_bytes: &[u8], sc: &mut [u8; 8], mn: &mut [u8; 8]) {
    for j in 0..4 {
        let d = sc_bytes[j];
        let m = sc_bytes[4 + j];
        let md = sc_bytes[8 + j];
        sc[j] = d & 0x3F;
        mn[j] = m & 0x3F;
        sc[4 + j] = (md & 0x0F) | ((d >> 2) & 0x30);
        mn[4 + j] = (md >> 4) | ((m >> 2) & 0x30);
    }
}

#[inline(always)]
fn pack_q4k_scales(sc: &[u8; 8], mn: &[u8; 8], out: &mut [u8]) {
    for j in 0..4 {
        let sl = sc[j] & 0x3F;
        let sh = sc[4 + j] & 0x3F;
        let ml = mn[j] & 0x3F;
        let mh = mn[4 + j] & 0x3F;
        out[j] = sl | ((sh & 0x30) << 2);
        out[4 + j] = ml | ((mh & 0x30) << 2);
        out[8 + j] = (sh & 0x0F) | ((mh & 0x0F) << 4);
    }
}

fn dequant_block(qt: GgmlQtype, src: &[u8], dst: &mut [f32]) {
    match qt {
        GgmlQtype::Q8_0 => {
            let d = read_f16_le(&src[0..2]);
            for j in 0..32 {
                dst[j] = d * ((src[2 + j] as i8) as f32);
            }
        }
        GgmlQtype::Q4_0 => {
            let d = read_f16_le(&src[0..2]);
            for j in 0..16 {
                let v = src[2 + j];
                dst[j] = d * (((v & 0x0F) as i32 - 8) as f32);
                dst[16 + j] = d * (((v >> 4) as i32 - 8) as f32);
            }
        }
        GgmlQtype::Mxfp4 => {
            let d = e8m0_to_f32_half(src[0]);
            for j in 0..16 {
                let v = src[1 + j];
                dst[j] = d * MXFP4_KVALUES[(v & 0x0F) as usize];
                dst[16 + j] = d * MXFP4_KVALUES[(v >> 4) as usize];
            }
        }
        GgmlQtype::Iq4Nl => {
            let d = read_f16_le(&src[0..2]);
            for j in 0..16 {
                let v = src[2 + j];
                dst[j] = d * IQ4_NL_KVALUES[(v & 0x0F) as usize];
                dst[16 + j] = d * IQ4_NL_KVALUES[(v >> 4) as usize];
            }
        }
        GgmlQtype::Q4K => {
            let d = read_f16_le(&src[0..2]);
            let dmin = read_f16_le(&src[2..4]);
            let mut sc = [0u8; 8];
            let mut mn = [0u8; 8];
            unpack_q4k_scales(&src[4..16], &mut sc, &mut mn);
            let qs = &src[16..144];
            for g in 0..4 {
                let dl0 = d * (sc[2 * g] as f32);
                let ml0 = dmin * (mn[2 * g] as f32);
                let dl1 = d * (sc[2 * g + 1] as f32);
                let ml1 = dmin * (mn[2 * g + 1] as f32);
                for j in 0..32 {
                    let b = qs[g * 32 + j];
                    dst[g * 64 + j] = dl0 * ((b & 0x0F) as f32) - ml0;
                    dst[g * 64 + 32 + j] = dl1 * ((b >> 4) as f32) - ml1;
                }
            }
        }
        GgmlQtype::Q5K => {
            let d = read_f16_le(&src[0..2]);
            let dmin = read_f16_le(&src[2..4]);
            let mut sc = [0u8; 8];
            let mut mn = [0u8; 8];
            unpack_q4k_scales(&src[4..16], &mut sc, &mut mn);
            let qh = &src[16..48];
            let qs = &src[48..176];
            for g in 0..4 {
                let s0 = 2 * g;
                let s1 = 2 * g + 1;
                let dl0 = d * (sc[s0] as f32);
                let ml0 = dmin * (mn[s0] as f32);
                let dl1 = d * (sc[s1] as f32);
                let ml1 = dmin * (mn[s1] as f32);
                for j in 0..32 {
                    let b = qs[g * 32 + j];
                    let hb0 = ((qh[j] >> s0) & 1) << 4;
                    let hb1 = ((qh[j] >> s1) & 1) << 4;
                    dst[g * 64 + j] = dl0 * (((b & 0x0F) | hb0) as f32) - ml0;
                    dst[g * 64 + 32 + j] = dl1 * (((b >> 4) | hb1) as f32) - ml1;
                }
            }
        }
        GgmlQtype::Q6K => {
            let ql = &src[0..128];
            let qh = &src[128..192];
            let scales = &src[192..208];
            let d = read_f16_le(&src[208..210]);
            for half in 0..2 {
                let ql_h = &ql[half * 64..(half + 1) * 64];
                let qh_h = &qh[half * 32..(half + 1) * 32];
                for j in 0..32 {
                    let q1 = ((ql_h[j] & 0x0F) | (((qh_h[j] >> 0) & 3) << 4)) as i32 - 32;
                    let q2 = ((ql_h[32 + j] & 0x0F) | (((qh_h[j] >> 2) & 3) << 4)) as i32 - 32;
                    let q3 = ((ql_h[j] >> 4) | (((qh_h[j] >> 4) & 3) << 4)) as i32 - 32;
                    let q4 = ((ql_h[32 + j] >> 4) | (((qh_h[j] >> 6) & 3) << 4)) as i32 - 32;
                    let is = j / 16;
                    let sb_base = half * 8;
                    let out_base = half * 128;
                    dst[out_base + j] = d * ((scales[sb_base + is] as i8) as f32) * (q1 as f32);
                    dst[out_base + 32 + j] = d * ((scales[sb_base + is + 2] as i8) as f32) * (q2 as f32);
                    dst[out_base + 64 + j] = d * ((scales[sb_base + is + 4] as i8) as f32) * (q3 as f32);
                    dst[out_base + 96 + j] = d * ((scales[sb_base + is + 6] as i8) as f32) * (q4 as f32);
                }
            }
        }
        GgmlQtype::Q3K => {
            let hmask = &src[0..32];
            let qs = &src[32..96];
            let sb = &src[96..108];
            let d = read_f16_le(&src[108..110]);
            let mut scales = [0i32; 16];
            for i in 0..8 {
                let ls0 = (sb[i] & 0x0F) as i32;
                let ls1 = (sb[i] >> 4) as i32;
                let hs0 = ((sb[8 + (i % 4)] >> (2 * (i / 4))) & 3) as i32;
                let hs1 = ((sb[8 + (i % 4)] >> (2 * (i / 4) + 4)) & 3) as i32;
                scales[i] = (ls0 | (hs0 << 4)) - 32;
                scales[8 + i] = (ls1 | (hs1 << 4)) - 32;
            }
            for half in 0..2 {
                let qh_off = half * 32;
                for p in 0..4 {
                    let shift = 2 * p;
                    let hm_bit = half * 4 + p;
                    for j in 0..32 {
                        let idx = half * 128 + p * 32 + j;
                        let ql = ((qs[qh_off + j] >> shift) & 3) as i32;
                        let hm = (((hmask[j] >> hm_bit) & 1) ^ 1) as i32;
                        let q = ql - (hm << 2);
                        dst[idx] = d * (scales[idx / 16] as f32) * (q as f32);
                    }
                }
            }
        }
        GgmlQtype::Iq4Xs => {
            let d = read_f16_le(&src[0..2]);
            let sh = u16::from_le_bytes([src[2], src[3]]) as u32;
            let sl = &src[4..8];
            let qs = &src[8..136];
            for sb in 0..8 {
                let low4 = if sb % 2 == 0 { sl[sb / 2] & 0x0F } else { sl[sb / 2] >> 4 } as i32;
                let hi2 = ((sh >> (2 * sb)) & 3) as i32;
                let dl = d * (((low4 | (hi2 << 4)) - 32) as f32);
                for j in 0..16 {
                    let b = qs[sb * 16 + j];
                    dst[sb * 32 + j] = dl * IQ4_NL_KVALUES[(b & 0x0F) as usize];
                    dst[sb * 32 + 16 + j] = dl * IQ4_NL_KVALUES[(b >> 4) as usize];
                }
            }
        }
    }
}

fn pack_qkx2_block(w: &[f32], imp: &[f32], qmax: i32, refine_iters: usize, out_raw: &mut [u8], out_deq: &mut [f32]) {
    let qmax_f = qmax as f32;
    let mut raw_sc = [0.0f32; 8];
    let mut raw_mn = [0.0f32; 8];

    for sb in 0..8 {
        let ws = &w[sb * 32..(sb + 1) * 32];
        let is = &imp[sb * 32..(sb + 1) * 32];
        let mut s2 = 0.0f32;
        let mut wmin = 0.0f32;
        let mut wmax = 0.0f32;
        for j in 0..32 {
            let v = ws[j];
            s2 += v * v;
            if v < wmin { wmin = v; }
            if v > wmax { wmax = v; }
        }
        let sigma2 = s2 * (1.0 / 32.0);
        let mut wt = [0.0f32; 32];
        let mut wsum = 0.0f64;
        let mut wx = 0.0f64;
        for j in 0..32 {
            let wj = is[j].max(1e-12) * (sigma2 + ws[j] * ws[j]);
            wt[j] = wj;
            wsum += wj as f64;
            wx += (wj as f64) * (ws[j] as f64);
        }
        let wsum_c = wsum.max(1e-30);
        let mut best_err = f64::INFINITY;
        let mut best_sc = 0.0f32;
        let mut best_mn = 0.0f32;
        for &clip in &[1.0f32, 0.93, 0.86, 0.78] {
            let mn0 = (-wmin * clip).max(0.0);
            let sc0 = ((wmax * clip + mn0) / qmax_f).max(1e-30);
            let inv_sc0 = 1.0 / sc0;
            let mut wq = 0.0f64;
            let mut wqq = 0.0f64;
            let mut wqx = 0.0f64;
            let mut qs = [0.0f32; 32];
            for j in 0..32 {
                let q = ((ws[j] + mn0) * inv_sc0).round_ties_even().clamp(0.0, qmax_f);
                qs[j] = q;
                let wf = wt[j] as f64;
                let qf = q as f64;
                wq += wf * qf;
                wqq += wf * qf * qf;
                wqx += wf * qf * (ws[j] as f64);
            }
            let det = wsum_c * wqq - wq * wq;
            let (sc_ls, mn_ls) = if det > 1e-24 {
                (
                    ((wsum_c * wqx - wq * wx) / det).max(0.0) as f32,
                    ((wq * wqx - wqq * wx) / det).max(0.0) as f32,
                )
            } else {
                (sc0, mn0)
            };
            let mut err = 0.0f64;
            for j in 0..32 {
                let d = (ws[j] as f64) - ((sc_ls as f64) * (qs[j] as f64) - (mn_ls as f64));
                err += (is[j].max(1e-12) as f64) * d * d;
            }
            if err < best_err {
                best_err = err;
                best_sc = sc_ls;
                best_mn = mn_ls;
            }
        }
        raw_sc[sb] = best_sc;
        raw_mn[sb] = best_mn;
    }

    let max_sc = raw_sc.iter().copied().fold(0.0f32, f32::max);
    let max_mn = raw_mn.iter().copied().fold(0.0f32, f32::max);
    let mut d_h = f32_to_f16_safe(max_sc / 63.0);
    let mut dm_h = f32_to_f16_safe(max_mn / 63.0);
    let mut d = f16_to_f32(d_h);
    let mut dm = f16_to_f32(dm_h);
    let mut sc_i = [0u8; 8];
    let mut mn_i = [0u8; 8];
    let mut q_i = [0u8; 256];

    for sb in 0..8 {
        sc_i[sb] = if d > 0.0 { (raw_sc[sb] / d).round_ties_even().clamp(0.0, 63.0) as u8 } else { 0 };
        mn_i[sb] = if dm > 0.0 { (raw_mn[sb] / dm).round_ties_even().clamp(0.0, 63.0) as u8 } else { 0 };
        let dl = d * (sc_i[sb] as f32);
        let ml = dm * (mn_i[sb] as f32);
        let inv_dl = safe_inv(dl);
        for j in 0..32 {
            let idx = sb * 32 + j;
            q_i[idx] = if dl > 0.0 { ((w[idx] + ml) * inv_dl).round_ties_even().clamp(0.0, qmax_f) as u8 } else { 0 };
        }
    }

    for _ in 0..refine_iters {
        // Jointly refine (d, dmin) via 2x2 weighted LS
        let (mut cur_err, mut suu, mut svv, mut suv, mut sux, mut svx) = (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
        for sb in 0..8 {
            let sf = sc_i[sb] as f64;
            let mf = mn_i[sb] as f64;
            let dl = (d as f64) * sf;
            let ml = (dm as f64) * mf;
            for j in 0..32 {
                let idx = sb * 32 + j;
                let iw = imp[idx].max(1e-12) as f64;
                let wv = w[idx] as f64;
                let u = sf * (q_i[idx] as f64);
                let diff = wv - (dl * (q_i[idx] as f64) - ml);
                cur_err += iw * diff * diff;
                suu += iw * u * u;
                svv += iw * mf * mf;
                suv += iw * u * mf;
                sux += iw * u * wv;
                svx += iw * mf * wv;
            }
        }
        let det = suu * svv - suv * suv;
        let (dc_raw, dmc_raw) = if det > 1e-24 {
            (((svv * sux - suv * svx) / det).max(0.0) as f32, ((suv * sux - suu * svx) / det).max(0.0) as f32)
        } else if suu > 1e-24 {
            ((sux / suu).max(0.0) as f32, dm)
        } else {
            (d, dm)
        };
        let dc_h = f32_to_f16_safe(dc_raw);
        let dmc_h = f32_to_f16_safe(dmc_raw);
        let dc = f16_to_f32(dc_h);
        let dmc = f16_to_f32(dmc_h);
        let mut q_cand = [0u8; 256];
        let mut cand_err = 0.0f64;
        for sb in 0..8 {
            let dl = dc * (sc_i[sb] as f32);
            let ml = dmc * (mn_i[sb] as f32);
            let inv_dl = safe_inv(dl);
            for j in 0..32 {
                let idx = sb * 32 + j;
                let qv = if dl > 0.0 { ((w[idx] + ml) * inv_dl).round_ties_even().clamp(0.0, qmax_f) as u8 } else { 0 };
                q_cand[idx] = qv;
                let diff = (w[idx] as f64) - ((dl as f64) * (qv as f64) - (ml as f64));
                cand_err += (imp[idx].max(1e-12) as f64) * diff * diff;
            }
        }
        if cand_err < cur_err {
            d_h = dc_h;
            dm_h = dmc_h;
            d = dc;
            dm = dmc;
            q_i = q_cand;
        }
        // Polish 6-bit (sc_i, mn_i) per sub-block
        for sb in 0..8 {
            let mut best_e = 0.0f64;
            let dl0 = d * (sc_i[sb] as f32);
            let ml0 = dm * (mn_i[sb] as f32);
            for j in 0..32 {
                let idx = sb * 32 + j;
                let diff = (w[idx] as f64) - ((dl0 as f64) * (q_i[idx] as f64) - (ml0 as f64));
                best_e += (imp[idx].max(1e-12) as f64) * diff * diff;
            }
            let (mut bsc, mut bmn) = (sc_i[sb], mn_i[sb]);
            let mut bq = [0u8; 32];
            bq.copy_from_slice(&q_i[sb * 32..(sb + 1) * 32]);
            for ds in -1i32..=1 {
                let sc_t = ((sc_i[sb] as i32) + ds).clamp(0, 63) as u8;
                let dl = d * (sc_t as f32);
                let inv_dl = safe_inv(dl);
                for dm_d in -1i32..=1 {
                    if ds == 0 && dm_d == 0 { continue; }
                    let mn_t = ((mn_i[sb] as i32) + dm_d).clamp(0, 63) as u8;
                    let ml = dm * (mn_t as f32);
                    let mut e = 0.0f64;
                    let mut qt = [0u8; 32];
                    for j in 0..32 {
                        let idx = sb * 32 + j;
                        let qv = if dl > 0.0 { ((w[idx] + ml) * inv_dl).round_ties_even().clamp(0.0, qmax_f) as u8 } else { 0 };
                        qt[j] = qv;
                        let diff = (w[idx] as f64) - ((dl as f64) * (qv as f64) - (ml as f64));
                        e += (imp[idx].max(1e-12) as f64) * diff * diff;
                    }
                    if e < best_e {
                        best_e = e;
                        bsc = sc_t;
                        bmn = mn_t;
                        bq = qt;
                    }
                }
            }
            sc_i[sb] = bsc;
            mn_i[sb] = bmn;
            q_i[sb * 32..(sb + 1) * 32].copy_from_slice(&bq);
        }
    }

    for sb in 0..8 {
        let dl = d * (sc_i[sb] as f32);
        let ml = dm * (mn_i[sb] as f32);
        for j in 0..32 {
            let idx = sb * 32 + j;
            out_deq[idx] = dl * (q_i[idx] as f32) - ml;
        }
    }
    if !out_raw.is_empty() {
        write_f16_le(&mut out_raw[0..2], d_h);
        write_f16_le(&mut out_raw[2..4], dm_h);
        pack_q4k_scales(&sc_i, &mn_i, &mut out_raw[4..16]);
        if qmax == 15 {
            let qs = &mut out_raw[16..144];
            for g in 0..4 {
                for j in 0..32 {
                    qs[g * 32 + j] = (q_i[g * 64 + j] & 0x0F) | ((q_i[g * 64 + 32 + j] & 0x0F) << 4);
                }
            }
        } else {
            let (qh, qs) = out_raw[16..176].split_at_mut(32);
            qh.fill(0);
            for g in 0..4 {
                let s0 = 2 * g;
                let s1 = 2 * g + 1;
                for j in 0..32 {
                    let a = q_i[g * 64 + j];
                    let b = q_i[g * 64 + 32 + j];
                    qs[g * 32 + j] = (a & 0x0F) | ((b & 0x0F) << 4);
                    qh[j] |= ((a >> 4) & 1) << s0;
                    qh[j] |= ((b >> 4) & 1) << s1;
                }
            }
        }
    }
}

fn pack_q6k_q3k_block(
    w: &[f32],
    imp: &[f32],
    q_lo: i32,
    q_hi: i32,
    sc_max: i32,
    refine_iters: usize,
    out_raw: &mut [u8],
    out_deq: &mut [f32],
) {
    let mut s_sb = [0.0f32; 16];
    for sb in 0..16 {
        let ws = &w[sb * 16..(sb + 1) * 16];
        let is = &imp[sb * 16..(sb + 1) * 16];
        let mut best_abs = -1.0f32;
        let mut x_max = 0.0f32;
        for &v in ws {
            if v.abs() > best_abs {
                best_abs = v.abs();
                x_max = v;
            }
        }
        let mut s = x_max / (q_lo as f32);
        for _ in 0..2 {
            let inv_s = safe_inv(s);
            let mut num = 0.0f64;
            let mut den = 0.0f64;
            for j in 0..16 {
                let q = (ws[j] * inv_s).round_ties_even().clamp(q_lo as f32, q_hi as f32) as f64;
                let iw = is[j].max(1e-12) as f64;
                num += iw * (ws[j] as f64) * q;
                den += iw * q * q;
            }
            if den > 1e-30 {
                s = (num / den) as f32;
            }
        }
        s_sb[sb] = s;
    }
    let max_s = s_sb.iter().map(|x| x.abs()).fold(0.0f32, f32::max);
    let mut d_h = f32_to_f16_safe(max_s / (sc_max as f32));
    let mut d = f16_to_f32(d_h);
    let mut s_i = [0i32; 16];
    let mut q_i = [0i32; 256];
    for sb in 0..16 {
        s_i[sb] = if d > 0.0 {
            (s_sb[sb] / d).round_ties_even().clamp(-(sc_max + 1) as f32, sc_max as f32) as i32
        } else {
            0
        };
        let dl = d * (s_i[sb] as f32);
        let inv_dl = safe_inv(dl);
        for j in 0..16 {
            let idx = sb * 16 + j;
            q_i[idx] = (w[idx] * inv_dl).round_ties_even().clamp(q_lo as f32, q_hi as f32) as i32;
        }
    }

    for _ in 0..refine_iters {
        let (mut cur_err, mut suu, mut sux) = (0.0f64, 0.0f64, 0.0f64);
        for sb in 0..16 {
            let sf = s_i[sb] as f64;
            let dl = (d as f64) * sf;
            for j in 0..16 {
                let idx = sb * 16 + j;
                let iw = imp[idx].max(1e-12) as f64;
                let wv = w[idx] as f64;
                let u = sf * (q_i[idx] as f64);
                let diff = wv - dl * (q_i[idx] as f64);
                cur_err += iw * diff * diff;
                suu += iw * u * u;
                sux += iw * u * wv;
            }
        }
        let dc_h = f32_to_f16_safe(if suu > 1e-24 { (sux / suu) as f32 } else { d });
        let dc = f16_to_f32(dc_h);
        let mut q_cand = [0i32; 256];
        let mut cand_err = 0.0f64;
        for sb in 0..16 {
            let dl = dc * (s_i[sb] as f32);
            let inv_dl = safe_inv(dl);
            for j in 0..16 {
                let idx = sb * 16 + j;
                let qv = (w[idx] * inv_dl).round_ties_even().clamp(q_lo as f32, q_hi as f32) as i32;
                q_cand[idx] = qv;
                let diff = (w[idx] as f64) - ((dl as f64) * (qv as f64));
                cand_err += (imp[idx].max(1e-12) as f64) * diff * diff;
            }
        }
        if cand_err < cur_err {
            d_h = dc_h;
            d = dc;
            q_i = q_cand;
        }
        for sb in 0..16 {
            let mut num = 0.0f64;
            let mut den = 0.0f64;
            let mut best_e = 0.0f64;
            let dl0 = d * (s_i[sb] as f32);
            for j in 0..16 {
                let idx = sb * 16 + j;
                let iw = imp[idx].max(1e-12) as f64;
                let qf = q_i[idx] as f64;
                num += iw * (w[idx] as f64) * qf;
                den += iw * qf * qf;
                let diff = (w[idx] as f64) - (dl0 as f64) * qf;
                best_e += iw * diff * diff;
            }
            if den > 1e-30 && d.abs() > 1e-30 {
                let sc_f = ((num / den) / (d as f64)).floor().clamp(-(sc_max + 1) as f64, sc_max as f64) as i32;
                for ds in 0..=1 {
                    let st = (sc_f + ds).clamp(-(sc_max + 1), sc_max);
                    let dl = d * (st as f32);
                    let inv_dl = safe_inv(dl);
                    let mut e = 0.0f64;
                    let mut qt = [0i32; 16];
                    for j in 0..16 {
                        let idx = sb * 16 + j;
                        let qv = (w[idx] * inv_dl).round_ties_even().clamp(q_lo as f32, q_hi as f32) as i32;
                        qt[j] = qv;
                        let diff = (w[idx] as f64) - (dl as f64) * (qv as f64);
                        e += (imp[idx].max(1e-12) as f64) * diff * diff;
                    }
                    if e < best_e {
                        best_e = e;
                        s_i[sb] = st;
                        q_i[sb * 16..(sb + 1) * 16].copy_from_slice(&qt);
                    }
                }
            }
        }
    }

    for sb in 0..16 {
        let dl = d * (s_i[sb] as f32);
        for j in 0..16 {
            let idx = sb * 16 + j;
            out_deq[idx] = dl * (q_i[idx] as f32);
        }
    }
    if !out_raw.is_empty() && q_lo == -32 {
        let (ql, rest) = out_raw.split_at_mut(128);
        let (qh, rest2) = rest.split_at_mut(64);
        let (sc_b, d_b) = rest2.split_at_mut(16);
        for half in 0..2 {
            let ob = half * 128;
            for j in 0..32 {
                let u0 = (q_i[ob + j] + 32).clamp(0, 63) as u8;
                let u1 = (q_i[ob + 32 + j] + 32).clamp(0, 63) as u8;
                let u2 = (q_i[ob + 64 + j] + 32).clamp(0, 63) as u8;
                let u3 = (q_i[ob + 96 + j] + 32).clamp(0, 63) as u8;
                ql[half * 64 + j] = (u0 & 0x0F) | ((u2 & 0x0F) << 4);
                ql[half * 64 + 32 + j] = (u1 & 0x0F) | ((u3 & 0x0F) << 4);
                qh[half * 32 + j] = ((u0 >> 4) & 3) | (((u1 >> 4) & 3) << 2) | (((u2 >> 4) & 3) << 4) | (((u3 >> 4) & 3) << 6);
            }
        }
        for sb in 0..16 {
            sc_b[sb] = (s_i[sb] as i8) as u8;
        }
        write_f16_le(d_b, d_h);
    }
}

fn pack_iq4xs_block(w: &[f32], imp: &[f32], refine_iters: usize, out_raw: &mut [u8], out_deq: &mut [f32]) {
    let mut s_sb = [0.0f32; 8];
    for sb in 0..8 {
        let ws = &w[sb * 32..(sb + 1) * 32];
        let is = &imp[sb * 32..(sb + 1) * 32];
        let amax = ws.iter().map(|v| v.abs()).fold(0.0f32, f32::max).max(1e-30);
        let mut best_err = f64::INFINITY;
        let mut best_s = 0.0f32;
        for &sgn in &[1.0f32, -1.0] {
            let mut s0 = (sgn * amax) / 127.0;
            for _ in 0..2 {
                let inv = safe_inv(s0);
                let mut num = 0.0f64;
                let mut den = 0.0f64;
                for j in 0..32 {
                    let q = IQ4_NL_KVALUES[bucketize_15(ws[j] * inv, &IQ4_NL_MIDS)] as f64;
                    let iw = is[j].max(1e-12) as f64;
                    num += iw * (ws[j] as f64) * q;
                    den += iw * q * q;
                }
                if den > 1e-30 { s0 = (num / den) as f32; }
            }
            let inv = safe_inv(s0);
            let mut err = 0.0f64;
            for j in 0..32 {
                let q = IQ4_NL_KVALUES[bucketize_15(ws[j] * inv, &IQ4_NL_MIDS)] as f64;
                let diff = (ws[j] as f64) - (s0 as f64) * q;
                err += (is[j].max(1e-12) as f64) * diff * diff;
            }
            if err < best_err {
                best_err = err;
                best_s = s0;
            }
        }
        s_sb[sb] = best_s;
    }
    let max_s = s_sb.iter().map(|x| x.abs()).fold(0.0f32, f32::max);
    let mut d_h = f32_to_f16_safe(max_s / 31.0);
    let mut d = f16_to_f32(d_h);
    let mut ls = [0i32; 8];
    let mut idx = [0u8; 256];
    for sb in 0..8 {
        ls[sb] = if d > 0.0 { (s_sb[sb] / d).round_ties_even().clamp(-32.0, 31.0) as i32 } else { 0 };
        let inv = safe_inv(d * (ls[sb] as f32));
        for j in 0..32 {
            idx[sb * 32 + j] = bucketize_15(w[sb * 32 + j] * inv, &IQ4_NL_MIDS) as u8;
        }
    }
    for _ in 0..refine_iters {
        let (mut cur_err, mut suu, mut sux) = (0.0f64, 0.0f64, 0.0f64);
        for sb in 0..8 {
            let lsf = ls[sb] as f64;
            let dl = (d as f64) * lsf;
            for j in 0..32 {
                let k = sb * 32 + j;
                let iw = imp[k].max(1e-12) as f64;
                let q = IQ4_NL_KVALUES[idx[k] as usize] as f64;
                let u = lsf * q;
                let diff = (w[k] as f64) - dl * q;
                cur_err += iw * diff * diff;
                suu += iw * u * u;
                sux += iw * u * (w[k] as f64);
            }
        }
        let dc_h = f32_to_f16_safe(if suu > 1e-24 { (sux / suu).max(0.0) as f32 } else { d });
        let dc = f16_to_f32(dc_h);
        let mut idx_c = [0u8; 256];
        let mut cand_err = 0.0f64;
        for sb in 0..8 {
            let dl = dc * (ls[sb] as f32);
            let inv = safe_inv(dl);
            for j in 0..32 {
                let k = sb * 32 + j;
                let id = bucketize_15(w[k] * inv, &IQ4_NL_MIDS);
                idx_c[k] = id as u8;
                let diff = (w[k] as f64) - (dl as f64) * (IQ4_NL_KVALUES[id] as f64);
                cand_err += (imp[k].max(1e-12) as f64) * diff * diff;
            }
        }
        if cand_err < cur_err {
            d_h = dc_h;
            d = dc;
            idx = idx_c;
        }
        for sb in 0..8 {
            let mut num = 0.0f64;
            let mut den = 0.0f64;
            let mut best_e = 0.0f64;
            let dl0 = d * (ls[sb] as f32);
            for j in 0..32 {
                let k = sb * 32 + j;
                let iw = imp[k].max(1e-12) as f64;
                let q = IQ4_NL_KVALUES[idx[k] as usize] as f64;
                num += iw * (w[k] as f64) * q;
                den += iw * q * q;
                let diff = (w[k] as f64) - (dl0 as f64) * q;
                best_e += iw * diff * diff;
            }
            if den > 1e-30 && d > 0.0 {
                let sc_f = ((num / den) / (d as f64)).floor().clamp(-32.0, 31.0) as i32;
                let cands = [sc_f, (sc_f + 1).clamp(-32, 31), (-ls[sb]).clamp(-32, 31)];
                for &cand in &cands {
                    let dl = d * (cand as f32);
                    let inv = safe_inv(dl);
                    let mut e = 0.0f64;
                    let mut it = [0u8; 32];
                    for j in 0..32 {
                        let k = sb * 32 + j;
                        let id = bucketize_15(w[k] * inv, &IQ4_NL_MIDS);
                        it[j] = id as u8;
                        let diff = (w[k] as f64) - (dl as f64) * (IQ4_NL_KVALUES[id] as f64);
                        e += (imp[k].max(1e-12) as f64) * diff * diff;
                    }
                    if e < best_e {
                        best_e = e;
                        ls[sb] = cand;
                        idx[sb * 32..(sb + 1) * 32].copy_from_slice(&it);
                    }
                }
            }
        }
    }
    for sb in 0..8 {
        let dl = d * (ls[sb] as f32);
        for j in 0..32 {
            let k = sb * 32 + j;
            out_deq[k] = dl * IQ4_NL_KVALUES[idx[k] as usize];
        }
    }
    if !out_raw.is_empty() {
        write_f16_le(&mut out_raw[0..2], d_h);
        let mut sh = 0u16;
        for sb in 0..8 {
            let lu = (ls[sb] + 32).clamp(0, 63) as u16;
            sh |= ((lu >> 4) & 3) << (2 * sb);
        }
        let sh_le = sh.to_le_bytes();
        out_raw[2] = sh_le[0];
        out_raw[3] = sh_le[1];
        for p in 0..4 {
            let l0 = (ls[2 * p] + 32).clamp(0, 63) as u8;
            let l1 = (ls[2 * p + 1] + 32).clamp(0, 63) as u8;
            out_raw[4 + p] = (l0 & 0x0F) | ((l1 & 0x0F) << 4);
        }
        for sb in 0..8 {
            for j in 0..16 {
                out_raw[8 + sb * 16 + j] = (idx[sb * 32 + j] & 0x0F) | ((idx[sb * 32 + 16 + j] & 0x0F) << 4);
            }
        }
    }
}

fn pack_32_block(qt: GgmlQtype, w: &[f32], imp: &[f32], refine_iters: usize, out_raw: &mut [u8], out_deq: &mut [f32]) {
    match qt {
        GgmlQtype::Q8_0 => {
            let amax = w.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
            let d_h = f32_to_f16_safe(amax / 127.0);
            let d = f16_to_f32(d_h);
            let inv = safe_inv(d);
            if !out_raw.is_empty() {
                write_f16_le(&mut out_raw[0..2], d_h);
            }
            for j in 0..32 {
                let q = if d > 0.0 { (w[j] * inv).round_ties_even().clamp(-127.0, 127.0) as i8 } else { 0 };
                out_deq[j] = d * (q as f32);
                if !out_raw.is_empty() {
                    out_raw[2 + j] = q as u8;
                }
            }
        }
        GgmlQtype::Q4_0 => {
            let amax = w.iter().map(|v| v.abs()).fold(0.0f32, f32::max).max(1e-30);
            let iters = refine_iters.max(2);
            let mut best_err = f64::INFINITY;
            let mut best_dh = 0u16;
            let mut best_qi = [8u8; 32];
            for &clip in &[0.82f32, 0.88, 0.93, 0.97, 1.00] {
                for &sgn in &[1.0f32, -1.0] {
                    let mut d = (sgn * clip * amax) / 8.0;
                    for _ in 0..iters {
                        let inv = safe_inv(d);
                        let mut num = 0.0f64;
                        let mut den = 0.0f64;
                        for j in 0..32 {
                            let qi = (w[j] * inv + 8.5).trunc().clamp(0.0, 15.0);
                            let qf = (qi - 8.0) as f64;
                            let iw = imp[j].max(1e-12) as f64;
                            num += iw * (w[j] as f64) * qf;
                            den += iw * qf * qf;
                        }
                        if den > 1e-30 { d = (num / den) as f32; }
                    }
                    let dh = f32_to_f16_safe(d);
                    let df = f16_to_f32(dh);
                    let inv = safe_inv(df);
                    let mut err = 0.0f64;
                    let mut cur_qi = [8u8; 32];
                    for j in 0..32 {
                        let qi = if df.abs() > 1e-30 { (w[j] * inv + 8.5).trunc().clamp(0.0, 15.0) as u8 } else { 8 };
                        cur_qi[j] = qi;
                        let diff = (w[j] as f64) - (df as f64) * ((qi as i32 - 8) as f64);
                        err += (imp[j].max(1e-12) as f64) * diff * diff;
                    }
                    if err < best_err {
                        best_err = err;
                        best_dh = dh;
                        best_qi = cur_qi;
                    }
                }
            }
            let df = f16_to_f32(best_dh);
            for j in 0..32 {
                out_deq[j] = df * ((best_qi[j] as i32 - 8) as f32);
            }
            if !out_raw.is_empty() {
                write_f16_le(&mut out_raw[0..2], best_dh);
                for j in 0..16 {
                    out_raw[2 + j] = (best_qi[j] & 0x0F) | ((best_qi[16 + j] & 0x0F) << 4);
                }
            }
        }
        GgmlQtype::Mxfp4 => {
            let amax = w.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
            let e0 = if amax > 0.0 {
                (amax.max(1e-30).log2().floor() - 2.0 + 127.0).clamp(0.0, 254.0) as i32
            } else {
                0
            };
            let mut best_err = f64::INFINITY;
            let mut best_e = 0u8;
            let mut best_codes = [0u8; 32];
            let mut best_deq = [0.0f32; 32];
            for &de in &[0i32, -1, -2, 1] {
                let ec = if amax > 0.0 { (e0 + de).clamp(0, 254) as u8 } else { 0 };
                let dc = e8m0_to_f32_half(ec);
                let inv = safe_inv(dc);
                let mut err = 0.0f64;
                let mut codes = [0u8; 32];
                let mut deq = [0.0f32; 32];
                for j in 0..32 {
                    let bidx = bucketize_14(w[j] * inv, &MXFP4_MIDS);
                    let wq = dc * MXFP4_SORTED_VALS[bidx];
                    deq[j] = wq;
                    codes[j] = MXFP4_SORTED_CODES[bidx];
                    let diff = (w[j] as f64) - (wq as f64);
                    err += (imp[j].max(1e-12) as f64) * diff * diff;
                }
                if err < best_err {
                    best_err = err;
                    best_e = ec;
                    best_codes = codes;
                    best_deq = deq;
                }
            }
            out_deq.copy_from_slice(&best_deq);
            if !out_raw.is_empty() {
                out_raw[0] = best_e;
                for j in 0..16 {
                    out_raw[1 + j] = (best_codes[j] & 0x0F) | ((best_codes[16 + j] & 0x0F) << 4);
                }
            }
        }
        GgmlQtype::Iq4Nl => {
            let amax = w.iter().map(|v| v.abs()).fold(0.0f32, f32::max).max(1e-30);
            let iters = refine_iters.max(2);
            let mut best_err = f64::INFINITY;
            let mut best_dh = 0u16;
            let mut best_idx = [0u8; 32];
            for &clip in &[0.82f32, 0.88, 0.93, 0.97, 1.00] {
                for &sgn in &[1.0f32, -1.0] {
                    let mut d = (sgn * clip * amax) / 127.0;
                    for _ in 0..iters {
                        let inv = safe_inv(d);
                        let mut num = 0.0f64;
                        let mut den = 0.0f64;
                        for j in 0..32 {
                            let q = IQ4_NL_KVALUES[bucketize_15(w[j] * inv, &IQ4_NL_MIDS)] as f64;
                            let iw = imp[j].max(1e-12) as f64;
                            num += iw * (w[j] as f64) * q;
                            den += iw * q * q;
                        }
                        if den > 1e-30 { d = (num / den) as f32; }
                    }
                    let dh = f32_to_f16_safe(d);
                    let df = f16_to_f32(dh);
                    let inv = safe_inv(df);
                    let mut err = 0.0f64;
                    let mut cur_idx = [0u8; 32];
                    for j in 0..32 {
                        let id = bucketize_15(w[j] * inv, &IQ4_NL_MIDS);
                        cur_idx[j] = id as u8;
                        let diff = (w[j] as f64) - (df as f64) * (IQ4_NL_KVALUES[id] as f64);
                        err += (imp[j].max(1e-12) as f64) * diff * diff;
                    }
                    if err < best_err {
                        best_err = err;
                        best_dh = dh;
                        best_idx = cur_idx;
                    }
                }
            }
            let df = f16_to_f32(best_dh);
            for j in 0..32 {
                out_deq[j] = df * IQ4_NL_KVALUES[best_idx[j] as usize];
            }
            if !out_raw.is_empty() {
                write_f16_le(&mut out_raw[0..2], best_dh);
                for j in 0..16 {
                    out_raw[2 + j] = (best_idx[j] & 0x0F) | ((best_idx[16 + j] & 0x0F) << 4);
                }
            }
        }
        _ => unreachable!(),
    }
}

fn quant_single_block(qt: GgmlQtype, w: &[f32], imp: &[f32], refine_iters: usize, out_raw: &mut [u8], out_deq: &mut [f32]) {
    match qt {
        GgmlQtype::Q8_0 | GgmlQtype::Q4_0 | GgmlQtype::Mxfp4 | GgmlQtype::Iq4Nl => {
            pack_32_block(qt, w, imp, refine_iters, out_raw, out_deq)
        }
        GgmlQtype::Q4K => pack_qkx2_block(w, imp, 15, refine_iters, out_raw, out_deq),
        GgmlQtype::Q5K => pack_qkx2_block(w, imp, 31, refine_iters, out_raw, out_deq),
        GgmlQtype::Q6K => pack_q6k_q3k_block(w, imp, -32, 31, 127, refine_iters, out_raw, out_deq),
        GgmlQtype::Q3K => pack_q6k_q3k_block(w, imp, -4, 3, 31, 0, &mut [], out_deq),
        GgmlQtype::Iq4Xs => pack_iq4xs_block(w, imp, refine_iters, out_raw, out_deq),
    }
}

/// Multi-threaded GGML dequantizer matching `llama.cpp` bit-for-bit.
pub fn ggml_dequant_f32_impl(qt: GgmlQtype, raw: &[u8], rows: usize, cols: usize, out: &mut [f32]) -> Result<(), i32> {
    let bs = qt.block_size();
    let ts = qt.type_size();
    if rows == 0 || cols == 0 {
        return Ok(());
    }
    if cols % bs != 0 {
        return Err(-2);
    }
    let nb = cols / bs;
    let total_blocks = rows * nb;
    if raw.len() < total_blocks * ts || out.len() < rows * cols {
        return Err(-3);
    }
    if total_blocks < 256 {
        for b in 0..total_blocks {
            dequant_block(qt, &raw[b * ts..(b + 1) * ts], &mut out[b * bs..(b + 1) * bs]);
        }
        return Ok(());
    }
    let nt = num_threads().min(total_blocks / 64).max(1);
    let bpt = (total_blocks + nt - 1) / nt;
    std::thread::scope(|s| {
        let mut hs = Vec::with_capacity(nt);
        for (rc, oc) in raw[..total_blocks * ts].chunks(bpt * ts).zip(out[..rows * cols].chunks_mut(bpt * bs)) {
            let cnt = rc.len() / ts;
            hs.push(s.spawn(move || {
                for b in 0..cnt {
                    dequant_block(qt, &rc[b * ts..(b + 1) * ts], &mut oc[b * bs..(b + 1) * bs]);
                }
            }));
        }
        for h in hs { h.join().unwrap(); }
    });
    Ok(())
}

/// Multi-threaded GGML block quantizer/simulator returning `(abs_err, rel_err)`.
/// Supports optional clip-grid search (`clip_grid`) and optional raw/deq outputs.
pub fn ggml_quant_f32_impl(
    qt: GgmlQtype,
    w: &[f32],
    imp: Option<&[f32]>,
    rows: usize,
    cols: usize,
    refine_iters: usize,
    clip_grid: &[f32],
    mut out_raw: Option<&mut [u8]>,
    mut out_deq: Option<&mut [f32]>,
) -> Result<(f64, f64), i32> {
    let bs = qt.block_size();
    let ts = qt.type_size();
    if rows == 0 || cols == 0 {
        return Ok((0.0, 0.0));
    }
    if cols % bs != 0 {
        return Err(-2);
    }
    let nb = cols / bs;
    let row_raw_bytes = nb * ts;
    let ones;
    let imp_col: &[f32] = match imp {
        Some(v) if v.len() >= cols => &v[..cols],
        None => {
            ones = vec![1.0f32; cols];
            &ones
        }
        _ => return Err(-3),
    };
    let clips_default = [1.0f32];
    let clips = if clip_grid.is_empty() { &clips_default[..] } else { clip_grid };

    let process_range = |r_start: usize, r_end: usize, raw_ptr: usize, deq_ptr: usize| -> (f64, f64) {
        let need_raw = raw_ptr != 0;
        let need_deq = deq_ptr != 0;
        let multi_clip = clips.len() > 1;
        let mut best_raw = if need_raw && multi_clip { vec![0u8; row_raw_bytes] } else { Vec::new() };
        let mut best_deq = if need_deq && multi_clip { vec![0.0f32; cols] } else { Vec::new() };
        let mut cur_raw = if need_raw && multi_clip { vec![0u8; row_raw_bytes] } else { Vec::new() };
        let mut cur_deq = vec![0.0f32; cols];
        let mut w_blk = [0.0f32; 256];
        let mut le = 0.0f64;
        let mut lr = 0.0f64;

        for r in r_start..r_end {
            let wr = &w[r * cols..(r + 1) * cols];
            let mut ref_sum = 0.0f64;
            for c in 0..cols {
                let iw = imp_col[c].max(1e-12) as f64;
                let v = wr[c] as f64;
                ref_sum += iw * v * v;
            }
            let raw_r = if need_raw {
                Some(unsafe {
                    std::slice::from_raw_parts_mut((raw_ptr as *mut u8).add(r * row_raw_bytes), row_raw_bytes)
                })
            } else {
                None
            };
            let deq_r = if need_deq {
                Some(unsafe {
                    std::slice::from_raw_parts_mut((deq_ptr as *mut f32).add(r * cols), cols)
                })
            } else {
                None
            };

            if !multi_clip {
                let mut err_sum = 0.0f64;
                let mut raw_opt = raw_r;
                let mut deq_opt = deq_r;
                for b in 0..nb {
                    let c0 = b * bs;
                    let raw_sl: &mut [u8] = match raw_opt.as_deref_mut() {
                        Some(rr) => &mut rr[b * ts..(b + 1) * ts],
                        None => &mut [],
                    };
                    let deq_sl: &mut [f32] = match deq_opt.as_deref_mut() {
                        Some(dr) => &mut dr[c0..c0 + bs],
                        None => &mut cur_deq[c0..c0 + bs],
                    };
                    quant_single_block(qt, &wr[c0..c0 + bs], &imp_col[c0..c0 + bs], refine_iters, raw_sl, deq_sl);
                    for j in 0..bs {
                        let diff = (wr[c0 + j] as f64) - (deq_sl[j] as f64);
                        err_sum += (imp_col[c0 + j].max(1e-12) as f64) * diff * diff;
                    }
                }
                le += err_sum;
                lr += ref_sum;
                continue;
            }

            let mut row_max = 0.0f32;
            for &v in wr {
                let av = v.abs();
                if av > row_max { row_max = av; }
            }
            row_max = row_max.max(1e-12);
            let mut best_err = f64::INFINITY;
            for &clip in clips {
                let lim = clip * row_max;
                let do_clip = clip < 0.9999;
                let mut err_sum = 0.0f64;
                for b in 0..nb {
                    let c0 = b * bs;
                    for j in 0..bs {
                        let v = wr[c0 + j];
                        w_blk[j] = if do_clip { v.clamp(-lim, lim) } else { v };
                    }
                    let raw_sl: &mut [u8] = if need_raw {
                        &mut cur_raw[b * ts..(b + 1) * ts]
                    } else {
                        &mut []
                    };
                    quant_single_block(qt, &w_blk[..bs], &imp_col[c0..c0 + bs], refine_iters, raw_sl, &mut cur_deq[c0..c0 + bs]);
                    for j in 0..bs {
                        let diff = (wr[c0 + j] as f64) - (cur_deq[c0 + j] as f64);
                        err_sum += (imp_col[c0 + j].max(1e-12) as f64) * diff * diff;
                    }
                }
                if err_sum < best_err {
                    best_err = err_sum;
                    if need_raw { best_raw.copy_from_slice(&cur_raw); }
                    if need_deq { best_deq.copy_from_slice(&cur_deq); }
                }
            }
            if let Some(rr) = raw_r {
                rr.copy_from_slice(&best_raw);
            }
            if let Some(dr) = deq_r {
                dr.copy_from_slice(&best_deq);
            }
            le += best_err;
            lr += ref_sum;
        }
        (le, lr)
    };

    let raw_ptr = out_raw.as_deref_mut().map(|s| s.as_mut_ptr() as usize).unwrap_or(0);
    let deq_ptr = out_deq.as_deref_mut().map(|s| s.as_mut_ptr() as usize).unwrap_or(0);
    let (tot_err, tot_ref) = if rows < 8 || rows * cols < 32_768 {
        process_range(0, rows, raw_ptr, deq_ptr)
    } else {
        let nt = num_threads().min(rows);
        let rpt = (rows + nt - 1) / nt;
        std::thread::scope(|sc| {
            let mut hs = Vec::with_capacity(nt);
            let mut r0 = 0usize;
            while r0 < rows {
                let r1 = (r0 + rpt).min(rows);
                let rs = r0;
                r0 = r1;
                hs.push(sc.spawn(move || process_range(rs, r1, raw_ptr, deq_ptr)));
            }
            hs.into_iter().map(|h| h.join().unwrap()).fold((0.0f64, 0.0f64), |a, b| (a.0 + b.0, a.1 + b.1))
        })
    };

    Ok((tot_err, tot_err / (tot_ref + 1e-30)))
}
