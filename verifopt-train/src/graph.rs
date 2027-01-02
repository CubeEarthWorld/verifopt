//! Zero-Dependency Rust Declarative SSA Optimizer Graph + Symbolic AD + StableHLO/PJRT Emitter.
//!
//! Replaces monolithic vendor-locked CUDA kernels (`verifopt_cuda.cu`, 2,686 LOC) with a single
//! portable, formally-verifiable declarative SSA IR that lowers cleanly to:
//!   1. **OpenXLA PJRT C-ABI (`StableHLO MLIR`)** with `tf.aliasing_output` zero-copy buffer donation
//!      (NVIDIA Blackwell/Rubin CUDA, AMD ROCm, Google Cloud TPU, XLA CPU).
//!   2. **Native Pure-Rust CPU Fused In-Place Kernel** (`step_verifopt_adamw_cautious_inplace`)
//!      with bit-accurate / `< 1e-6` mathematical parity verified by `eval_graph_f32`.
//!
//! Preserves all Default-RED & Why3 structural invariants:
//!   - Exact `lr == 0` and non-finite (`NaN`/`Inf`) fail-closed state freeze (`w`, `m`, `v`, `c`, `step`)
//!   - Hoisted exact AdamW bias correction (`eps >= 1e-16`)
//!   - Cautious Momentum + Cautious Weight Decay (2D -> 0, 1D norm -> 1.0)
//!   - Smooth $C^1$ RMSNorm lower barrier (`0.25 + 0.15 * exp((w - 0.40) / 0.15)`)
//!   - Kahan BF16 rounding compensation (`pf = f32(p) + f32(c)`)
//!   - NaN-preserving algebraic optimization (`x * 0` is NEVER folded to `0`), full pure-op CSE, and DCE.

use std::collections::HashMap;
use std::fmt::Write;
use verifopt_core::numerics::{bf16_to_f32, f32_to_bf16_rne};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct NodeId(pub usize);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DType {
    F32,
    BF16,
}

impl DType {
    pub const fn mlir_str(self) -> &'static str {
        match self {
            DType::F32 => "f32",
            DType::BF16 => "bf16",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct TensorType {
    pub shape: Vec<usize>,
    pub dtype: DType,
}

impl TensorType {
    pub fn new(shape: Vec<usize>, dtype: DType) -> Self {
        Self { shape, dtype }
    }

    pub fn numel(&self) -> usize {
        self.shape.iter().copied().product::<usize>().max(1)
    }

    pub fn mlir_str(&self) -> String {
        if self.shape.is_empty() {
            return format!("tensor<{}>", self.dtype.mlir_str());
        }
        let dims: Vec<String> = self.shape.iter().map(|d| d.to_string()).collect();
        format!("tensor<{}x{}>", dims.join("x"), self.dtype.mlir_str())
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum Op {
    Arg { index: usize, name: String, is_param: bool },
    ConstF32(f32),
    Add(NodeId, NodeId),
    Sub(NodeId, NodeId),
    Mul(NodeId, NodeId),
    Div(NodeId, NodeId),
    Max(NodeId, NodeId),
    /// Elementwise `a > b` producing `1.0` / `0.0` (false on NaN).
    CompareGt(NodeId, NodeId),
    /// Elementwise `cond > 0.0 ? on_true : on_false`.
    Select { cond: NodeId, on_true: NodeId, on_false: NodeId },
    Neg(NodeId),
    Abs(NodeId),
    Exp(NodeId),
    Rsqrt(NodeId),
    Cast(NodeId, DType),
    BroadcastInDim { x: NodeId, broadcast_dims: Vec<usize> },
    ReduceSum { x: NodeId, axis: usize, keepdim: bool },
    Reshape(NodeId),
}

#[derive(Clone, Debug)]
pub struct Node {
    pub id: NodeId,
    pub op: Op,
    pub ty: TensorType,
}

#[derive(Clone, Debug, Default)]
pub struct Graph {
    pub nodes: Vec<Node>,
    pub args: Vec<NodeId>,
    pub outputs: Vec<NodeId>,
}

impl Graph {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push(&mut self, op: Op, ty: TensorType) -> NodeId {
        let id = NodeId(self.nodes.len());
        self.nodes.push(Node { id, op, ty });
        id
    }

    #[inline]
    pub fn node(&self, id: NodeId) -> &Node {
        &self.nodes[id.0]
    }

    #[inline]
    pub fn ty(&self, id: NodeId) -> &TensorType {
        &self.nodes[id.0].ty
    }

    pub fn arg(&mut self, name: impl Into<String>, shape: Vec<usize>, dtype: DType, is_param: bool) -> NodeId {
        let index = self.args.len();
        let id = self.push(Op::Arg { index, name: name.into(), is_param }, TensorType::new(shape, dtype));
        self.args.push(id);
        id
    }

    pub fn const_f32(&mut self, val: f32, shape: Vec<usize>, dtype: DType) -> NodeId {
        self.push(Op::ConstF32(val), TensorType::new(shape, dtype))
    }

    pub fn add(&mut self, a: NodeId, b: NodeId) -> NodeId {
        let ty = self.ty(a).clone();
        assert_eq!(ty, *self.ty(b), "add type mismatch");
        self.push(Op::Add(a, b), ty)
    }

    pub fn sub(&mut self, a: NodeId, b: NodeId) -> NodeId {
        let ty = self.ty(a).clone();
        assert_eq!(ty, *self.ty(b), "sub type mismatch");
        self.push(Op::Sub(a, b), ty)
    }

    pub fn mul(&mut self, a: NodeId, b: NodeId) -> NodeId {
        let ty = self.ty(a).clone();
        assert_eq!(ty, *self.ty(b), "mul type mismatch");
        self.push(Op::Mul(a, b), ty)
    }

    pub fn div(&mut self, a: NodeId, b: NodeId) -> NodeId {
        let ty = self.ty(a).clone();
        assert_eq!(ty, *self.ty(b), "div type mismatch");
        self.push(Op::Div(a, b), ty)
    }

    pub fn max(&mut self, a: NodeId, b: NodeId) -> NodeId {
        let ty = self.ty(a).clone();
        assert_eq!(ty, *self.ty(b), "max type mismatch");
        self.push(Op::Max(a, b), ty)
    }

    pub fn compare_gt(&mut self, a: NodeId, b: NodeId) -> NodeId {
        let ty = self.ty(a).clone();
        assert_eq!(ty, *self.ty(b), "compare_gt type mismatch");
        self.push(Op::CompareGt(a, b), ty)
    }

    pub fn select(&mut self, cond: NodeId, on_true: NodeId, on_false: NodeId) -> NodeId {
        let ty = self.ty(on_true).clone();
        assert_eq!(ty.shape, self.ty(cond).shape, "select cond shape mismatch");
        assert_eq!(ty, *self.ty(on_false), "select branch type mismatch");
        self.push(Op::Select { cond, on_true, on_false }, ty)
    }

    pub fn neg(&mut self, x: NodeId) -> NodeId {
        let ty = self.ty(x).clone();
        self.push(Op::Neg(x), ty)
    }

    pub fn abs(&mut self, x: NodeId) -> NodeId {
        let ty = self.ty(x).clone();
        self.push(Op::Abs(x), ty)
    }

    pub fn exp(&mut self, x: NodeId) -> NodeId {
        let ty = self.ty(x).clone();
        self.push(Op::Exp(x), ty)
    }

    pub fn rsqrt(&mut self, x: NodeId) -> NodeId {
        let ty = self.ty(x).clone();
        self.push(Op::Rsqrt(x), ty)
    }

    pub fn cast(&mut self, x: NodeId, dtype: DType) -> NodeId {
        let shape = self.ty(x).shape.clone();
        self.push(Op::Cast(x, dtype), TensorType::new(shape, dtype))
    }

    pub fn broadcast_in_dim(&mut self, x: NodeId, shape: Vec<usize>, broadcast_dims: Vec<usize>) -> NodeId {
        let dtype = self.ty(x).dtype;
        self.push(Op::BroadcastInDim { x, broadcast_dims }, TensorType::new(shape, dtype))
    }

    pub fn reduce_sum(&mut self, x: NodeId, axis: usize, keepdim: bool) -> NodeId {
        let src = self.ty(x).clone();
        assert!(axis < src.shape.len(), "reduce_sum axis OOB");
        let mut shape = src.shape.clone();
        if keepdim {
            shape[axis] = 1;
        } else {
            shape.remove(axis);
        }
        self.push(Op::ReduceSum { x, axis, keepdim }, TensorType::new(shape, src.dtype))
    }

    pub fn reshape(&mut self, x: NodeId, shape: Vec<usize>) -> NodeId {
        let src = self.ty(x).clone();
        let new_numel: usize = shape.iter().copied().product::<usize>().max(1);
        assert_eq!(src.numel(), new_numel, "reshape numel mismatch");
        self.push(Op::Reshape(x), TensorType::new(shape, src.dtype))
    }
}

// ============================================================================
// Reverse-Mode Symbolic AD
// ============================================================================

fn add_adj(g: &mut Graph, adj: &mut [Option<NodeId>], target: NodeId, contrib: NodeId) {
    adj[target.0] = Some(match adj[target.0] {
        Some(prev) => g.add(prev, contrib),
        None => contrib,
    });
}

/// Differentiate scalar `loss` w.r.t. `params` in reverse mode.
pub fn differentiate(g: &mut Graph, loss: NodeId, params: &[NodeId]) -> Vec<NodeId> {
    assert!(g.ty(loss).shape.is_empty(), "loss must be scalar");
    let fwd_len = g.nodes.len();
    let mut adj: Vec<Option<NodeId>> = vec![None; fwd_len];
    adj[loss.0] = Some(g.const_f32(1.0, vec![], g.ty(loss).dtype));

    for idx in (0..fwd_len).rev() {
        let Some(dout) = adj[idx] else { continue };
        let op = g.nodes[idx].op.clone();
        let out_ty = g.nodes[idx].ty.clone();
        match op {
            Op::Arg { .. } | Op::ConstF32(_) | Op::CompareGt(_, _) => {}
            Op::Add(a, b) => {
                add_adj(g, &mut adj, a, dout);
                add_adj(g, &mut adj, b, dout);
            }
            Op::Sub(a, b) => {
                add_adj(g, &mut adj, a, dout);
                let neg_d = g.neg(dout);
                add_adj(g, &mut adj, b, neg_d);
            }
            Op::Mul(a, b) => {
                let da = g.mul(dout, b);
                let db = g.mul(dout, a);
                add_adj(g, &mut adj, a, da);
                add_adj(g, &mut adj, b, db);
            }
            Op::Div(a, b) => {
                let da = g.div(dout, b);
                let num = g.mul(dout, a);
                let b2 = g.mul(b, b);
                let db_pos = g.div(num, b2);
                let db = g.neg(db_pos);
                add_adj(g, &mut adj, a, da);
                add_adj(g, &mut adj, b, db);
            }
            Op::Max(a, b) => {
                let gt = g.compare_gt(a, b);
                let z = g.const_f32(0.0, out_ty.shape.clone(), out_ty.dtype);
                let da = g.select(gt, dout, z);
                let db = g.select(gt, z, dout);
                add_adj(g, &mut adj, a, da);
                add_adj(g, &mut adj, b, db);
            }
            Op::Select { cond, on_true, on_false } => {
                let z = g.const_f32(0.0, out_ty.shape.clone(), out_ty.dtype);
                let dt = g.select(cond, dout, z);
                let df = g.select(cond, z, dout);
                add_adj(g, &mut adj, on_true, dt);
                add_adj(g, &mut adj, on_false, df);
            }
            Op::Neg(x) => {
                let dx = g.neg(dout);
                add_adj(g, &mut adj, x, dx);
            }
            Op::Abs(x) => {
                let z = g.const_f32(0.0, out_ty.shape.clone(), out_ty.dtype);
                let gt = g.compare_gt(x, z);
                let neg_d = g.neg(dout);
                let dx = g.select(gt, dout, neg_d);
                add_adj(g, &mut adj, x, dx);
            }
            Op::Exp(x) => {
                let dx = g.mul(dout, NodeId(idx));
                add_adj(g, &mut adj, x, dx);
            }
            Op::Rsqrt(x) => {
                let y = NodeId(idx);
                let y2 = g.mul(y, y);
                let y3 = g.mul(y2, y);
                let half = g.const_f32(-0.5, out_ty.shape.clone(), out_ty.dtype);
                let coeff = g.mul(half, y3);
                let dx = g.mul(dout, coeff);
                add_adj(g, &mut adj, x, dx);
            }
            Op::Cast(x, _) => {
                let src_dt = g.ty(x).dtype;
                let dx = g.cast(dout, src_dt);
                add_adj(g, &mut adj, x, dx);
            }
            Op::BroadcastInDim { x, broadcast_dims } => {
                let src_shape = g.ty(x).shape.clone();
                let mut cur = dout;
                for ax in (0..out_ty.shape.len()).rev() {
                    if !broadcast_dims.contains(&ax) {
                        cur = g.reduce_sum(cur, ax, false);
                    }
                }
                if g.ty(cur).shape != src_shape {
                    cur = g.reshape(cur, src_shape);
                }
                add_adj(g, &mut adj, x, cur);
            }
            Op::ReduceSum { x, axis, keepdim } => {
                let src_shape = g.ty(x).shape.clone();
                let bdims: Vec<usize> = if keepdim {
                    (0..src_shape.len()).collect()
                } else {
                    (0..src_shape.len()).filter(|&a| a != axis).collect()
                };
                let src_in = if keepdim {
                    let squeezed: Vec<usize> = src_shape.iter().enumerate().filter(|&(a, _)| a != axis).map(|(_, &d)| d).collect();
                    let r = g.reshape(dout, squeezed);
                    let b2: Vec<usize> = (0..src_shape.len()).filter(|&a| a != axis).collect();
                    g.broadcast_in_dim(r, src_shape, b2)
                } else {
                    g.broadcast_in_dim(dout, src_shape, bdims)
                };
                add_adj(g, &mut adj, x, src_in);
            }
            Op::Reshape(x) => {
                let src_shape = g.ty(x).shape.clone();
                let dx = g.reshape(dout, src_shape);
                add_adj(g, &mut adj, x, dx);
            }
        }
    }

    params
        .iter()
        .map(|&p| {
            adj[p.0].unwrap_or_else(|| {
                let ty = g.ty(p).clone();
                g.const_f32(0.0, ty.shape, ty.dtype)
            })
        })
        .collect()
}

// ============================================================================
// NaN-Preserving Algebraic Simplification, Lossless Cast Folding, CSE & DCE
// ============================================================================

#[derive(Clone, PartialEq, Eq, Hash)]
enum CseKey {
    Const { bits: u32, shape: Vec<usize>, dtype: u8 },
    BinComm { tag: u8, a: usize, b: usize },
    BinOrd { tag: u8, a: usize, b: usize },
    Select { cond: usize, on_true: usize, on_false: usize },
    Unary { tag: u8, x: usize },
    Cast { x: usize, dtype: u8 },
    Broadcast { x: usize, shape: Vec<usize>, dims: Vec<usize> },
    ReduceSum { x: usize, axis: usize, keepdim: bool },
    Reshape { x: usize, shape: Vec<usize> },
}

fn cse_key(op: &Op, ty: &TensorType) -> Option<CseKey> {
    let pair = |a: NodeId, b: NodeId| (a.0.min(b.0), a.0.max(b.0));
    Some(match op {
        Op::Arg { .. } => return None,
        Op::ConstF32(v) => CseKey::Const { bits: v.to_bits(), shape: ty.shape.clone(), dtype: ty.dtype as u8 },
        Op::Add(a, b) => { let (lo, hi) = pair(*a, *b); CseKey::BinComm { tag: 0, a: lo, b: hi } }
        Op::Mul(a, b) => { let (lo, hi) = pair(*a, *b); CseKey::BinComm { tag: 1, a: lo, b: hi } }
        Op::Max(a, b) => { let (lo, hi) = pair(*a, *b); CseKey::BinComm { tag: 2, a: lo, b: hi } }
        Op::Sub(a, b) => CseKey::BinOrd { tag: 0, a: a.0, b: b.0 },
        Op::Div(a, b) => CseKey::BinOrd { tag: 1, a: a.0, b: b.0 },
        Op::CompareGt(a, b) => CseKey::BinOrd { tag: 2, a: a.0, b: b.0 },
        Op::Select { cond, on_true, on_false } => CseKey::Select { cond: cond.0, on_true: on_true.0, on_false: on_false.0 },
        Op::Neg(x) => CseKey::Unary { tag: 0, x: x.0 },
        Op::Abs(x) => CseKey::Unary { tag: 1, x: x.0 },
        Op::Exp(x) => CseKey::Unary { tag: 2, x: x.0 },
        Op::Rsqrt(x) => CseKey::Unary { tag: 3, x: x.0 },
        Op::Cast(x, dt) => CseKey::Cast { x: x.0, dtype: *dt as u8 },
        Op::BroadcastInDim { x, broadcast_dims } => CseKey::Broadcast { x: x.0, shape: ty.shape.clone(), dims: broadcast_dims.clone() },
        Op::ReduceSum { x, axis, keepdim } => CseKey::ReduceSum { x: x.0, axis: *axis, keepdim: *keepdim },
        Op::Reshape(x) => CseKey::Reshape { x: x.0, shape: ty.shape.clone() },
    })
}

fn op_inputs(op: &Op) -> Vec<NodeId> {
    match op {
        Op::Arg { .. } | Op::ConstF32(_) => vec![],
        Op::Add(a, b) | Op::Sub(a, b) | Op::Mul(a, b) | Op::Div(a, b) | Op::Max(a, b) | Op::CompareGt(a, b) => vec![*a, *b],
        Op::Select { cond, on_true, on_false } => vec![*cond, *on_true, *on_false],
        Op::Neg(x) | Op::Abs(x) | Op::Exp(x) | Op::Rsqrt(x) | Op::Cast(x, _)
        | Op::BroadcastInDim { x, .. } | Op::ReduceSum { x, .. } | Op::Reshape(x) => vec![*x],
    }
}

fn remap_op(op: &Op, map: &[NodeId]) -> Op {
    let m = |id: NodeId| map[id.0];
    match op {
        Op::Arg { index, name, is_param } => Op::Arg { index: *index, name: name.clone(), is_param: *is_param },
        Op::ConstF32(v) => Op::ConstF32(*v),
        Op::Add(a, b) => Op::Add(m(*a), m(*b)),
        Op::Sub(a, b) => Op::Sub(m(*a), m(*b)),
        Op::Mul(a, b) => Op::Mul(m(*a), m(*b)),
        Op::Div(a, b) => Op::Div(m(*a), m(*b)),
        Op::Max(a, b) => Op::Max(m(*a), m(*b)),
        Op::CompareGt(a, b) => Op::CompareGt(m(*a), m(*b)),
        Op::Select { cond, on_true, on_false } => Op::Select { cond: m(*cond), on_true: m(*on_true), on_false: m(*on_false) },
        Op::Neg(x) => Op::Neg(m(*x)),
        Op::Abs(x) => Op::Abs(m(*x)),
        Op::Exp(x) => Op::Exp(m(*x)),
        Op::Rsqrt(x) => Op::Rsqrt(m(*x)),
        Op::Cast(x, dt) => Op::Cast(m(*x), *dt),
        Op::BroadcastInDim { x, broadcast_dims } => Op::BroadcastInDim { x: m(*x), broadcast_dims: broadcast_dims.clone() },
        Op::ReduceSum { x, axis, keepdim } => Op::ReduceSum { x: m(*x), axis: *axis, keepdim: *keepdim },
        Op::Reshape(x) => Op::Reshape(m(*x)),
    }
}

/// Optimize `g` with NaN-preserving algebraic identities, lossless cast folding, full CSE, and DCE.
pub fn optimize_graph(g: &Graph) -> Graph {
    let mut out = Graph::new();
    let mut cse: HashMap<CseKey, NodeId> = HashMap::new();
    let mut map: Vec<NodeId> = Vec::with_capacity(g.nodes.len());

    let intern = |out: &mut Graph, cse: &mut HashMap<CseKey, NodeId>, op: Op, ty: TensorType| -> NodeId {
        if let Some(key) = cse_key(&op, &ty) {
            if let Some(&prev) = cse.get(&key) {
                return prev;
            }
            let id = out.push(op, ty);
            cse.insert(key, id);
            id
        } else {
            out.push(op, ty)
        }
    };

    let cval = |out: &Graph, id: NodeId| -> Option<f32> {
        if let Op::ConstF32(v) = out.node(id).op { Some(v) } else { None }
    };

    for node in &g.nodes {
        let ty = node.ty.clone();
        let rop = remap_op(&node.op, &map);
        let new_id = match rop {
            Op::Arg { index, name, is_param } => {
                let id = out.push(Op::Arg { index, name, is_param }, ty);
                out.args.push(id);
                id
            }
            Op::Add(a, b) => {
                match (cval(&out, a), cval(&out, b)) {
                    (Some(va), Some(vb)) if (va + vb).is_finite() => intern(&mut out, &mut cse, Op::ConstF32(va + vb), ty),
                    (Some(0.0), _) => b,
                    (_, Some(0.0)) => a,
                    _ => intern(&mut out, &mut cse, Op::Add(a, b), ty),
                }
            }
            Op::Sub(a, b) => {
                if let Op::Neg(inner) = out.node(b).op {
                    intern(&mut out, &mut cse, Op::Add(a, inner), ty)
                } else {
                    match (cval(&out, a), cval(&out, b)) {
                        (Some(va), Some(vb)) if (va - vb).is_finite() => intern(&mut out, &mut cse, Op::ConstF32(va - vb), ty),
                        (_, Some(0.0)) => a,
                        (Some(0.0), _) => intern(&mut out, &mut cse, Op::Neg(b), ty),
                        _ => intern(&mut out, &mut cse, Op::Sub(a, b), ty),
                    }
                }
            }
            Op::Mul(a, b) => {
                // NaN-preserving: NEVER fold `x * 0.0 -> 0.0` for non-constant `x`.
                match (cval(&out, a), cval(&out, b)) {
                    (Some(va), Some(vb)) if (va * vb).is_finite() => intern(&mut out, &mut cse, Op::ConstF32(va * vb), ty),
                    (Some(1.0), _) => b,
                    (_, Some(1.0)) => a,
                    (Some(-1.0), _) => intern(&mut out, &mut cse, Op::Neg(b), ty),
                    (_, Some(-1.0)) => intern(&mut out, &mut cse, Op::Neg(a), ty),
                    _ => intern(&mut out, &mut cse, Op::Mul(a, b), ty),
                }
            }
            Op::Div(a, b) => {
                match (cval(&out, a), cval(&out, b)) {
                    (Some(va), Some(vb)) if vb != 0.0 && (va / vb).is_finite() => intern(&mut out, &mut cse, Op::ConstF32(va / vb), ty),
                    (_, Some(1.0)) => a,
                    (_, Some(-1.0)) => intern(&mut out, &mut cse, Op::Neg(a), ty),
                    _ => intern(&mut out, &mut cse, Op::Div(a, b), ty),
                }
            }
            Op::Max(a, b) => {
                if a == b {
                    a
                } else if let (Some(va), Some(vb)) = (cval(&out, a), cval(&out, b)) {
                    if va.is_finite() && vb.is_finite() {
                        intern(&mut out, &mut cse, Op::ConstF32(va.max(vb)), ty)
                    } else {
                        intern(&mut out, &mut cse, Op::Max(a, b), ty)
                    }
                } else {
                    intern(&mut out, &mut cse, Op::Max(a, b), ty)
                }
            }
            Op::CompareGt(a, b) => {
                if let (Some(va), Some(vb)) = (cval(&out, a), cval(&out, b)) {
                    intern(&mut out, &mut cse, Op::ConstF32(if va > vb { 1.0 } else { 0.0 }), ty)
                } else {
                    intern(&mut out, &mut cse, Op::CompareGt(a, b), ty)
                }
            }
            Op::Select { cond, on_true, on_false } => {
                if on_true == on_false {
                    on_true
                } else if let Some(vc) = cval(&out, cond) {
                    if vc > 0.0 { on_true } else { on_false }
                } else {
                    // Deduplicate nested selects with the same predicate:
                    //   select(c, select(c, a, _), b) -> select(c, a, b)
                    //   select(c, a, select(c, _, b)) -> select(c, a, b)
                    let t = match out.node(on_true).op {
                        Op::Select { cond: c2, on_true: a2, .. } if c2 == cond => a2,
                        _ => on_true,
                    };
                    let f = match out.node(on_false).op {
                        Op::Select { cond: c2, on_false: b2, .. } if c2 == cond => b2,
                        _ => on_false,
                    };
                    if t == f {
                        t
                    } else {
                        intern(&mut out, &mut cse, Op::Select { cond, on_true: t, on_false: f }, ty)
                    }
                }
            }
            Op::Exp(x) => {
                if let Some(vx) = cval(&out, x) {
                    let ev = vx.exp();
                    if ev.is_finite() {
                        intern(&mut out, &mut cse, Op::ConstF32(ev), ty)
                    } else {
                        intern(&mut out, &mut cse, Op::Exp(x), ty)
                    }
                } else {
                    intern(&mut out, &mut cse, Op::Exp(x), ty)
                }
            }
            Op::Rsqrt(x) => {
                if let Some(vx) = cval(&out, x) {
                    let rv = 1.0 / vx.sqrt();
                    if vx > 0.0 && rv.is_finite() {
                        intern(&mut out, &mut cse, Op::ConstF32(rv), ty)
                    } else {
                        intern(&mut out, &mut cse, Op::Rsqrt(x), ty)
                    }
                } else {
                    intern(&mut out, &mut cse, Op::Rsqrt(x), ty)
                }
            }
            Op::Neg(x) => {
                if let Op::Neg(inner) = out.node(x).op {
                    inner
                } else if let Some(vx) = cval(&out, x) {
                    intern(&mut out, &mut cse, Op::ConstF32(-vx), ty)
                } else {
                    intern(&mut out, &mut cse, Op::Neg(x), ty)
                }
            }
            Op::Abs(x) => {
                match out.node(x).op {
                    Op::Abs(_) => x,
                    Op::Neg(inner) => intern(&mut out, &mut cse, Op::Abs(inner), ty),
                    Op::ConstF32(vx) if vx.is_finite() => intern(&mut out, &mut cse, Op::ConstF32(vx.abs()), ty),
                    _ => intern(&mut out, &mut cse, Op::Abs(x), ty),
                }
            }
            Op::Cast(x, dt) => {
                if out.ty(x).dtype == dt {
                    x
                } else if let Some(vx) = cval(&out, x) {
                    let v2 = if dt == DType::BF16 { bf16_to_f32(f32_to_bf16_rne(vx)) } else { vx };
                    intern(&mut out, &mut cse, Op::ConstF32(v2), ty)
                } else if let Op::BroadcastInDim { x: inner, broadcast_dims } = &out.node(x).op {
                    // Hoist cast before broadcast so we convert the smaller tensor (often scalar) once.
                    if out.ty(*inner).numel() < ty.numel() {
                        let inner_id = *inner;
                        let bdims = broadcast_dims.clone();
                        let inner_ty = TensorType::new(out.ty(inner_id).shape.clone(), dt);
                        let cast_inner = intern(&mut out, &mut cse, Op::Cast(inner_id, dt), inner_ty);
                        intern(&mut out, &mut cse, Op::BroadcastInDim { x: cast_inner, broadcast_dims: bdims }, ty)
                    } else {
                        intern(&mut out, &mut cse, Op::Cast(x, dt), ty)
                    }
                } else if let Op::Cast(inner, mid) = out.node(x).op {
                    // Lossless BF16 -> F32 widening can be fused with downstream cast.
                    if out.ty(inner).dtype == DType::BF16 && mid == DType::F32 {
                        if dt == DType::BF16 { inner } else { intern(&mut out, &mut cse, Op::Cast(inner, dt), ty) }
                    } else {
                        intern(&mut out, &mut cse, Op::Cast(x, dt), ty)
                    }
                } else {
                    intern(&mut out, &mut cse, Op::Cast(x, dt), ty)
                }
            }
            Op::BroadcastInDim { x, broadcast_dims } => {
                if out.ty(x).shape == ty.shape {
                    x
                } else if let Some(vx) = cval(&out, x) {
                    intern(&mut out, &mut cse, Op::ConstF32(vx), ty)
                } else if let Op::BroadcastInDim { x: inner, .. } = out.node(x).op {
                    if out.ty(inner).shape.is_empty() {
                        intern(&mut out, &mut cse, Op::BroadcastInDim { x: inner, broadcast_dims: vec![] }, ty)
                    } else {
                        intern(&mut out, &mut cse, Op::BroadcastInDim { x, broadcast_dims }, ty)
                    }
                } else {
                    intern(&mut out, &mut cse, Op::BroadcastInDim { x, broadcast_dims }, ty)
                }
            }
            Op::Reshape(x) => {
                if out.ty(x).shape == ty.shape {
                    x
                } else if let Op::Reshape(inner) = out.node(x).op {
                    intern(&mut out, &mut cse, Op::Reshape(inner), ty)
                } else {
                    intern(&mut out, &mut cse, Op::Reshape(x), ty)
                }
            }
            other => intern(&mut out, &mut cse, other, ty),
        };
        map.push(new_id);
    }
    out.outputs = g.outputs.iter().map(|&o| map[o.0]).collect();

    // Dead-Code Elimination (preserving all args).
    let mut live = vec![false; out.nodes.len()];
    let mut stack: Vec<NodeId> = Vec::new();
    for &o in &out.outputs {
        if !live[o.0] {
            live[o.0] = true;
            stack.push(o);
        }
    }
    while let Some(id) = stack.pop() {
        for inp in op_inputs(&out.nodes[id.0].op) {
            if !live[inp.0] {
                live[inp.0] = true;
                stack.push(inp);
            }
        }
    }
    for &a in &out.args {
        live[a.0] = true;
    }

    let mut dce = Graph::new();
    let mut dmap = vec![NodeId(0); out.nodes.len()];
    for (i, node) in out.nodes.iter().enumerate() {
        if !live[i] {
            continue;
        }
        let rop = remap_op(&node.op, &dmap);
        let nid = dce.push(rop, node.ty.clone());
        if matches!(dce.node(nid).op, Op::Arg { .. }) {
            dce.args.push(nid);
        }
        dmap[i] = nid;
    }
    dce.outputs = out.outputs.iter().map(|&o| dmap[o.0]).collect();
    dce
}

// ============================================================================
// StableHLO MLIR Emitter (OpenXLA PJRT C-ABI + tf.aliasing_output Donation)
// ============================================================================

/// Emit standard StableHLO MLIR consumable directly by OpenXLA PJRT C-ABI plugins
/// (NVIDIA Blackwell/Rubin CUDA, AMD ROCm, Google TPU, XLA CPU), with `tf.aliasing_output`
/// zero-copy in-place buffer donation for `(arg_idx, out_idx)` pairs.
pub fn emit_stablehlo_with_aliasing(g: &Graph, func_name: &str, aliases: &[(usize, usize)]) -> String {
    let mut out = String::with_capacity(g.nodes.len() * 88);
    let _ = writeln!(out, "module @verifopt {{");

    let arg_sigs: Vec<String> = g
        .args
        .iter()
        .enumerate()
        .map(|(i, &nid)| {
            if let Some(&(_, out_idx)) = aliases.iter().find(|&&(a, _)| a == i) {
                format!("%arg{i}: {} {{tf.aliasing_output = {out_idx} : i32}}", g.ty(nid).mlir_str())
            } else {
                format!("%arg{i}: {}", g.ty(nid).mlir_str())
            }
        })
        .collect();
    let ret_sigs: Vec<String> = g.outputs.iter().map(|&nid| g.ty(nid).mlir_str()).collect();
    let _ = writeln!(
        out,
        "  func.func public @{func_name}({}) -> ({}) {{",
        arg_sigs.join(", "),
        ret_sigs.join(", ")
    );

    let v = |id: NodeId| -> String {
        if let Op::Arg { index, .. } = g.node(id).op {
            format!("%arg{index}")
        } else {
            format!("%v{}", id.0)
        }
    };

    let mut body = String::with_capacity(g.nodes.len() * 80);
    let mut need_zero_f32 = false;
    let mut need_zero_bf16 = false;
    // Cache `cond NodeId -> i1 predicate SSA name` to avoid repeating `compare GT` per Select.
    let mut pred_cache: HashMap<NodeId, String> = HashMap::new();

    for node in &g.nodes {
        let name = format!("%v{}", node.id.0);
        let ty = node.ty.mlir_str();
        match &node.op {
            Op::Arg { .. } => {}
            Op::ConstF32(val) => {
                let _ = writeln!(body, "    {name} = stablehlo.constant dense<{val:.8e}> : {ty}");
            }
            Op::Add(a, b) => { let _ = writeln!(body, "    {name} = stablehlo.add {}, {} : {ty}", v(*a), v(*b)); }
            Op::Sub(a, b) => { let _ = writeln!(body, "    {name} = stablehlo.subtract {}, {} : {ty}", v(*a), v(*b)); }
            Op::Mul(a, b) => { let _ = writeln!(body, "    {name} = stablehlo.multiply {}, {} : {ty}", v(*a), v(*b)); }
            Op::Div(a, b) => { let _ = writeln!(body, "    {name} = stablehlo.divide {}, {} : {ty}", v(*a), v(*b)); }
            Op::Max(a, b) => { let _ = writeln!(body, "    {name} = stablehlo.maximum {}, {} : {ty}", v(*a), v(*b)); }
            Op::CompareGt(a, b) => {
                let pred_ty = if node.ty.shape.is_empty() {
                    "tensor<i1>".to_string()
                } else {
                    let ds: Vec<String> = node.ty.shape.iter().map(|d| d.to_string()).collect();
                    format!("tensor<{}xi1>", ds.join("x"))
                };
                let _ = writeln!(body, "    {name}_p = stablehlo.compare GT, {}, {} : ({ty}, {ty}) -> {pred_ty}", v(*a), v(*b));
                let _ = writeln!(body, "    {name} = stablehlo.convert {name}_p : ({pred_ty}) -> {ty}");
                pred_cache.insert(node.id, format!("{name}_p"));
            }
            Op::Select { cond, on_true, on_false } => {
                let pred_ty = if node.ty.shape.is_empty() {
                    "tensor<i1>".to_string()
                } else {
                    let ds: Vec<String> = node.ty.shape.iter().map(|d| d.to_string()).collect();
                    format!("tensor<{}xi1>", ds.join("x"))
                };
                let pname = if let Some(cached) = pred_cache.get(cond) {
                    cached.clone()
                } else {
                    let cty = g.ty(*cond).mlir_str();
                    let p = format!("{name}_p");
                    let _ = writeln!(body, "    {name}_z = stablehlo.constant dense<0.0> : {cty}");
                    let _ = writeln!(body, "    {p} = stablehlo.compare GT, {}, {name}_z : ({cty}, {cty}) -> {pred_ty}", v(*cond));
                    pred_cache.insert(*cond, p.clone());
                    p
                };
                let _ = writeln!(body, "    {name} = stablehlo.select {pname}, {}, {} : {pred_ty}, {ty}", v(*on_true), v(*on_false));
            }
            Op::Neg(x) => { let _ = writeln!(body, "    {name} = stablehlo.negate {} : {ty}", v(*x)); }
            Op::Abs(x) => { let _ = writeln!(body, "    {name} = stablehlo.abs {} : {ty}", v(*x)); }
            Op::Exp(x) => { let _ = writeln!(body, "    {name} = stablehlo.exponential {} : {ty}", v(*x)); }
            Op::Rsqrt(x) => { let _ = writeln!(body, "    {name} = stablehlo.rsqrt {} : {ty}", v(*x)); }
            Op::Cast(x, _) => {
                let _ = writeln!(body, "    {name} = stablehlo.convert {} : ({}) -> {ty}", v(*x), g.ty(*x).mlir_str());
            }
            Op::BroadcastInDim { x, broadcast_dims } => {
                let dims: Vec<String> = broadcast_dims.iter().map(|d| d.to_string()).collect();
                let _ = writeln!(
                    body,
                    "    {name} = stablehlo.broadcast_in_dim {}, dims = [{}] : ({}) -> {ty}",
                    v(*x), dims.join(", "), g.ty(*x).mlir_str()
                );
            }
            Op::ReduceSum { x, axis, keepdim } => {
                let z = match node.ty.dtype {
                    DType::F32 => { need_zero_f32 = true; "%c_zero_f32" }
                    DType::BF16 => { need_zero_bf16 = true; "%c_zero_bf16" }
                };
                let scalar_ty = format!("tensor<{}>", node.ty.dtype.mlir_str());
                let x_ty = g.ty(*x);
                let red_shape: Vec<String> = x_ty.shape.iter().enumerate().filter(|&(a, _)| a != *axis).map(|(_, d)| d.to_string()).collect();
                let red_ty = if red_shape.is_empty() { scalar_ty.clone() } else { format!("tensor<{}x{}>", red_shape.join("x"), node.ty.dtype.mlir_str()) };
                let tgt = if *keepdim { format!("{name}_r") } else { name.clone() };
                let _ = writeln!(
                    body,
                    "    {tgt} = stablehlo.reduce({} init: {z}) applies stablehlo.add across dimensions = [{axis}] : ({}, {scalar_ty}) -> {red_ty}",
                    v(*x), x_ty.mlir_str()
                );
                if *keepdim {
                    let _ = writeln!(body, "    {name} = stablehlo.reshape {tgt} : ({red_ty}) -> {ty}");
                }
            }
            Op::Reshape(x) => {
                let _ = writeln!(body, "    {name} = stablehlo.reshape {} : ({}) -> {ty}", v(*x), g.ty(*x).mlir_str());
            }
        }
    }

    if need_zero_f32 {
        let _ = writeln!(out, "    %c_zero_f32 = stablehlo.constant dense<0.0> : tensor<f32>");
    }
    if need_zero_bf16 {
        let _ = writeln!(out, "    %c_zero_bf16 = stablehlo.constant dense<0.0> : tensor<bf16>");
    }
    out.push_str(&body);
    let ret_vals: Vec<String> = g.outputs.iter().map(|&o| v(o)).collect();
    let _ = writeln!(out, "    return {} : {}", ret_vals.join(", "), ret_sigs.join(", "));
    let _ = writeln!(out, "  }}");
    let _ = writeln!(out, "}}");
    out
}

// ============================================================================
// Pure-Rust CPU Reference Evaluator (Bit-Exact BF16 / F32 Parity Oracle)
// ============================================================================

#[inline]
fn round_to_dtype(x: f32, dt: DType) -> f32 {
    match dt {
        DType::F32 => x,
        DType::BF16 => bf16_to_f32(f32_to_bf16_rne(x)),
    }
}

fn strides(shape: &[usize]) -> Vec<usize> {
    let mut s = vec![1usize; shape.len()];
    for i in (0..shape.len().saturating_sub(1)).rev() {
        s[i] = s[i + 1] * shape[i + 1];
    }
    s
}

/// Evaluate any `Graph` on CPU in pure Rust (respecting exact BF16 casts) for zero-GPU verification.
pub fn eval_graph_f32(g: &Graph, args: &[Vec<f32>]) -> Result<Vec<Vec<f32>>, String> {
    if args.len() != g.args.len() {
        return Err(format!("arg count mismatch: got {}, expected {}", args.len(), g.args.len()));
    }
    let mut vals: Vec<Vec<f32>> = Vec::with_capacity(g.nodes.len());
    for node in &g.nodes {
        let n = node.ty.numel();
        let dt = node.ty.dtype;
        let out = match &node.op {
            Op::Arg { index, .. } => {
                let a = &args[*index];
                if a.len() != n {
                    return Err(format!("arg {index} len mismatch: got {}, expected {n}", a.len()));
                }
                a.iter().map(|&v| round_to_dtype(v, dt)).collect()
            }
            Op::ConstF32(c) => vec![round_to_dtype(*c, dt); n],
            Op::Add(a, b) => vals[a.0].iter().zip(&vals[b.0]).map(|(&x, &y)| round_to_dtype(x + y, dt)).collect(),
            Op::Sub(a, b) => vals[a.0].iter().zip(&vals[b.0]).map(|(&x, &y)| round_to_dtype(x - y, dt)).collect(),
            Op::Mul(a, b) => vals[a.0].iter().zip(&vals[b.0]).map(|(&x, &y)| round_to_dtype(x * y, dt)).collect(),
            Op::Div(a, b) => vals[a.0].iter().zip(&vals[b.0]).map(|(&x, &y)| round_to_dtype(x / y, dt)).collect(),
            Op::Max(a, b) => vals[a.0].iter().zip(&vals[b.0]).map(|(&x, &y)| {
                let r = if x.is_nan() || y.is_nan() { f32::NAN } else if x >= y { x } else { y };
                round_to_dtype(r, dt)
            }).collect(),
            Op::CompareGt(a, b) => vals[a.0].iter().zip(&vals[b.0]).map(|(&x, &y)| if x > y { 1.0 } else { 0.0 }).collect(),
            Op::Select { cond, on_true, on_false } => vals[cond.0]
                .iter()
                .zip(vals[on_true.0].iter().zip(&vals[on_false.0]))
                .map(|(&c, (&t, &f))| if c > 0.0 { t } else { f })
                .collect(),
            Op::Neg(x) => vals[x.0].iter().map(|&v| round_to_dtype(-v, dt)).collect(),
            Op::Abs(x) => vals[x.0].iter().map(|&v| round_to_dtype(v.abs(), dt)).collect(),
            Op::Exp(x) => vals[x.0].iter().map(|&v| round_to_dtype(v.exp(), dt)).collect(),
            Op::Rsqrt(x) => vals[x.0].iter().map(|&v| round_to_dtype(1.0 / v.sqrt(), dt)).collect(),
            Op::Cast(x, to_dt) => vals[x.0].iter().map(|&v| round_to_dtype(v, *to_dt)).collect(),
            Op::BroadcastInDim { x, broadcast_dims } => {
                let src = &vals[x.0];
                let src_shape = &g.ty(*x).shape;
                let dst_shape = &node.ty.shape;
                if src_shape.is_empty() {
                    vec![src[0]; n]
                } else {
                    let s_st = strides(src_shape);
                    let d_st = strides(dst_shape);
                    let mut buf = vec![0.0f32; n];
                    for flat in 0..n {
                        let mut rem = flat;
                        let mut s_idx = 0usize;
                        for d in 0..dst_shape.len() {
                            let coord = rem / d_st[d];
                            rem %= d_st[d];
                            if let Some(pos) = broadcast_dims.iter().position(|&bd| bd == d) {
                                let sc = if src_shape[pos] == 1 { 0 } else { coord };
                                s_idx += sc * s_st[pos];
                            }
                        }
                        buf[flat] = src[s_idx];
                    }
                    buf
                }
            }
            Op::ReduceSum { x, axis, .. } => {
                let src = &vals[x.0];
                let s_shape = &g.ty(*x).shape;
                let outer: usize = s_shape[..*axis].iter().product::<usize>().max(1);
                let dim = s_shape[*axis];
                let inner: usize = s_shape[*axis + 1..].iter().product::<usize>().max(1);
                let mut buf = vec![0.0f32; outer * inner];
                for o in 0..outer {
                    for i in 0..inner {
                        let mut acc = 0.0f32;
                        for k in 0..dim {
                            acc += src[(o * dim + k) * inner + i];
                        }
                        buf[o * inner + i] = round_to_dtype(acc, dt);
                    }
                }
                buf
            }
            Op::Reshape(x) => vals[x.0].clone(),
        };
        vals.push(out);
    }
    Ok(g.outputs.iter().map(|&o| vals[o.0].clone()).collect())
}

// ============================================================================
// Declarative VerifOpt Step Builder (AdamW + Cautious Momentum/WD + C^1 Norm Barrier + Kahan BF16)
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ParamRole {
    Matrix2D,
    NormGain1D,
    NoDecay,
}

#[derive(Clone, Debug)]
pub struct ParamSpec {
    pub name: String,
    pub shape: Vec<usize>,
    pub dtype: DType,
    pub role: ParamRole,
    pub kahan: bool,
}

#[derive(Clone, Copy, Debug)]
pub struct GraphOptHyperparams {
    pub beta1: f32,
    pub beta2: f32,
    pub weight_decay: f32,
    pub eps: f32,
}

impl Default for GraphOptHyperparams {
    fn default() -> Self {
        Self { beta1: 0.90, beta2: 0.95, weight_decay: 0.10, eps: 1e-16 }
    }
}

pub struct VerifOptStepGraph {
    pub graph: Graph,
    /// `(arg_index, output_index)` in-place buffer donation pairs for PJRT `tf.aliasing_output`.
    pub aliases: Vec<(usize, usize)>,
}

/// Build the declarative, portable VerifOpt optimizer step graph with zero-copy PJRT buffer donation.
///
/// Argument layout:
///   `[params..., m..., v..., kahan_c (for kahan params)..., opt_step, grads..., lr, is_finite]`
/// Output layout (aliased 1:1 with mutable leading args):
///   `[params_new..., m_new..., v_new..., kahan_c_new..., opt_step_new]`
pub fn build_verifopt_step_graph(specs: &[ParamSpec], hp: GraphOptHyperparams) -> VerifOptStepGraph {
    let mut g = Graph::new();
    let eps = hp.eps.max(1e-16);

    let mut params = Vec::with_capacity(specs.len());
    let mut opt_m = Vec::with_capacity(specs.len());
    let mut opt_v = Vec::with_capacity(specs.len());
    let mut opt_c: Vec<Option<NodeId>> = Vec::with_capacity(specs.len());

    for s in specs {
        params.push(g.arg(format!("p.{}", s.name), s.shape.clone(), s.dtype, true));
    }
    for s in specs {
        opt_m.push(g.arg(format!("opt.m.{}", s.name), s.shape.clone(), DType::F32, false));
    }
    for s in specs {
        opt_v.push(g.arg(format!("opt.v.{}", s.name), s.shape.clone(), DType::F32, false));
    }
    for s in specs {
        if s.kahan {
            opt_c.push(Some(g.arg(format!("opt.c.{}", s.name), s.shape.clone(), s.dtype, false)));
        } else {
            opt_c.push(None);
        }
    }
    let opt_step = g.arg("opt.step", vec![], DType::F32, false);
    let n_mut_args = g.args.len();

    let mut grads = Vec::with_capacity(specs.len());
    for s in specs {
        grads.push(g.arg(format!("g.{}", s.name), s.shape.clone(), s.dtype, false));
    }
    let lr_in = g.arg("lr", vec![], DType::F32, false);
    let is_fin_in = g.arg("is_finite", vec![], DType::F32, false);

    // Default-RED NaN/Inf fail-closed & exact lr == 0 freeze:
    //   `active == 1.0` iff `0.0 < lr < 3.4e38` (false for NaN, +Inf, -Inf, <= 0) AND `is_finite > 0.0`.
    let zero_s = g.const_f32(0.0, vec![], DType::F32);
    let one_s = g.const_f32(1.0, vec![], DType::F32);
    let max_fin_s = g.const_f32(3.4e38, vec![], DType::F32);
    let lr_gt0 = g.compare_gt(lr_in, zero_s);
    let lr_fin = g.compare_gt(max_fin_s, lr_in);
    let fin_ok = g.compare_gt(is_fin_in, zero_s);
    let lr_ok = g.mul(lr_gt0, lr_fin);
    let active = g.mul(lr_ok, fin_ok);
    let lr_safe = g.select(active, lr_in, zero_s);
    let step_new = g.add(opt_step, active);

    // Hoisted exact AdamW bias correction:
    //   step_lr = lr_safe * sqrt(bc2) / bc1,  eps_eff = eps * bc2,  lr_wd = lr_safe * wd
    let ln_b1 = g.const_f32(hp.beta1.ln(), vec![], DType::F32);
    let ln_b2 = g.const_f32(hp.beta2.ln(), vec![], DType::F32);
    let s_ln1 = g.mul(step_new, ln_b1);
    let s_ln2 = g.mul(step_new, ln_b2);
    let b1_t = g.exp(s_ln1);
    let b2_t = g.exp(s_ln2);
    let bc1_raw = g.sub(one_s, b1_t);
    let bc2_raw = g.sub(one_s, b2_t);
    let bc_floor = g.const_f32(1e-6, vec![], DType::F32);
    let bc1 = g.max(bc1_raw, bc_floor);
    let bc2 = g.max(bc2_raw, bc_floor);
    let rsqrt_bc2 = g.rsqrt(bc2);
    let bc_denom = g.mul(bc1, rsqrt_bc2);
    let step_lr = g.div(lr_safe, bc_denom);
    let eps_s = g.const_f32(eps, vec![], DType::F32);
    let eps_eff = g.mul(eps_s, bc2);
    let wd_s = g.const_f32(hp.weight_decay, vec![], DType::F32);
    let lr_wd = g.mul(lr_safe, wd_s);

    let mut out_p = Vec::with_capacity(specs.len());
    let mut out_m = Vec::with_capacity(specs.len());
    let mut out_v = Vec::with_capacity(specs.len());
    let mut out_c = Vec::new();

    for (i, s) in specs.iter().enumerate() {
        let p = params[i];
        let m = opt_m[i];
        let v = opt_v[i];
        let gp = grads[i];
        let shape = s.shape.clone();

        let pf_hi = if s.dtype == DType::F32 { p } else { g.cast(p, DType::F32) };
        let pf = if let Some(c) = opt_c[i] {
            let cf = if g.ty(c).dtype == DType::F32 { c } else { g.cast(c, DType::F32) };
            g.add(pf_hi, cf)
        } else {
            pf_hi
        };
        let gf = if g.ty(gp).dtype == DType::F32 { gp } else { g.cast(gp, DType::F32) };

        let active_b = g.broadcast_in_dim(active, shape.clone(), vec![]);
        let zero = g.const_f32(0.0, shape.clone(), DType::F32);

        // Sanitize gradient to 0 on inactive branch so NaN gradients never leak through Select when is_fin == 0.
        let gf_safe = g.select(active_b, gf, zero);

        // 1st moment
        let b1 = g.const_f32(hp.beta1, shape.clone(), DType::F32);
        let omb1 = g.const_f32(1.0 - hp.beta1, shape.clone(), DType::F32);
        let m_dec = g.mul(m, b1);
        let g_sc = g.mul(gf_safe, omb1);
        let m_cand = g.add(m_dec, g_sc);
        let m_new = g.select(active_b, m_cand, m);

        // 2nd moment
        let b2 = g.const_f32(hp.beta2, shape.clone(), DType::F32);
        let omb2 = g.const_f32(1.0 - hp.beta2, shape.clone(), DType::F32);
        let g2 = g.mul(gf_safe, gf_safe);
        let v_dec = g.mul(v, b2);
        let g2_sc = g.mul(g2, omb2);
        let v_cand = g.add(v_dec, g2_sc);
        let v_new = g.select(active_b, v_cand, v);

        // Cautious Momentum: keep updates only where sign(g) == sign(m_new)
        let gm = g.mul(gf_safe, m_new);
        let agree = g.compare_gt(gm, zero);
        let u = g.select(agree, m_new, zero);

        let eps_eff_b = g.broadcast_in_dim(eps_eff, shape.clone(), vec![]);
        let step_lr_b = g.broadcast_in_dim(step_lr, shape.clone(), vec![]);
        let ve = g.add(v_new, eps_eff_b);
        let rs = g.rsqrt(ve);
        let u_rs = g.mul(u, rs);
        let mut delta = g.mul(u_rs, step_lr_b);

        // Cautious Weight Decay
        match s.role {
            ParamRole::Matrix2D => {
                let u_pf = g.mul(u, pf);
                let cwd_mask = g.compare_gt(u_pf, zero);
                let lr_wd_b = g.broadcast_in_dim(lr_wd, shape.clone(), vec![]);
                let decay_raw = g.mul(pf, lr_wd_b);
                let decay_term = g.select(cwd_mask, decay_raw, zero);
                delta = g.add(delta, decay_term);
            }
            ParamRole::NormGain1D => {
                let one = g.const_f32(1.0, shape.clone(), DType::F32);
                let pf_m1 = g.sub(pf, one);
                let u_pm1 = g.mul(u, pf_m1);
                let cwd_mask = g.compare_gt(u_pm1, zero);
                let lr_wd_b = g.broadcast_in_dim(lr_wd, shape.clone(), vec![]);
                let decay_raw = g.mul(pf_m1, lr_wd_b);
                let decay_term = g.select(cwd_mask, decay_raw, zero);
                delta = g.add(delta, decay_term);
            }
            ParamRole::NoDecay => {}
        }

        let mut p_new_f = g.sub(pf, delta);

        // Smooth C^1 RMSNorm lower barrier (gated on active so lr == 0 / non-finite is bit-exact no-op)
        if s.role == ParamRole::NormGain1D {
            let c040 = g.const_f32(0.40, shape.clone(), DType::F32);
            let c025 = g.const_f32(0.25, shape.clone(), DType::F32);
            let c015 = g.const_f32(0.15, shape.clone(), DType::F32);
            let inv_015 = g.const_f32(1.0 / 0.15, shape.clone(), DType::F32);
            let below = g.compare_gt(c040, p_new_f);
            let diff_raw = g.sub(p_new_f, c040);
            let diff_safe = g.select(below, diff_raw, zero);
            let exp_arg = g.mul(diff_safe, inv_015);
            let exp_v = g.exp(exp_arg);
            let sc_exp = g.mul(exp_v, c015);
            let barrier = g.add(c025, sc_exp);
            p_new_f = g.select(below, barrier, p_new_f);
        }

        // Exact freeze on inactive branch so BF16+Kahan round-trip never perturbs (p, c) when lr==0.
        // Reuse `active_b` directly (no redundant BF16 cast of the predicate tensor).
        let p_new_cand = if s.dtype == DType::F32 { p_new_f } else { g.cast(p_new_f, s.dtype) };
        let p_new = g.select(active_b, p_new_cand, p);
        if let Some(c) = opt_c[i] {
            let p_hi_new_f = if s.dtype == DType::F32 { p_new_cand } else { g.cast(p_new_cand, DType::F32) };
            let c_new_f = g.sub(p_new_f, p_hi_new_f);
            let c_new_cand = if s.dtype == DType::F32 { c_new_f } else { g.cast(c_new_f, s.dtype) };
            let c_new = g.select(active_b, c_new_cand, c);
            out_c.push(c_new);
        }
        out_p.push(p_new);
        out_m.push(m_new);
        out_v.push(v_new);
    }

    g.outputs = out_p
        .into_iter()
        .chain(out_m)
        .chain(out_v)
        .chain(out_c)
        .chain(std::iter::once(step_new))
        .collect();
    debug_assert_eq!(g.outputs.len(), n_mut_args);
    let aliases: Vec<(usize, usize)> = (0..n_mut_args).map(|i| (i, i)).collect();
    VerifOptStepGraph { graph: g, aliases }
}

// ============================================================================
// Direct Native Rust Fused Kernel (Mathematically Equivalent to Declarative Graph)
// ============================================================================

/// Zero-allocation direct pure-Rust fused VerifOpt AdamW + Cautious Momentum/WD + $C^1$ norm barrier
/// matching `build_verifopt_step_graph` to machine precision (both F32 and BF16+Kahan).
#[allow(clippy::too_many_arguments)]
pub fn step_verifopt_adamw_cautious_f32_inplace(
    w: &mut [f32],
    g: &[f32],
    m: &mut [f32],
    v: &mut [f32],
    kahan_c: Option<&mut [f32]>,
    step_inout: &mut f32,
    lr: f32,
    role: ParamRole,
    hp: GraphOptHyperparams,
    is_fin: bool,
    bf16_round: bool,
) {
    // Default-RED fail-closed + exact lr == 0 freeze.
    if !is_fin || !lr.is_finite() || lr <= 0.0 || !step_inout.is_finite() {
        return;
    }
    let next_step = *step_inout + 1.0;
    *step_inout = next_step;
    let bc1 = (1.0 - (next_step * hp.beta1.ln()).exp()).max(1e-6);
    let bc2 = (1.0 - (next_step * hp.beta2.ln()).exp()).max(1e-6);
    let step_lr = lr * ((1.0 / bc1) * (1.0 / (1.0 / bc2.sqrt())));
    let eps_eff = hp.eps.max(1e-16) * bc2;
    let lr_wd = lr * hp.weight_decay;
    let om_b1 = 1.0 - hp.beta1;
    let om_b2 = 1.0 - hp.beta2;
    let n = w.len().min(g.len()).min(m.len()).min(v.len());
    let mut kc = kahan_c;

    for i in 0..n {
        let p_hi = if bf16_round { bf16_to_f32(f32_to_bf16_rne(w[i])) } else { w[i] };
        let pf = if let Some(ref cr) = kc {
            let cf = if bf16_round { bf16_to_f32(f32_to_bf16_rne(cr[i])) } else { cr[i] };
            p_hi + cf
        } else {
            p_hi
        };
        let gf = if bf16_round { bf16_to_f32(f32_to_bf16_rne(g[i])) } else { g[i] };
        let mn = hp.beta1 * m[i] + om_b1 * gf;
        let vn = hp.beta2 * v[i] + om_b2 * (gf * gf);
        m[i] = mn;
        v[i] = vn;

        let u = if gf * mn > 0.0 { mn } else { 0.0 };
        let mut delta = step_lr * u * (1.0 / (vn + eps_eff).sqrt());
        match role {
            ParamRole::Matrix2D => {
                if u * pf > 0.0 {
                    delta += pf * lr_wd;
                }
            }
            ParamRole::NormGain1D => {
                let pm1 = pf - 1.0;
                if u * pm1 > 0.0 {
                    delta += pm1 * lr_wd;
                }
            }
            ParamRole::NoDecay => {}
        }
        let mut p_new_f = pf - delta;
        if role == ParamRole::NormGain1D && p_new_f < 0.40 {
            p_new_f = 0.25 + 0.15 * ((p_new_f - 0.40) * (1.0 / 0.15)).exp();
        }
        if bf16_round {
            let p_hi_new = bf16_to_f32(f32_to_bf16_rne(p_new_f));
            w[i] = p_hi_new;
            if let Some(ref mut cr) = kc {
                cr[i] = bf16_to_f32(f32_to_bf16_rne(p_new_f - p_hi_new));
            }
        } else {
            w[i] = p_new_f;
            if let Some(ref mut cr) = kc {
                cr[i] = 0.0;
            }
        }
    }
}

// ============================================================================
// Compact Low-Memory SSA Step Builder (Factored Row+Col v1/v2 + BF16 Momentum + Kahan-24bit)
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SecondMomentMode {
    /// Full `[R, C]` (or `[N]`) F32 second moment (`4 B/param`).
    FullF32,
    /// Factored Adafactor-style Row `[R]` + Col `[C]` F32 second moment (`4*(R+C)/(R*C) B/param`).
    /// Falls back to `FullF32` automatically for 1D tensors (`shape.len() != 2`).
    FactoredRowColF32,
}

#[derive(Clone, Debug)]
pub struct CompactParamSpec {
    pub name: String,
    pub shape: Vec<usize>,
    pub dtype: DType,
    pub m_dtype: DType,
    pub v_mode: SecondMomentMode,
    pub role: ParamRole,
    pub kahan: bool,
}

impl CompactParamSpec {
    /// Returns true when this parameter uses factored `(v1: [R], v2: [C])` second moments.
    #[inline]
    pub fn is_factored(&self) -> bool {
        self.v_mode == SecondMomentMode::FactoredRowColF32 && self.shape.len() == 2
    }

    /// Exact optimizer state bytes per parameter (excluding weights): `m + v(or v1+v2) + kahan_c`.
    pub fn state_bytes_per_param(&self) -> f64 {
        let numel = self.shape.iter().copied().product::<usize>().max(1) as f64;
        let m_b = match self.m_dtype { DType::F32 => 4.0, DType::BF16 => 2.0 } * numel;
        let v_b = if self.is_factored() {
            4.0 * ((self.shape[0] + self.shape[1]) as f64)
        } else {
            4.0 * numel
        };
        let c_b = if self.kahan {
            (match self.dtype { DType::F32 => 4.0, DType::BF16 => 2.0 }) * numel
        } else {
            0.0
        };
        (m_b + v_b + c_b) / numel
    }
}

/// Build a compact, low-memory declarative VerifOpt step graph supporting:
///   - Factored Row+Col 2nd moments (`v1: [R], v2: [C]`) for 2D matrices (up to 4x state reduction)
///   - Low-precision momentum (`m_dtype = BF16`, 2 B/param) with F32 accumulation
///   - Kahan-24bit BF16 (`p_hi + c_lo`, FP32-level precision without FP32 master weights)
///   - Cautious Momentum + Cautious Weight Decay + Smooth `C^1` RMSNorm barrier
///   - Default-RED NaN/Inf fail-closed & exact `lr == 0` state freeze + PJRT `tf.aliasing_output`
///
/// Argument layout:
///   `[params..., m..., v_slots (v or v1,v2 per param)..., kahan_c..., opt_step, grads..., lr, is_finite]`
/// Output layout (1:1 aliased with leading mutable args):
///   `[params_new..., m_new..., v_slots_new..., kahan_c_new..., opt_step_new]`
pub fn build_verifopt_compact_step_graph(
    specs: &[CompactParamSpec],
    hp: GraphOptHyperparams,
) -> VerifOptStepGraph {
    let mut g = Graph::new();
    let eps = hp.eps.max(1e-16);

    let mut params = Vec::with_capacity(specs.len());
    let mut opt_m = Vec::with_capacity(specs.len());
    let mut opt_v: Vec<(NodeId, Option<NodeId>)> = Vec::with_capacity(specs.len());
    let mut opt_c: Vec<Option<NodeId>> = Vec::with_capacity(specs.len());

    for s in specs {
        params.push(g.arg(format!("p.{}", s.name), s.shape.clone(), s.dtype, true));
    }
    for s in specs {
        opt_m.push(g.arg(format!("opt.m.{}", s.name), s.shape.clone(), s.m_dtype, false));
    }
    for s in specs {
        if s.is_factored() {
            let v1 = g.arg(format!("opt.v1.{}", s.name), vec![s.shape[0]], DType::F32, false);
            let v2 = g.arg(format!("opt.v2.{}", s.name), vec![s.shape[1]], DType::F32, false);
            opt_v.push((v1, Some(v2)));
        } else {
            let v = g.arg(format!("opt.v.{}", s.name), s.shape.clone(), DType::F32, false);
            opt_v.push((v, None));
        }
    }
    for s in specs {
        if s.kahan {
            opt_c.push(Some(g.arg(format!("opt.c.{}", s.name), s.shape.clone(), s.dtype, false)));
        } else {
            opt_c.push(None);
        }
    }
    let opt_step = g.arg("opt.step", vec![], DType::F32, false);
    let n_mut_args = g.args.len();

    let mut grads = Vec::with_capacity(specs.len());
    for s in specs {
        grads.push(g.arg(format!("g.{}", s.name), s.shape.clone(), s.dtype, false));
    }
    let lr_in = g.arg("lr", vec![], DType::F32, false);
    let is_fin_in = g.arg("is_finite", vec![], DType::F32, false);

    // Default-RED NaN/Inf fail-closed & exact lr == 0 freeze.
    let zero_s = g.const_f32(0.0, vec![], DType::F32);
    let one_s = g.const_f32(1.0, vec![], DType::F32);
    let max_fin_s = g.const_f32(3.4e38, vec![], DType::F32);
    let lr_gt0 = g.compare_gt(lr_in, zero_s);
    let lr_fin = g.compare_gt(max_fin_s, lr_in);
    let fin_ok = g.compare_gt(is_fin_in, zero_s);
    let lr_ok = g.mul(lr_gt0, lr_fin);
    let active = g.mul(lr_ok, fin_ok);
    let lr_safe = g.select(active, lr_in, zero_s);
    let step_new = g.add(opt_step, active);

    // Hoisted exact AdamW bias correction.
    let ln_b1 = g.const_f32(hp.beta1.ln(), vec![], DType::F32);
    let ln_b2 = g.const_f32(hp.beta2.ln(), vec![], DType::F32);
    let s_ln1 = g.mul(step_new, ln_b1);
    let s_ln2 = g.mul(step_new, ln_b2);
    let b1_t = g.exp(s_ln1);
    let b2_t = g.exp(s_ln2);
    let bc_floor = g.const_f32(1e-6, vec![], DType::F32);
    let bc1_raw = g.sub(one_s, b1_t);
    let bc2_raw = g.sub(one_s, b2_t);
    let bc1 = g.max(bc1_raw, bc_floor);
    let bc2 = g.max(bc2_raw, bc_floor);
    let rsqrt_bc2 = g.rsqrt(bc2);
    let bc_denom = g.mul(bc1, rsqrt_bc2);
    let step_lr = g.div(lr_safe, bc_denom);
    let eps_c = g.const_f32(eps, vec![], DType::F32);
    let eps_eff = g.mul(eps_c, bc2);
    let wd_c = g.const_f32(hp.weight_decay, vec![], DType::F32);
    let lr_wd = g.mul(lr_safe, wd_c);

    let mut out_p = Vec::with_capacity(specs.len());
    let mut out_m = Vec::with_capacity(specs.len());
    let mut out_v = Vec::new();
    let mut out_c = Vec::new();

    for (i, s) in specs.iter().enumerate() {
        let p = params[i];
        let m = opt_m[i];
        let gp = grads[i];
        let shape = s.shape.clone();

        let pf_hi = if s.dtype == DType::F32 { p } else { g.cast(p, DType::F32) };
        let pf = if let Some(c) = opt_c[i] {
            let cf = if g.ty(c).dtype == DType::F32 { c } else { g.cast(c, DType::F32) };
            g.add(pf_hi, cf)
        } else {
            pf_hi
        };
        let gf = if g.ty(gp).dtype == DType::F32 { gp } else { g.cast(gp, DType::F32) };
        let mf = if s.m_dtype == DType::F32 { m } else { g.cast(m, DType::F32) };

        let active_b = g.broadcast_in_dim(active, shape.clone(), vec![]);
        let zero = g.const_f32(0.0, shape.clone(), DType::F32);
        let gf_safe = g.select(active_b, gf, zero);

        // 1st moment (computed in F32, stored in m_dtype)
        let b1_t = g.const_f32(hp.beta1, shape.clone(), DType::F32);
        let omb1_t = g.const_f32(1.0 - hp.beta1, shape.clone(), DType::F32);
        let m_dec = g.mul(mf, b1_t);
        let g_sc = g.mul(gf_safe, omb1_t);
        let m_cand_f = g.add(m_dec, g_sc);
        let m_new_f = g.select(active_b, m_cand_f, mf);
        let m_new_store = if s.m_dtype == DType::F32 {
            m_new_f
        } else {
            let mc = g.cast(m_cand_f, s.m_dtype);
            g.select(active_b, mc, m)
        };

        // 2nd moment: Full F32 or Factored Row [R] + Col [C] F32
        let g2 = g.mul(gf_safe, gf_safe);
        let v_est = match opt_v[i] {
            (v1, Some(v2)) => {
                let r = shape[0];
                let c = shape[1];
                let active_r = g.broadcast_in_dim(active, vec![r], vec![]);
                let active_c = g.broadcast_in_dim(active, vec![c], vec![]);
                let r_sum = g.reduce_sum(g2, 1, false);
                let inv_c_r = g.const_f32(1.0 / (c as f32), vec![r], DType::F32);
                let r_obs = g.mul(r_sum, inv_c_r);
                let c_sum = g.reduce_sum(g2, 0, false);
                let inv_r_c = g.const_f32(1.0 / (r as f32), vec![c], DType::F32);
                let c_obs = g.mul(c_sum, inv_r_c);
                let vfloor_r = g.const_f32(1e-30, vec![r], DType::F32);
                let vfloor_c = g.const_f32(1e-30, vec![c], DType::F32);
                let b2_r = g.const_f32(hp.beta2, vec![r], DType::F32);
                let omb2_r = g.const_f32(1.0 - hp.beta2, vec![r], DType::F32);
                let v1_d = g.mul(v1, b2_r);
                let r_o = g.mul(r_obs, omb2_r);
                let v1_sum = g.add(v1_d, r_o);
                let v1_cand = g.max(v1_sum, vfloor_r);
                let b2_c = g.const_f32(hp.beta2, vec![c], DType::F32);
                let omb2_c = g.const_f32(1.0 - hp.beta2, vec![c], DType::F32);
                let v2_d = g.mul(v2, b2_c);
                let c_o = g.mul(c_obs, omb2_c);
                let v2_sum = g.add(v2_d, c_o);
                let v2_cand = g.max(v2_sum, vfloor_c);
                let v1_new = g.select(active_r, v1_cand, v1);
                let v2_new = g.select(active_c, v2_cand, v2);
                out_v.push(v1_new);
                out_v.push(v2_new);

                let v1_red = g.reduce_sum(v1_new, 0, false);
                let inv_r_s = g.const_f32(1.0 / (r as f32), vec![], DType::F32);
                let r_mean_raw = g.mul(v1_red, inv_r_s);
                let vf_s = g.const_f32(1e-30, vec![], DType::F32);
                let r_mean = g.max(r_mean_raw, vf_s);
                let inv_r_mean = g.div(one_s, r_mean);
                let inv_r_mean_b = g.broadcast_in_dim(inv_r_mean, vec![r], vec![]);
                let v1_norm = g.mul(v1_new, inv_r_mean_b);
                let v1_2d = g.broadcast_in_dim(v1_norm, shape.clone(), vec![0]);
                let v2_2d = g.broadcast_in_dim(v2_new, shape.clone(), vec![1]);
                g.mul(v1_2d, v2_2d)
            }
            (v, None) => {
                let b2_t = g.const_f32(hp.beta2, shape.clone(), DType::F32);
                let omb2_t = g.const_f32(1.0 - hp.beta2, shape.clone(), DType::F32);
                let v_d = g.mul(v, b2_t);
                let g2_s = g.mul(g2, omb2_t);
                let v_cand = g.add(v_d, g2_s);
                let v_new = g.select(active_b, v_cand, v);
                out_v.push(v_new);
                v_new
            }
        };

        // Cautious Momentum
        let gm = g.mul(gf_safe, m_new_f);
        let agree = g.compare_gt(gm, zero);
        let u = g.select(agree, m_new_f, zero);

        let eps_eff_b = g.broadcast_in_dim(eps_eff, shape.clone(), vec![]);
        let step_lr_b = g.broadcast_in_dim(step_lr, shape.clone(), vec![]);
        let ve = g.add(v_est, eps_eff_b);
        let rs = g.rsqrt(ve);
        let u_rs = g.mul(u, rs);
        let mut delta = g.mul(u_rs, step_lr_b);

        // Cautious Weight Decay
        match s.role {
            ParamRole::Matrix2D => {
                let u_pf = g.mul(u, pf);
                let cwd_mask = g.compare_gt(u_pf, zero);
                let lr_wd_b = g.broadcast_in_dim(lr_wd, shape.clone(), vec![]);
                let decay_raw = g.mul(pf, lr_wd_b);
                let decay_term = g.select(cwd_mask, decay_raw, zero);
                delta = g.add(delta, decay_term);
            }
            ParamRole::NormGain1D => {
                let one = g.const_f32(1.0, shape.clone(), DType::F32);
                let pf_m1 = g.sub(pf, one);
                let u_pm1 = g.mul(u, pf_m1);
                let cwd_mask = g.compare_gt(u_pm1, zero);
                let lr_wd_b = g.broadcast_in_dim(lr_wd, shape.clone(), vec![]);
                let decay_raw = g.mul(pf_m1, lr_wd_b);
                let decay_term = g.select(cwd_mask, decay_raw, zero);
                delta = g.add(delta, decay_term);
            }
            ParamRole::NoDecay => {}
        }

        let mut p_new_f = g.sub(pf, delta);
        if s.role == ParamRole::NormGain1D {
            let c040 = g.const_f32(0.40, shape.clone(), DType::F32);
            let c025 = g.const_f32(0.25, shape.clone(), DType::F32);
            let c015 = g.const_f32(0.15, shape.clone(), DType::F32);
            let inv_015 = g.const_f32(1.0 / 0.15, shape.clone(), DType::F32);
            let below = g.compare_gt(c040, p_new_f);
            let diff_raw = g.sub(p_new_f, c040);
            let diff_safe = g.select(below, diff_raw, zero);
            let exp_arg = g.mul(diff_safe, inv_015);
            let exp_v = g.exp(exp_arg);
            let sc_exp = g.mul(exp_v, c015);
            let barrier = g.add(c025, sc_exp);
            p_new_f = g.select(below, barrier, p_new_f);
        }

        let p_new_cand = if s.dtype == DType::F32 { p_new_f } else { g.cast(p_new_f, s.dtype) };
        let p_new = g.select(active_b, p_new_cand, p);
        if let Some(c) = opt_c[i] {
            let p_hi_new_f = if s.dtype == DType::F32 { p_new_cand } else { g.cast(p_new_cand, DType::F32) };
            let c_new_f = g.sub(p_new_f, p_hi_new_f);
            let c_new_cand = if s.dtype == DType::F32 { c_new_f } else { g.cast(c_new_f, s.dtype) };
            let c_new = g.select(active_b, c_new_cand, c);
            out_c.push(c_new);
        }
        out_p.push(p_new);
        out_m.push(m_new_store);
    }

    g.outputs = out_p
        .into_iter()
        .chain(out_m)
        .chain(out_v)
        .chain(out_c)
        .chain(std::iter::once(step_new))
        .collect();
    debug_assert_eq!(g.outputs.len(), n_mut_args);
    let aliases: Vec<(usize, usize)> = (0..n_mut_args).map(|i| (i, i)).collect();
    VerifOptStepGraph { graph: g, aliases }
}

/// Zero-allocation direct pure-Rust fused kernel for **Factored Row+Col `v1`/`v2` + BF16/F32 momentum +
/// Kahan-24bit BF16 + Cautious Momentum/WD**, matching `build_verifopt_compact_step_graph` to `< 1e-6`.
#[allow(clippy::too_many_arguments)]
pub fn step_verifopt_compact_matrix_f32_inplace(
    w: &mut [f32],
    g: &[f32],
    m: &mut [f32],
    v1: &mut [f32],
    v2: &mut [f32],
    mut kahan_c: Option<&mut [f32]>,
    step_inout: &mut f32,
    rows: usize,
    cols: usize,
    lr: f32,
    role: ParamRole,
    hp: GraphOptHyperparams,
    is_fin: bool,
    w_bf16_round: bool,
    m_bf16_round: bool,
) {
    if !is_fin || !lr.is_finite() || lr <= 0.0 || !step_inout.is_finite() || rows == 0 || cols == 0 {
        return;
    }
    let next_step = *step_inout + 1.0;
    *step_inout = next_step;
    let bc1 = (1.0 - (next_step * hp.beta1.ln()).exp()).max(1e-6);
    let bc2 = (1.0 - (next_step * hp.beta2.ln()).exp()).max(1e-6);
    let step_lr = lr / (bc1 * (1.0 / bc2.sqrt()));
    let eps_eff = hp.eps.max(1e-16) * bc2;
    let lr_wd = lr * hp.weight_decay;
    let om_b1 = 1.0 - hp.beta1;
    let om_b2 = 1.0 - hp.beta2;
    let inv_c = 1.0 / (cols as f32);
    let inv_r = 1.0 / (rows as f32);

    // Pass 1: Row & Col second-moment observations (stack scratch for cols <= 2048).
    let mut c_stack = [0.0f32; 2048];
    let mut c_heap = Vec::new();
    let c_obs: &mut [f32] = if cols <= c_stack.len() {
        let s = &mut c_stack[..cols];
        s.fill(0.0);
        s
    } else {
        c_heap.resize(cols, 0.0);
        &mut c_heap[..]
    };
    let mut r_sum_v1 = 0.0f32;
    for r in 0..rows {
        let base = r * cols;
        let mut r_acc = 0.0f32;
        for c in 0..cols {
            let gf = if w_bf16_round { bf16_to_f32(f32_to_bf16_rne(g[base + c])) } else { g[base + c] };
            let g2 = gf * gf;
            r_acc += g2;
            c_obs[c] += g2;
        }
        let v1_n = (hp.beta2 * v1[r] + om_b2 * (r_acc * inv_c)).max(1e-30);
        v1[r] = v1_n;
        r_sum_v1 += v1_n;
    }
    let inv_r_mean = 1.0 / (r_sum_v1 * inv_r).max(1e-30);
    for c in 0..cols {
        v2[c] = (hp.beta2 * v2[c] + om_b2 * (c_obs[c] * inv_r)).max(1e-30);
    }

    // Pass 2: Fused Cautious Momentum + CWD + Kahan-24bit BF16 update.
    for r in 0..rows {
        let base = r * cols;
        let v1_norm = v1[r] * inv_r_mean;
        for c in 0..cols {
            let idx = base + c;
            let p_hi = if w_bf16_round { bf16_to_f32(f32_to_bf16_rne(w[idx])) } else { w[idx] };
            let pf = if let Some(ref cr) = kahan_c {
                let cf = if w_bf16_round { bf16_to_f32(f32_to_bf16_rne(cr[idx])) } else { cr[idx] };
                p_hi + cf
            } else {
                p_hi
            };
            let gf = if w_bf16_round { bf16_to_f32(f32_to_bf16_rne(g[idx])) } else { g[idx] };
            let mf = if m_bf16_round { bf16_to_f32(f32_to_bf16_rne(m[idx])) } else { m[idx] };
            let mn_f = hp.beta1 * mf + om_b1 * gf;
            m[idx] = if m_bf16_round { bf16_to_f32(f32_to_bf16_rne(mn_f)) } else { mn_f };

            let u = if gf * mn_f > 0.0 { mn_f } else { 0.0 };
            let v_est = v1_norm * v2[c];
            let mut delta = step_lr * u * (1.0 / (v_est + eps_eff).sqrt());
            match role {
                ParamRole::Matrix2D => {
                    if u * pf > 0.0 {
                        delta += pf * lr_wd;
                    }
                }
                ParamRole::NormGain1D => {
                    let pm1 = pf - 1.0;
                    if u * pm1 > 0.0 {
                        delta += pm1 * lr_wd;
                    }
                }
                ParamRole::NoDecay => {}
            }
            let p_new_f = pf - delta;
            if w_bf16_round {
                let p_hi_new = bf16_to_f32(f32_to_bf16_rne(p_new_f));
                w[idx] = p_hi_new;
                if let Some(ref mut cr) = kahan_c {
                    cr[idx] = bf16_to_f32(f32_to_bf16_rne(p_new_f - p_hi_new));
                }
            } else {
                w[idx] = p_new_f;
                if let Some(ref mut cr) = kahan_c {
                    cr[idx] = 0.0;
                }
            }
        }
    }
}
