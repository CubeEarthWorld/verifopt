/* VerifOpt WebUI controller: reactive state, safe DOM builders, live SSE monitor. */

import * as api from "./api.js";
import { applyI18n, formatApiError, getLang, getLocale, initLang, setLang, t } from "./i18n.js";

const ALL_QTYPES = ["q8_0", "q6_K", "q5_K", "q4_K", "mxfp4", "iq4_nl", "iq4_xs", "iq3_s", "iq3_xxs"];
const DEFAULT_STAGES = ["inspect", "calib", "fisher", "pass1", "pass2", "e2e_polish", "write", "verify", "done"];
const LOSSLESS_STAGES = ["inspect", "gauge_v3", "done"];
const DENOISE_STAGES = ["inspect", "denoise", "done"];
const TABS = ["optimize", "verify", "history"];
const QUICK_MAX = 6;

const STATUS_TONE = {
  queued: "badge-neutral",
  running: "badge-accent",
  succeeded: "badge-pass",
  failed: "badge-fail",
  cancelled: "badge-warn",
};

// Colour is state: exact lossless is a proven guarantee, code-preserving denoise is the composable (amber) path.
const STRATEGY_TONE = {
  lossless_po2: "badge-pass",
  preserve_codes_denoise: "badge-warn",
  weight_store_gauge_prep: "badge-neutral",
  requant: "badge-neutral",
  diff_lossless: "badge-pass",
  diff_packed: "badge-neutral",
  gs_lossless: "badge-pass",
  gs_packed: "badge-neutral",
};

const KIND_LABEL = {
  gguf: "GGUF",
  safetensors: "Safetensors",
  safetensors_sharded: "Safetensors (sharded)",
  mlx: "MLX",
  pytorch: "PyTorch",
  npz: "NPZ",
  diffusers_pipeline: "Diffusion",
  diffusion_lm: "Diffusion LM",
  ply_3dgs: "3DGS PLY",
  vgs: "3DGS VGS",
};

const DEFAULTS = {
  storage_mode: "auto",
  dynamic_quant: "off",
  target_bpw: null,
  max_spectral_bound: null,
  speed_gain_pct: null,
  pp_weight: null,
  speed_mode: null,
  calib_mode: "fair_intrinsic",
  calib_file: null,
  fair_kappa_max: 2000.0,
  fair_fisher_floor: 0.15,
  enable_vo_cayley: true,
  enable_block_cayley: null,
  enable_sibling_comp: null,
  enable_quad_perm: null,
  enable_e2e_polish: true,
  e2e_polish_steps: null,
  preserve_codes: null,
  verify_mode: "rust_strict",
  use_cuda_fused: true,
  alignment: 256,
  seed: 42,
  n_calib_seqs: 64,
  n_fisher_seqs: 24,
  n_val_seqs: 16,
  seq_len: 512,
  candidate_qtypes: null,
  emb_min_bpw: null,
  spec_out: null,
  json_out: null,
};

const state = {
  tab: "optimize",
  sysinfo: null,
  quickModels: [],
  srcPath: "",
  outPath: "",
  outPathCustom: false,
  inspect: null,
  inspectError: null,
  inspectNotice: null,
  inspectBusy: false,
  level: 2,
  cfg: { ...DEFAULTS },
  cliResult: null,
  cliError: null,
  activeJob: null,
  monPct: null,
  logOpen: false,
  sse: null,
  jobs: [],
  historyJobId: null,
  historyDetail: null,
  verifyBusy: false,
  verifyResult: null,
  verifyError: null,
  fb: {
    targetId: null,
    mode: "model", // "model" | "folder" | "calib" | "file"
    filter: "models",
    data: null,
    busy: false,
    error: null,
  },
};

let cliTimer = null;

/* ==================== SAFE DOM HELPERS ==================== */
const $ = (id) => document.getElementById(id);

function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v === null || v === undefined || v === false) continue;
    if (k === "class") node.className = v;
    else if (k === "dataset") Object.assign(node.dataset, v);
    else if (k.startsWith("on") && typeof v === "function") node.addEventListener(k.slice(2).toLowerCase(), v);
    else if (v === true) node.setAttribute(k, "");
    else node.setAttribute(k, String(v));
  }
  for (const ch of children.flat()) {
    if (ch === null || ch === undefined || ch === false) continue;
    node.append(ch instanceof Node ? ch : document.createTextNode(String(ch)));
  }
  return node;
}

function svgIcon(name, cls = "icon") {
  const s = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  s.setAttribute("class", cls);
  s.setAttribute("aria-hidden", "true");
  const u = document.createElementNS("http://www.w3.org/2000/svg", "use");
  u.setAttribute("href", `#i-${name}`);
  s.appendChild(u);
  return s;
}

const toneSet = (tone) => (tone ? { tone } : null);

/* A note sits flush inside a panel; a callout stands alone between panels. */
function note(tone, icon, title, body, cls = "note") {
  return el("div", { class: cls, dataset: toneSet(tone) },
    el("span", { class: "note-icon" }, svgIcon(icon)),
    el("div", { class: "note-body" },
      title ? el("div", { class: "note-title" }, title) : null,
      body ? el("div", {}, body) : null,
    ),
  );
}

const callout = (tone, icon, title, body) => note(tone, icon, title, body, "callout");

function badge(cls, text, extra = "") {
  return el("span", { class: `badge ${cls}${extra ? ` ${extra}` : ""}` }, text);
}

function buildFacts(items, wide = false) {
  return el("dl", { class: wide ? "facts facts-wide" : "facts" },
    ...items.filter(Boolean).map((it) => el("div", { class: "fact", dataset: toneSet(it.tone) },
      el("dt", {}, it.k),
      el("dd", { title: it.title || null }, it.v),
    )),
  );
}

function fmtNum(val, digits = 2) {
  if (val === null || val === undefined || val === "" || Number.isNaN(Number(val))) return "—";
  return Number(val).toLocaleString(getLocale(), { minimumFractionDigits: digits, maximumFractionDigits: digits });
}

function fmtInt(val) {
  if (val === null || val === undefined || Number.isNaN(Number(val))) return "—";
  return Number(val).toLocaleString(getLocale());
}

function fmtParams(count, countB) {
  if (countB >= 1) return `${fmtNum(countB, 2)}B`;
  if (count >= 1e6) return `${fmtNum(count / 1e6, 1)}M`;
  if (count >= 1e3) return `${fmtNum(count / 1e3, 1)}K`;
  return count == null ? "—" : String(count);
}

function fmtSec(sec) {
  if (sec === null || sec === undefined || !Number.isFinite(Number(sec))) return "—";
  const s = Math.max(0, Number(sec));
  if (s < 60) return `${s.toFixed(1)}s`;
  const m = Math.floor(s / 60);
  const rem = Math.round(s % 60);
  return `${m}m ${String(rem).padStart(2, "0")}s`;
}

function fmtTime(epochSec) {
  if (!epochSec) return "—";
  return new Date(Number(epochSec) * 1000).toLocaleString(getLocale(), {
    month: "2-digit", day: "2-digit", hour: "2-digit", minute: "2-digit",
  });
}

function pathSep() {
  return state.sysinfo?.path_sep || "/";
}

function joinPath(dir, leaf) {
  const sep = pathSep();
  const cleanDir = dir.replace(/[\\/]+$/, "");
  return cleanDir ? `${cleanDir}${sep}${leaf}` : leaf;
}

function baseName(p) {
  const parts = String(p || "").replace(/[\\/]+$/, "").split(/[\\/]/);
  return parts[parts.length - 1] || "";
}

function normPath(p) {
  const s = String(p || "").trim().replace(/\\/g, "/").replace(/\/+$/, "");
  return pathSep() === "\\" ? s.toLowerCase() : s;
}

function cleanPathInput(p) {
  // Explorer's "Copy as path" wraps the path in quotes.
  return String(p || "").trim().replace(/^["']+|["']+$/g, "").trim();
}

function samePath() {
  const a = state.srcPath.trim();
  const b = state.outPath.trim();
  return Boolean(a && b && normPath(a) === normPath(b));
}

const motionOk = () => !window.matchMedia("(prefers-reduced-motion: reduce)").matches;

function scrollToEl(node) {
  node?.scrollIntoView({ behavior: motionOk() ? "smooth" : "auto", block: "start" });
}

function toast(msg, tone = "neutral") {
  const host = $("toasts");
  if (!host) return;
  const item = el("div", { class: "toast", dataset: { tone } }, msg);
  host.appendChild(item);
  setTimeout(() => item.remove(), 3600);
}

/* Copy with inline confirmation on the button itself. */
async function copyText(text, btn) {
  try {
    await navigator.clipboard.writeText(text);
  } catch {
    const ta = el("textarea", { class: "sprite", "aria-hidden": "true" }, text);
    document.body.appendChild(ta);
    ta.select();
    document.execCommand("copy");
    ta.remove();
  }
  if (!btn) {
    toast(t("common.copied"), "pass");
    return;
  }
  const label = btn.querySelector("span");
  const use = btn.querySelector("use");
  btn.dataset.copied = "true";
  if (label) {
    label.setAttribute("aria-live", "polite");
    label.textContent = t("common.copied");
  }
  use?.setAttribute("href", "#i-check");
  clearTimeout(btn.copyTimer);
  btn.copyTimer = setTimeout(() => {
    delete btn.dataset.copied;
    if (label) label.textContent = t("common.copy");
    use?.setAttribute("href", "#i-copy");
  }, 1600);
}

function copyButton(text) {
  const btn = el("button", { type: "button", class: "btn btn-sm" }, svgIcon("copy", "icon icon-sm"), el("span", {}, t("common.copy")));
  btn.addEventListener("click", () => copyText(text, btn));
  return btn;
}

function downloadJson(obj, filename) {
  const blob = new Blob([JSON.stringify(obj, null, 2)], { type: "application/json;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const a = el("a", { href: url, download: filename });
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

/* ==================== THEME & LANGUAGE ==================== */
function syncThemeButton() {
  const dark = document.documentElement.dataset.theme === "dark";
  $("theme-toggle")?.setAttribute("aria-pressed", String(dark));
}

function toggleTheme() {
  const next = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
  document.documentElement.dataset.theme = next;
  try {
    localStorage.setItem("verifopt_theme", next);
  } catch { /* ignore */ }
  syncThemeButton();
}

function syncLangUI() {
  const lang = getLang();
  for (const btn of document.querySelectorAll(".lang-switch [data-lang]")) {
    btn.setAttribute("aria-pressed", String(btn.dataset.lang === lang));
  }
  applyI18n(document);
  renderAll();
}

/* ==================== NAVIGATION TABS ==================== */
function switchTab(name, { focus = false } = {}) {
  if (!TABS.includes(name)) name = "optimize";
  state.tab = name;
  for (const btn of document.querySelectorAll(".tab[data-tab]")) {
    const active = btn.dataset.tab === name;
    btn.setAttribute("aria-selected", String(active));
    btn.tabIndex = active ? 0 : -1;
    if (active && focus) btn.focus();
  }
  for (const view of document.querySelectorAll(".view[role='tabpanel']")) {
    view.hidden = view.id !== `view-${name}`;
  }
  try {
    history.replaceState(null, "", `#${name}`);
  } catch { /* file:// or sandboxed */ }
  if (name === "history") refreshJobs();
}

/* ==================== TELEMETRY STRIP ==================== */
function renderTelemetry() {
  const root = $("telemetry");
  if (!root) return;
  root.replaceChildren();
  const s = state.sysinfo;
  const item = (k, v, tone = null, title = null) => el("div", { class: "tele-item", dataset: toneSet(tone) },
    el("dt", {}, k),
    el("dd", { class: "num", title: title || v }, v),
  );
  if (!s) {
    root.append(item(t("tele.loading"), ""));
    return;
  }

  $("champion-label").textContent = s.adopted_label || s.adopted_version || "VerifOpt v0.1";
  const osName = `${s.os?.system || ""} ${s.os?.machine || ""}`.trim() || "—";
  const footerSdk = $("footer-sdk");
  if (footerSdk) {
    footerSdk.replaceChildren(
      el("span", {}, `SDK ${s.sdk_version || "0.1.0"}`),
      el("span", {}, osName),
      s.os?.python_version ? el("span", {}, `Python ${s.os.python_version}`) : null,
    );
  }

  const gpu = s.gpu || {};
  const gpuOn = Boolean(gpu.cuda_available && gpu.name);
  const computeTitle = gpuOn
    ? t("tele.gpuSub", { free: fmtNum(gpu.vram_free_gb, 1), total: fmtNum(gpu.vram_total_gb, 1), sm: gpu.compute_capability || "?" })
    : t("tele.cpuSub", { cores: s.cpu?.cores_logical || "?", free: fmtNum(s.ram?.available_gb, 1), total: fmtNum(s.ram?.total_gb, 1) });

  const cf = s.cuda_fused || {};
  const cfOk = Boolean(cf.available);
  const cfTitle = cf.abi_version
    ? t("tele.cudaAbi", { abi: cf.abi_version })
    : (cf.error || null);
  const rustOk = Boolean(s.rust_verifier?.available);
  const w3 = s.why3 || { total_valid: 2057, theorems_valid: 1917, audit_valid: 140, axioms: 0 };

  root.append(
    item(t("tele.os"), osName, null, s.os?.python_version ? `Python ${s.os.python_version}` : null),
    item(t("tele.compute"), gpuOn ? gpu.name : t("tele.cpuOnly"), gpuOn ? null : "warn", computeTitle),
    item(t("tele.cudaFused"), cfOk ? t("tele.cudaOk") : t("tele.cudaFallback"), cfOk ? null : "warn", cfTitle),
    item(t("tele.rust"), rustOk ? t("tele.available") : t("tele.unavailable"), rustOk ? null : "warn", s.rust_verifier?.path || "tools/verif_checker"),
    item(t("tele.why3"), t("tele.why3Val", { total: fmtInt(w3.total_valid), axioms: w3.axioms }), w3.axioms === 0 ? "pass" : "warn",
      t("tele.why3Sub", { theorems: fmtInt(w3.theorems_valid), audit: fmtInt(w3.audit_valid) })),
  );
}

/* ==================== STEP 1: INPUT & AUTO-DETECTION ==================== */
async function loadQuickModels() {
  const dir = state.sysinfo?.workspace_models_dir;
  if (!dir) return;
  const found = [];
  const isModel = (e) => e.is_model || e.is_model_dir;
  try {
    const top = await api.browse(dir, "models");
    const subdirs = [];
    for (const e of top.entries || []) {
      if (isModel(e)) found.push(e);
      else if (e.is_dir && !e.name.startsWith(".")) subdirs.push(e);
    }
    // Scan first 6 direct subdirectories for quick-pick chips; deeper paths remain accessible via Browse.
    const nested = await Promise.all(subdirs.slice(0, 6).map((d) => api.browse(d.path, "models").catch(() => null)));
    for (const r of nested) {
      for (const e of r?.entries || []) if (isModel(e)) found.push(e);
    }
  } catch { /* quick picks are optional */ }
  state.quickModels = found;
  renderQuickModels();
}

function renderQuickModels() {
  const wrap = $("src-quick");
  const host = $("src-shortcuts");
  if (!wrap || !host) return;
  host.replaceChildren();
  wrap.hidden = state.quickModels.length === 0;
  const cur = normPath(state.srcPath);
  const shown = state.quickModels.slice(0, QUICK_MAX);
  for (const m of shown) {
    host.append(el("button", {
      type: "button",
      class: "chip",
      title: m.path,
      "aria-pressed": String(normPath(m.path) === cur),
      onClick: () => runInspect(m.path),
    },
      svgIcon(m.is_model_dir ? "folder" : "file", "icon icon-sm"),
      el("span", { class: "chip-name mono" }, m.name),
      // A file's extension already names its format; only folders need the tag.
      m.is_model_dir && m.model_kind ? el("span", { class: "chip-kind" }, KIND_LABEL[m.model_kind] || m.model_kind) : null,
    ));
  }
  const rest = state.quickModels.length - shown.length;
  if (rest > 0) {
    host.append(el("button", {
      type: "button",
      class: "chip",
      onClick: () => openBrowser("src-path", "model", state.sysinfo?.workspace_models_dir || ""),
    }, t("s1.quickMore", { n: rest })));
  }
}

function pathFromDrop(dt) {
  const uri = (dt.getData("text/uri-list") || "").split(/\r?\n/).find((l) => l && !l.startsWith("#"));
  const raw = (uri || dt.getData("text/plain") || "").trim().split(/\r?\n/)[0] || "";
  if (raw.startsWith("file://")) {
    try {
      let p = decodeURIComponent(new URL(raw).pathname);
      if (/^\/[A-Za-z]:\//.test(p)) p = p.slice(1).replace(/\//g, "\\");
      return p;
    } catch {
      return "";
    }
  }
  if (/^[a-z][a-z0-9+.-]*:\/\//i.test(raw)) return ""; // web URL, not a local path
  return cleanPathInput(raw);
}

function wireDropZone() {
  const zone = $("src-drop");
  if (!zone) return;
  const hasDrag = (e) => [...(e.dataTransfer?.types || [])].some((ty) => ty === "Files" || ty === "text/plain" || ty === "text/uri-list");
  zone.addEventListener("dragover", (e) => {
    if (!hasDrag(e)) return;
    e.preventDefault();
    zone.classList.add("is-over");
  });
  zone.addEventListener("dragleave", (e) => {
    if (!zone.contains(e.relatedTarget)) zone.classList.remove("is-over");
  });
  zone.addEventListener("drop", (e) => {
    e.preventDefault();
    zone.classList.remove("is-over");
    const p = pathFromDrop(e.dataTransfer);
    if (p) {
      runInspect(p);
    } else {
      state.inspectNotice = t("s1.dropNoPath");
      renderInspector();
    }
  });
  // A file dropped anywhere else must not navigate the tab away from the workbench.
  for (const ev of ["dragover", "drop"]) {
    window.addEventListener(ev, (e) => {
      if ([...(e.dataTransfer?.types || [])].includes("Files")) e.preventDefault();
    });
  }
}

function renderInspector() {
  const statusEl = $("inspect-status");
  const root = $("inspector");
  if (!statusEl || !root) return;

  statusEl.replaceChildren();
  root.replaceChildren();

  const step1 = $("step-1");
  step1?.classList.toggle("is-done", Boolean(state.inspect));
  step1?.classList.toggle("is-active", !state.inspect);

  if (state.inspectBusy) {
    statusEl.append(note("accent", "scan", null, t("s1.inspecting")));
    return;
  }
  if (state.inspectError) {
    statusEl.append(callout("fail", "alert", null, state.inspectError));
    return;
  }
  if (state.inspectNotice) {
    statusEl.append(callout("warn", "info", null, state.inspectNotice));
  }

  const info = state.inspect;
  if (!info) return;

  const modality = info.modality || "llm";
  const detail = info.modality_detail || {};
  const fmtLabel = KIND_LABEL[info.format] || String(info.format || "unknown").toUpperCase();
  const modKey = `mod.${modality}`;
  const modLabel = t(modKey) !== modKey ? t(modKey) : (info.modality_label || modality);
  const badges = [badge("badge-accent", modLabel), badge("badge-neutral", fmtLabel)];
  if (info.composable_mode) badges.push(badge("badge-warn", t("insp.composable")));
  badges.push(badge("badge-neutral", info.is_quantized ? t("insp.quantized") : t("insp.fullPrec")));

  let modeNote;
  if (modality === "gaussian_splat_3d") {
    modeNote = note(null, "info", t("insp.gsTitle"), t("insp.gsDesc"));
  } else if (modality === "diffusion_image") {
    modeNote = note(null, "info", t("insp.diffImgTitle"), t("insp.diffImgDesc"));
  } else if (modality === "diffusion_lm") {
    modeNote = note(null, "info", t("insp.diffLmTitle"), t("insp.diffLmDesc"));
  } else if (info.format !== "gguf") {
    modeNote = note(null, "info", t("insp.nonGgufTitle", { fmt: fmtLabel }), t("insp.nonGgufDesc"));
  } else if (info.composable_mode) {
    modeNote = note("warn", "info", t("insp.composableTitle"), t("insp.composableDesc"));
  } else {
    modeNote = note(null, "info", t("insp.fullPrecTitle"), t("insp.fullPrecDesc"));
  }

  let facts;
  const tags = [];
  const tag = (text, tone = null) => el("span", { class: "tag num", dataset: toneSet(tone) }, text);

  if (modality === "gaussian_splat_3d") {
    facts = buildFacts([
      { k: t("insp.format"), v: fmtLabel },
      { k: t("insp.gaussians"), v: fmtInt(detail.n_gaussians) },
      { k: t("insp.shDegree"), v: `SH-${detail.sh_degree ?? 0}` },
      { k: t("insp.size"), v: `${fmtNum(info.file_size_mib, 2)} MiB` },
      { k: t("insp.spatialStep"), v: fmtNum(detail.spatial_mean_step_dist, 4) },
      { k: t("insp.unnormQuat"), v: `${fmtNum(detail.unnormalized_quat_pct, 1)}%` },
    ]);
    if (Array.isArray(detail.bbox_min) && Array.isArray(detail.bbox_max)) {
      tags.push(tag(`BBox [${detail.bbox_min.map((v) => fmtNum(v, 1)).join(", ")}] → [${detail.bbox_max.map((v) => fmtNum(v, 1)).join(", ")}]`));
    }
    tags.push(tag(`${fmtInt(detail.n_properties)} props`));
  } else if (modality === "diffusion_image") {
    const comps = detail.component_names || Object.keys(detail.components || {});
    facts = buildFacts([
      { k: t("insp.format"), v: fmtLabel },
      { k: t("insp.arch"), v: info.architecture || "—" },
      { k: t("insp.components"), v: comps.join(" / ") || "—" },
      { k: t("insp.size"), v: `${fmtNum(info.file_size_mib, 1)} MiB` },
      { k: t("insp.tensors"), v: fmtInt(info.n_tensors) },
      { k: t("insp.bpw"), v: fmtNum(info.avg_bpw, 2) },
    ]);
    if (detail.has_adaln) tags.push(tag(t("insp.topoAdaln"), "warn"));
    if (detail.vae_protected) tags.push(tag(t("insp.vaeProtected")));
    for (const cname of comps) {
      const cm = detail.components?.[cname];
      if (cm && cm.size_mib > 0) tags.push(tag(`${cname}: ${fmtNum(cm.size_mib, 1)} MiB`));
    }
  } else if (modality === "diffusion_lm") {
    facts = buildFacts([
      { k: t("insp.format"), v: fmtLabel },
      { k: t("insp.arch"), v: info.architecture || "—" },
      { k: t("insp.layers"), v: fmtInt(info.n_layers) },
      { k: t("insp.params"), v: fmtParams(info.param_count, info.param_count_b), title: fmtInt(info.param_count) },
      { k: t("insp.size"), v: `${fmtNum(info.file_size_mib, 1)} MiB` },
      { k: t("insp.tensors"), v: fmtInt(info.n_tensors) },
    ]);
    if (detail.has_adaln) tags.push(tag(t("insp.topoAdaln"), "warn"));
    if (Array.isArray(detail.loop_layers) && detail.loop_layers.length > 0) {
      tags.push(tag(t("insp.loopLayers", { layers: `[${detail.loop_layers.join(", ")}]`, k: detail.loop_inference_loops ?? 1 }), "warn"));
    }
    if (detail.block_size) tags.push(tag(`block_size ${detail.block_size}`));
    if (detail.noise_schedule) tags.push(tag(detail.noise_schedule));
  } else {
    facts = buildFacts([
      { k: t("insp.format"), v: fmtLabel },
      { k: t("insp.arch"), v: info.architecture || "—" },
      { k: t("insp.layers"), v: fmtInt(info.n_layers) },
      { k: t("insp.params"), v: fmtParams(info.param_count, info.param_count_b), title: fmtInt(info.param_count) },
      { k: t("insp.size"), v: `${fmtNum(info.file_size_mib, 1)} MiB` },
      { k: t("insp.bpw"), v: fmtNum(info.avg_bpw, 2) },
      { k: t("insp.tensors"), v: fmtInt(info.n_tensors) },
    ]);
    const topo = info.topology || {};
    if (topo.norm_style) tags.push(tag(t("insp.topoNorm", { v: `${topo.norm_style} / ${topo.norm_kind || "—"}` })));
    if (topo.tied_embeddings) tags.push(tag(t("insp.topoTied")));
    if (topo.gemma_unit_offset) tags.push(tag(t("insp.topoGemma")));
    if (topo.is_moe) tags.push(tag(t("insp.topoMoe", { n: topo.n_experts || "?" })));
    if (topo.has_biases) tags.push(tag(t("insp.topoBiases")));
    if (topo.adaln_guarded) tags.push(tag(t("insp.topoAdaln"), "warn"));
    if (topo.global_ortho_safe) tags.push(tag(t("insp.topoOrtho")));
    tags.push(tag(t("insp.topoUnits", {
      s: topo.n_swiglu_units ?? 0,
      a: topo.n_attn_units ?? 0,
      c: topo.n_shortconv_units ?? 0,
    })));
  }

  root.append(
    el("div", { class: "insp" },
      el("div", { class: "insp-head" },
        el("div", { class: "insp-title" },
          el("h3", { class: "insp-name", title: info.path }, info.name || baseName(info.path)),
          ...badges,
        ),
        badge("badge-neutral num", t("insp.recommended", { n: info.recommended_level })),
      ),
      el("div", {}, facts, el("div", { class: "tags" }, ...tags)),
      buildDistribution(info.dtype_histogram || {}, t("insp.dtypeTitle"), info.n_tensors),
      modeNote,
    ),
  );
}

function buildDistribution(hist, title, totalOverride = null) {
  const entries = Object.entries(hist || {}).sort((a, b) => Number(b[1]) - Number(a[1]));
  if (!entries.length) return null;
  const total = totalOverride || entries.reduce((acc, [, n]) => acc + Number(n), 0);
  if (!total) return null;

  const bar = el("div", {
    class: "dist-bar",
    role: "img",
    "aria-label": entries.map(([k, n]) => `${k} ${n}`).join(", "),
  });
  const legend = el("div", { class: "dist-legend" });
  entries.forEach(([k, count], idx) => {
    const pct = (Number(count) / total) * 100;
    const cls = `d${(idx % 6) + 1}`;
    bar.append(el("span", {
      class: `dist-seg ${cls}`,
      style: `flex-grow:${Number(count)}`,
      title: `${k}: ${count} (${pct.toFixed(1)}%)`,
    }));
    legend.append(el("span", { class: "dist-item num" },
      el("span", { class: `dist-swatch ${cls}` }),
      el("span", { class: "mono" }, k),
      el("span", {}, fmtInt(count)),
    ));
  });

  return el("div", { class: "dist" },
    el("div", { class: "dist-head" },
      el("span", {}, title),
      el("span", { class: "num" }, t("insp.dtypeTotal", { n: fmtInt(total) })),
    ),
    bar,
    legend,
  );
}

async function runInspect(pathOverride) {
  const p = cleanPathInput(pathOverride ?? $("src-path")?.value ?? "");
  if (!p) return;
  state.srcPath = p;
  if ($("src-path")) $("src-path").value = p;
  state.inspectBusy = true;
  state.inspectError = null;
  state.inspectNotice = null;
  renderInspector();
  renderQuickModels();

  try {
    const info = await api.inspectModel(p);
    state.inspect = info;
    state.level = Number(info.recommended_level ?? 2);
    state.outPathCustom = false;
    syncSuggestedOutPath();
    renderLevels();
    syncAdvancedControls();
    scheduleCliPreview();
  } catch (err) {
    state.inspect = null;
    state.inspectError = formatApiError(err);
    renderLevels();
  } finally {
    state.inspectBusy = false;
    renderInspector();
    syncOutHint();
    updateRunState();
  }
}

/* ==================== STEP 2: DEGRADATION LEVELS ==================== */
function strategyKey(est) {
  if (!est) return null;
  const s = est.effective_strategy;
  return s in STRATEGY_TONE ? s : "requant";
}

function renderLevels() {
  const grid = $("level-grid");
  const noteHost = $("level-note");
  if (!grid || !noteHost) return;
  grid.replaceChildren();
  noteHost.replaceChildren();

  const info = state.inspect;
  const modality = info?.modality || "llm";
  const recLv = info ? Number(info.recommended_level) : null;
  const inputMib = Number(info?.file_size_mib || 0);
  const descPrefix = modality === "gaussian_splat_3d"
    ? "lv.gs"
    : ((modality === "diffusion_image" || modality === "diffusion_lm") ? "lv.diff" : "lv");

  for (let lv = 0; lv <= 4; lv += 1) {
    const selected = state.level === lv;
    const est = info?.level_estimates?.[String(lv)] || null;
    const sKey = strategyKey(est);

    let estBlock;
    if (est) {
      const sizeMib = est.size_preserving ? inputMib : Number(est.estimated_size_mib);
      const ratio = inputMib > 0 ? Math.min(1, Math.max(0, sizeMib / inputMib)) : 0;
      const pct = Math.round(ratio * 100);
      const mibLabel = est.size_preserving
        ? t("s2.sameSize")
        : `~${fmtNum(est.estimated_size_mib, est.estimated_size_mib < 10 ? 1 : 0)} MiB`;
      estBlock = el("span", { class: "level-est" },
        el("span", { class: "level-figs" },
          el("span", { class: "level-bpw" }, `${fmtNum(est.recommended_bpw, 2)} bpw`),
          el("span", { class: "level-mib" }, mibLabel),
        ),
        el("span", { class: "meter", title: t("s2.footprint", { pct }) },
          el("span", { class: "meter-fill", style: `--v:${ratio.toFixed(4)}` }),
        ),
      );
    } else {
      estBlock = el("span", { class: "level-est" }, el("span", { class: "level-pending" }, t("s2.estPending")));
    }

    const card = el("button", {
      type: "button",
      class: "level-card",
      role: "radio",
      "aria-checked": String(selected),
      tabindex: selected ? "0" : "-1",
      dataset: { level: String(lv) },
      onClick: () => selectLevel(lv),
      onKeydown: (e) => {
        const map = { ArrowRight: lv + 1, ArrowDown: lv + 1, ArrowLeft: lv + 4, ArrowUp: lv + 4, Home: 0, End: 4 };
        if (e.key in map) {
          e.preventDefault();
          selectLevel(map[e.key] % 5, true);
        }
      },
    },
      el("span", { class: "level-top" },
        el("span", { class: "level-code" }, `Level ${lv}`),
        recLv === lv ? badge("badge-neutral", t("s2.recommended")) : null,
      ),
      el("span", { class: "level-title" }, t(`lv.${lv}.name`)),
      el("span", { class: "level-desc" }, t(`${descPrefix}.${lv}.desc`)),
      el("span", { class: "level-strategy" }, sKey ? badge(STRATEGY_TONE[sKey], t(`strategy.${sKey}`)) : null),
      estBlock,
    );
    grid.append(card);
  }

  if (modality === "gaussian_splat_3d") {
    noteHost.append(callout(null, "info", null, t("s2.noteGs")));
  } else if (modality === "diffusion_image" || modality === "diffusion_lm") {
    noteHost.append(callout(null, "info", null, t("s2.noteDiff")));
  } else if (info && info.format !== "gguf") {
    noteHost.append(callout(null, "info", null, t("s2.noteNonGguf")));
  } else if (info?.composable_mode && state.level === 0) {
    noteHost.append(callout("warn", "info", null, t("s2.noteComposableL0")));
  }
}

function selectLevel(lv, focus = false) {
  state.level = lv;
  if (!state.outPathCustom) syncSuggestedOutPath();
  renderLevels();
  syncOutHint();
  syncAdvancedControls();
  scheduleCliPreview();
  updateRunState();
  if (focus) document.querySelector(`.level-card[data-level="${lv}"]`)?.focus();
}

/* ==================== STEP 3: OUTPUT & ADVANCED PARAMETERS ==================== */
function syncSuggestedOutPath() {
  const map = state.inspect?.recommended_output_paths;
  if (map && map[String(state.level)]) {
    let out = map[String(state.level)];
    if (state.inspect?.modality === "gaussian_splat_3d") {
      if (state.cfg.storage_mode === "ply" && out.toLowerCase().endsWith(".vgs")) {
        out = `${out.slice(0, -4)}.ply`;
      } else if (state.cfg.storage_mode === "vgs" && out.toLowerCase().endsWith(".ply")) {
        out = `${out.slice(0, -4)}.vgs`;
      }
    }
    state.outPath = out;
    if ($("out-path")) $("out-path").value = state.outPath;
  }
}

function syncOutHint() {
  const hint = $("out-hint");
  const input = $("out-path");
  if (!hint) return;
  const same = samePath();
  input?.setAttribute("aria-invalid", String(same));
  if (same) {
    hint.dataset.tone = "fail";
    hint.textContent = t("s3.samePath");
    return;
  }
  delete hint.dataset.tone;
  if (!state.inspect) hint.textContent = t("s3.outHintDefault");
  else if (state.outPathCustom) hint.textContent = t("s3.outHintCustom");
  else hint.textContent = t("s3.outHintAuto", { fmt: KIND_LABEL[state.inspect.format] || String(state.inspect.format || "").toUpperCase() });
}

function buildPayload() {
  return {
    src_path: state.srcPath.trim(),
    out_path: state.outPath.trim(),
    level: state.level,
    ...state.cfg,
  };
}

function countCustomOverrides() {
  let n = 0;
  for (const [k, def] of Object.entries(DEFAULTS)) {
    const cur = state.cfg[k];
    const diff = Array.isArray(cur) ? JSON.stringify(cur) !== JSON.stringify(def) : cur !== def;
    document.querySelector(`.field[data-field="${k}"]`)?.classList.toggle("is-custom", diff);
    if (diff) n += 1;
  }
  const b = $("adv-count");
  if (b) {
    b.textContent = n === 0 ? t("adv.countZero") : t("adv.countN", { n });
    b.className = n === 0 ? "badge badge-neutral num" : "badge badge-accent num";
  }
  const reset = $("adv-reset");
  if (reset) reset.disabled = n === 0;
}

function syncAdvancedControls() {
  const c = state.cfg;

  const bpwAuto = c.target_bpw === null;
  const recBpw = state.inspect?.level_estimates?.[String(state.level)]?.recommended_bpw ?? 4.7;
  const bpwVal = bpwAuto ? Math.min(8.5, Math.max(3.0, Number(recBpw))) : c.target_bpw;
  $("f-target_bpw_auto").checked = bpwAuto;
  $("f-target_bpw_range").disabled = bpwAuto;
  $("f-target_bpw").disabled = bpwAuto;
  $("f-target_bpw_range").value = String(bpwVal);
  $("f-target_bpw").value = bpwAuto ? "" : String(c.target_bpw);
  $("f-target_bpw").placeholder = Number(bpwVal).toFixed(2);

  const setVal = (id, v) => {
    const node = $(id);
    if (node) node.value = v === null || v === undefined ? "" : String(v);
  };
  setVal("f-storage_mode", c.storage_mode ?? "auto");
  setVal("f-dynamic_quant", c.dynamic_quant ?? "off");
  setVal("f-max_spectral_bound", c.max_spectral_bound);
  setVal("f-speed_gain_pct", c.speed_gain_pct);
  setVal("f-pp_weight", c.pp_weight);
  setVal("f-speed_mode", c.speed_mode ?? "");
  setVal("f-emb_min_bpw", c.emb_min_bpw);
  setVal("f-alignment", c.alignment);

  setVal("f-calib_mode", c.calib_mode);
  $("calib-file-field").hidden = c.calib_mode !== "file";
  $("calib-mode-hint").textContent = t(`p.calib_mode.hint.${c.calib_mode}`);
  setVal("f-calib_file", c.calib_file ?? "");
  setVal("f-fair_kappa_max", c.fair_kappa_max);
  setVal("f-fair_fisher_floor", c.fair_fisher_floor);
  setVal("f-seed", c.seed);
  setVal("f-n_calib_seqs", c.n_calib_seqs);
  setVal("f-n_fisher_seqs", c.n_fisher_seqs);
  setVal("f-n_val_seqs", c.n_val_seqs);
  setVal("f-seq_len", c.seq_len);

  const qAuto = c.candidate_qtypes === null;
  $("f-candidate_qtypes_auto").checked = qAuto;
  const qHost = $("f-candidate_qtypes");
  qHost.replaceChildren();
  const activeSet = new Set(c.candidate_qtypes || ALL_QTYPES);
  for (const qt of ALL_QTYPES) {
    qHost.append(el("button", {
      type: "button",
      class: "chip mono",
      disabled: qAuto,
      "aria-pressed": String(!qAuto && activeSet.has(qt)),
      onClick: () => {
        const cur = new Set(state.cfg.candidate_qtypes || ALL_QTYPES);
        if (cur.has(qt)) {
          if (cur.size > 1) cur.delete(qt);
        } else {
          cur.add(qt);
        }
        state.cfg.candidate_qtypes = ALL_QTYPES.filter((x) => cur.has(x));
        syncAdvancedControls();
        scheduleCliPreview();
        document.querySelector(`#f-candidate_qtypes .chip:nth-child(${ALL_QTYPES.indexOf(qt) + 1})`)?.focus();
      },
    }, qt));
  }

  $("f-enable_vo_cayley").checked = Boolean(c.enable_vo_cayley);
  $("f-enable_e2e_polish").checked = Boolean(c.enable_e2e_polish);
  $("f-e2e_polish_steps").disabled = !c.enable_e2e_polish;
  setVal("f-e2e_polish_steps", c.e2e_polish_steps);
  $("f-use_cuda_fused").checked = Boolean(c.use_cuda_fused);
  $("f-enable_sibling_comp").checked = Boolean(c.enable_sibling_comp);
  $("f-enable_quad_perm").checked = Boolean(c.enable_quad_perm);

  const setTri = (name, val) => {
    const target = val === null ? "auto" : (val ? "on" : "off");
    for (const r of document.querySelectorAll(`input[name="${name}"]`)) r.checked = r.value === target;
  };
  setTri("f-enable_block_cayley", c.enable_block_cayley);
  setTri("f-preserve_codes", c.preserve_codes);

  for (const r of document.querySelectorAll('input[name="f-verify_mode"]')) r.checked = r.value === c.verify_mode;
  $("verify-mode-hint").textContent = t(`p.verify_mode.hint.${c.verify_mode}`);
  setVal("f-spec_out", c.spec_out ?? "");
  setVal("f-json_out", c.json_out ?? "");

  countCustomOverrides();
}

function wireAdvancedControls() {
  const numOrNull = (val) => {
    const s = String(val ?? "").trim();
    if (s === "") return null;
    const n = Number(s);
    return Number.isFinite(n) ? n : null;
  };
  const intOrNull = (val) => {
    const n = numOrNull(val);
    return n === null ? null : Math.trunc(n);
  };
  const changed = () => {
    countCustomOverrides();
    scheduleCliPreview();
  };

  $("f-target_bpw_auto").addEventListener("change", (e) => {
    if (e.target.checked) {
      state.cfg.target_bpw = null;
    } else {
      const fallback = state.inspect?.level_estimates?.[String(state.level)]?.recommended_bpw ?? 4.7;
      state.cfg.target_bpw = Number(Math.min(8.5, Math.max(3.0, fallback)).toFixed(2));
    }
    syncAdvancedControls();
    scheduleCliPreview();
  });

  $("f-target_bpw_range").addEventListener("input", (e) => {
    state.cfg.target_bpw = Number(e.target.value);
    $("f-target_bpw").value = String(state.cfg.target_bpw);
    changed();
  });

  $("f-target_bpw").addEventListener("input", (e) => {
    const v = numOrNull(e.target.value);
    if (v !== null) {
      state.cfg.target_bpw = v;
      $("f-target_bpw_range").value = String(Math.min(8.5, Math.max(3.0, v)));
      changed();
    }
  });

  const bindFloat = (id, key) => $(id).addEventListener("input", (e) => {
    state.cfg[key] = numOrNull(e.target.value);
    changed();
  });
  const bindInt = (id, key, defVal) => $(id).addEventListener("input", (e) => {
    const v = intOrNull(e.target.value);
    state.cfg[key] = v === null ? defVal : v;
    changed();
  });
  const bindStr = (id, key) => $(id).addEventListener("input", (e) => {
    state.cfg[key] = e.target.value.trim() || null;
    changed();
  });
  const bindCheck = (id, key, offValue = false) => $(id).addEventListener("change", (e) => {
    state.cfg[key] = e.target.checked ? true : offValue;
    changed();
  });

  bindFloat("f-max_spectral_bound", "max_spectral_bound");
  bindFloat("f-speed_gain_pct", "speed_gain_pct");
  bindFloat("f-pp_weight", "pp_weight");
  bindFloat("f-emb_min_bpw", "emb_min_bpw");

  $("f-storage_mode")?.addEventListener("change", (e) => {
    state.cfg.storage_mode = e.target.value || "auto";
    if (!state.outPathCustom) syncSuggestedOutPath();
    syncOutHint();
    changed();
  });
  $("f-dynamic_quant")?.addEventListener("change", (e) => {
    state.cfg.dynamic_quant = e.target.value || "off";
    changed();
  });
  $("f-speed_mode").addEventListener("change", (e) => {
    state.cfg.speed_mode = e.target.value || null;
    changed();
  });
  $("f-alignment").addEventListener("change", (e) => {
    state.cfg.alignment = Number(e.target.value) || 256;
    changed();
  });
  $("f-candidate_qtypes_auto").addEventListener("change", (e) => {
    state.cfg.candidate_qtypes = e.target.checked ? null : [...ALL_QTYPES];
    syncAdvancedControls();
    scheduleCliPreview();
  });
  $("f-calib_mode").addEventListener("change", (e) => {
    state.cfg.calib_mode = e.target.value;
    syncAdvancedControls();
    scheduleCliPreview();
    updateRunState();
  });
  bindStr("f-calib_file", "calib_file");

  $("f-fair_kappa_max").addEventListener("input", (e) => {
    state.cfg.fair_kappa_max = numOrNull(e.target.value) ?? DEFAULTS.fair_kappa_max;
    changed();
  });
  $("f-fair_fisher_floor").addEventListener("input", (e) => {
    state.cfg.fair_fisher_floor = numOrNull(e.target.value) ?? DEFAULTS.fair_fisher_floor;
    changed();
  });

  bindInt("f-seed", "seed", DEFAULTS.seed);
  bindInt("f-n_calib_seqs", "n_calib_seqs", DEFAULTS.n_calib_seqs);
  bindInt("f-n_fisher_seqs", "n_fisher_seqs", DEFAULTS.n_fisher_seqs);
  bindInt("f-n_val_seqs", "n_val_seqs", DEFAULTS.n_val_seqs);
  bindInt("f-seq_len", "seq_len", DEFAULTS.seq_len);

  bindCheck("f-enable_vo_cayley", "enable_vo_cayley");
  bindCheck("f-use_cuda_fused", "use_cuda_fused");
  bindCheck("f-enable_sibling_comp", "enable_sibling_comp", null);
  bindCheck("f-enable_quad_perm", "enable_quad_perm", null);
  $("f-enable_e2e_polish").addEventListener("change", (e) => {
    state.cfg.enable_e2e_polish = e.target.checked;
    syncAdvancedControls();
    scheduleCliPreview();
  });
  $("f-e2e_polish_steps").addEventListener("input", (e) => {
    state.cfg.e2e_polish_steps = intOrNull(e.target.value);
    changed();
  });

  const bindTri = (name, key) => {
    for (const r of document.querySelectorAll(`input[name="${name}"]`)) {
      r.addEventListener("change", (e) => {
        if (!e.target.checked) return;
        const v = e.target.value;
        state.cfg[key] = v === "auto" ? null : v === "on";
        changed();
      });
    }
  };
  bindTri("f-enable_block_cayley", "enable_block_cayley");
  bindTri("f-preserve_codes", "preserve_codes");

  for (const r of document.querySelectorAll('input[name="f-verify_mode"]')) {
    r.addEventListener("change", (e) => {
      if (!e.target.checked) return;
      state.cfg.verify_mode = e.target.value;
      $("verify-mode-hint").textContent = t(`p.verify_mode.hint.${state.cfg.verify_mode}`);
      changed();
    });
  }
  bindStr("f-spec_out", "spec_out");
  bindStr("f-json_out", "json_out");

  $("adv-reset").addEventListener("click", () => {
    state.cfg = { ...DEFAULTS };
    syncAdvancedControls();
    scheduleCliPreview();
    updateRunState();
  });
}

function scheduleCliPreview() {
  clearTimeout(cliTimer);
  cliTimer = setTimeout(refreshCliPreview, 140);
}

async function refreshCliPreview() {
  const payload = buildPayload();
  try {
    state.cliResult = await api.previewCli({
      ...payload,
      src_path: payload.src_path || "<input_model>",
      out_path: payload.out_path || "<output_model>",
    });
    state.cliError = null;
  } catch (err) {
    state.cliError = formatApiError(err);
  }
  renderCliPreview();
  updateRunState();
}

function renderCliPreview() {
  const pre = $("cli-preview");
  const notes = $("cli-notes");
  if (!pre || !notes) return;
  notes.replaceChildren();
  pre.textContent = state.cliResult?.command || "python src/verifopt_cli.py optimize --src <input_model> --out <output_model>";

  if (state.cliError) {
    notes.append(el("p", { class: "hint", dataset: { tone: "fail" } }, t("cli.invalid", { msg: state.cliError })));
    return;
  }
  const sdkOnly = state.cliResult?.sdk_only || [];
  if (sdkOnly.length > 0) {
    notes.append(el("p", { class: "hint", dataset: { tone: "warn" } }, t("cli.sdkOnlyNote", { items: sdkOnly.join(", ") })));
  }
}

function updateRunState() {
  const btn = $("run-btn");
  const hint = $("run-hint");
  if (!btn || !hint) return;
  const running = state.activeJob && (state.activeJob.status === "running" || state.activeJob.status === "queued");
  let msg = t("run.ready");
  let tone = null;

  if (running) msg = t("run.running");
  else if (!state.srcPath.trim() || !state.outPath.trim()) msg = t("run.needPaths");
  else if (samePath()) [msg, tone] = [t("s3.samePath"), "fail"];
  else if (state.cliError) [msg, tone] = [state.cliError, "fail"];

  btn.disabled = msg !== t("run.ready");
  hint.textContent = msg;
  if (tone) hint.dataset.tone = tone;
  else delete hint.dataset.tone;
}

/* ==================== STEP 4: LIVE MONITOR ==================== */
async function startOptimization() {
  $("run-btn").disabled = true;
  try {
    const job = await api.createJob(buildPayload());
    attachJob(job);
    refreshJobs();
    scrollToEl($("step-4"));
  } catch (err) {
    toast(formatApiError(err), "fail");
    updateRunState();
  }
}

function refreshAfterJobChange() {
  renderMonitor();
  renderCertificate();
  updateRunState();
  refreshJobs();
}

function attachJob(job) {
  if (state.sse) {
    state.sse.close();
    state.sse = null;
  }
  if (state.activeJob?.job_id !== job.job_id) state.monPct = null;
  state.activeJob = { ...job, logs: Array.isArray(job.logs) ? [...job.logs] : [] };
  renderMonitor();
  renderCertificate();
  updateRunState();

  if (job.status !== "queued" && job.status !== "running") return;
  const mine = () => state.activeJob && state.activeJob.job_id === job.job_id;
  state.sse = api.subscribeJobEvents(job.job_id, {
    onProgress: (ev) => {
      if (!mine()) return;
      Object.assign(state.activeJob, { status: "running", progress: ev, progress_pct: ev.pct, stage: ev.stage });
      if (ev.elapsed_s !== undefined) state.activeJob.elapsed_s = ev.elapsed_s;
      state.activeJob.logs.push(`[${fmtNum(ev.pct, 1)}%] ${ev.stage_label || ev.stage || ""}: ${ev.message || ""}`);
      renderMonitor();
    },
    onLog: (ev) => {
      if (!mine()) return;
      if (ev.line) state.activeJob.logs.push(ev.line);
      renderMonitor();
    },
    onComplete: (ev) => {
      if (!mine()) return;
      if (ev.job) state.activeJob = ev.job;
      else state.activeJob.status = "succeeded";
      state.sse = null;
      refreshAfterJobChange();
      toast(t("mon.status.succeeded"), "pass");
    },
    onCancelled: (ev) => {
      if (!mine()) return;
      Object.assign(state.activeJob, ev.job || {}, { status: "cancelled" });
      state.sse = null;
      refreshAfterJobChange();
    },
    onError: (ev) => {
      if (!mine()) return;
      Object.assign(state.activeJob, ev.job || {}, {
        status: "failed",
        error: ev.error || ev.job?.error || t("err.internal_error"),
        traceback: ev.traceback || null,
      });
      state.sse = null;
      refreshAfterJobChange();
      toast(t("mon.status.failed"), "fail");
    },
    onStreamClosed: async () => {
      state.sse = null;
      try {
        const latest = await api.getJob(job.job_id);
        if (mine()) state.activeJob = latest;
        refreshAfterJobChange();
      } catch { /* server gone: keep last known state */ }
    },
  });
}

function stageOrderForJob(job) {
  const st = job.progress?.stage || job.stage || "";
  if (st === "gauge_v3") return LOSSLESS_STAGES;
  if (st === "denoise") return DENOISE_STAGES;
  if (job.level === 0 && job.config?.preserve_codes) return DENOISE_STAGES;
  return DEFAULT_STAGES;
}

async function cancelActiveJob(jobId) {
  try {
    const s = await api.cancelJob(jobId);
    if (state.activeJob && state.activeJob.job_id === jobId) {
      Object.assign(state.activeJob, s, { cancel_requested: true });
      renderMonitor();
    }
  } catch (err) {
    toast(formatApiError(err), "fail");
  }
}

function renderMonitor() {
  const root = $("monitor");
  if (!root) return;
  const hadFocus = document.activeElement?.id === "mon-cancel";
  root.replaceChildren();

  const job = state.activeJob;
  const running = Boolean(job && (job.status === "queued" || job.status === "running"));
  const step4 = $("step-4");
  step4?.classList.toggle("is-active", running);
  step4?.classList.toggle("is-done", job?.status === "succeeded");

  if (!job) {
    root.append(el("div", { class: "empty-state" }, el("p", {}, t("s4.idle"))));
    return;
  }

  const pct = job.status === "succeeded" ? 100 : Math.min(100, Math.max(0, Number(job.progress?.pct ?? job.progress_pct ?? 0)));
  const stages = stageOrderForJob(job);
  const curStage = job.status === "succeeded" ? "done" : (job.progress?.stage || job.stage || "inspect");
  const curIdx = Math.max(0, stages.indexOf(curStage));
  const logs = job.logs || [];

  const prev = state.monPct?.id === job.job_id ? state.monPct.v : 0;
  const fill = el("div", { class: "prog-fill", dataset: { status: job.status }, style: `transform:scaleX(${prev})` });

  const stepper = el("ol", { class: "stepper", "aria-label": t("mon.progress") },
    ...stages.map((st, idx) => {
      const done = job.status === "succeeded" || idx < curIdx;
      const now = !done && idx === curIdx && running;
      return el("li", { class: done ? "is-done" : (now ? "is-now" : null), "aria-current": now ? "step" : null },
        done ? svgIcon("check", "icon icon-sm") : null,
        t(`stage.${st}`),
      );
    }),
  );

  const logBox = el("pre", { class: "log-box", tabindex: "0" }, logs.length ? logs.slice(-300).join("\n") : t("mon.logEmpty"));
  const log = el("details", { class: "log", open: state.logOpen },
    el("summary", {},
      svgIcon("chevron-right", "icon disclosure"),
      t("mon.log"),
      el("span", { class: "log-count num" }, t("mon.logCount", { n: fmtInt(logs.length) })),
    ),
    logBox,
  );
  log.addEventListener("toggle", () => {
    state.logOpen = log.open;
    if (log.open) logBox.scrollTop = logBox.scrollHeight;
  });

  const cancelBtn = running
    ? el("button", {
        type: "button",
        id: "mon-cancel",
        class: "btn btn-danger btn-sm",
        disabled: job.cancel_requested,
        onClick: () => cancelActiveJob(job.job_id),
      }, svgIcon("stop", "icon icon-sm"), job.cancel_requested ? t("mon.cancelling") : t("mon.cancel"))
    : null;

  root.append(
    el("div", { class: "panel" },
      el("div", { class: "panel-section mon-head" },
        el("div", { class: "mon-title" },
          badge(STATUS_TONE[job.status] || "badge-neutral", t(`mon.status.${job.status}`)),
          el("span", { class: "mon-model", title: job.src_path }, job.model_name || baseName(job.src_path)),
          badge("badge-neutral num", `Level ${job.level}`),
          el("span", { class: "mon-id mono" }, t("mon.jobId", { id: job.job_id })),
        ),
        el("div", { class: "mon-meta" },
          el("span", { class: "mon-pct" }, `${fmtNum(pct, 1)}%`),
          el("span", {}, t("mon.elapsed", { s: fmtSec(job.progress?.elapsed_s ?? job.elapsed_s) })),
          job.progress?.eta_s != null && running ? el("span", {}, t("mon.eta", { s: fmtSec(job.progress.eta_s) })) : null,
          cancelBtn,
        ),
      ),
      el("div", { class: "panel-section mon-progress" },
        el("div", {
          class: "prog-track",
          role: "progressbar",
          "aria-label": t("mon.progress"),
          "aria-valuenow": String(Math.round(pct)),
          "aria-valuemin": "0",
          "aria-valuemax": "100",
        }, fill),
        stepper,
        job.progress?.message ? el("p", { class: "mon-msg" }, job.progress.message) : null,
      ),
      job.error
        ? el("div", { class: "panel-section" },
            note(job.status === "cancelled" ? "warn" : "fail", "alert", job.error,
              job.traceback ? el("pre", { class: "code" }, job.traceback) : null),
          )
        : null,
      el("div", { class: "panel-section" }, log),
    ),
  );

  if (log.open) logBox.scrollTop = logBox.scrollHeight;
  // Start from the previous fill, flush style, then move: the bar glides instead of jumping.
  void fill.offsetWidth;
  fill.style.transform = `scaleX(${(pct / 100).toFixed(4)})`;
  state.monPct = { id: job.job_id, v: (pct / 100).toFixed(4) };
  if (hadFocus) $("mon-cancel")?.focus();
}

/* ==================== CERTIFICATE (shared: optimize, verify, history) ==================== */
function buildHashList(hashes) {
  return el("dl", { class: "hash-list" },
    ...hashes.flatMap((h) => [
      el("dt", {}, h.k),
      el("dd", {},
        el("span", { class: "hash-v mono", title: h.v }, h.v),
        copyButton(h.v),
      ),
    ]),
  );
}

function buildCertificate({ ok, verdict, subtitle, tags = [], facts = [], hashes = [], extra = [], actions = [], raw = null }) {
  const okAttr = ok === "skip" ? "skip" : String(Boolean(ok));
  const icon = ok === true ? "shield" : "alert";
  return el("article", { class: "panel cert", dataset: { ok: okAttr }, "aria-label": t("cert.title") },
    el("header", { class: "panel-section cert-head" },
      el("div", { class: "cert-verdict" },
        svgIcon(icon, "icon icon-lg"),
        el("div", {},
          el("h3", {}, verdict),
          subtitle ? el("p", { class: "cert-sub" }, subtitle) : null,
        ),
      ),
      tags.length ? el("div", { class: "cert-tags" }, ...tags) : null,
    ),
    el("div", { class: "panel-section" }, buildFacts(facts, true)),
    hashes.length
      ? el("div", { class: "panel-section" }, el("h4", { class: "section-title" }, t("cert.hashes")), buildHashList(hashes))
      : null,
    ...extra.filter(Boolean).map((x) => el("div", { class: "panel-section" }, x)),
    actions.length ? el("div", { class: "panel-section cert-actions" }, ...actions) : null,
    raw
      ? el("div", { class: "panel-section" },
          el("details", { class: "subdetails" },
            el("summary", {}, svgIcon("chevron-right", "icon disclosure"), t("cert.rawJson")),
            el("pre", { class: "code" }, JSON.stringify(raw, null, 2)),
          ),
        )
      : null,
  );
}

function why3Fact(cert = {}) {
  const total = cert.why3_valid_vcs ?? state.sysinfo?.why3?.total_valid ?? 2057;
  const axioms = cert.why3_axioms ?? state.sysinfo?.why3?.axioms ?? 0;
  return { k: t("cert.why3"), v: t("tele.why3Val", { total: fmtInt(total), axioms }), tone: axioms === 0 ? "pass" : "warn" };
}

function layoutFact(layout) {
  if (!layout) return { k: t("cert.layout"), v: t("cert.layoutNa") };
  return layout.layout_ok
    ? { k: t("cert.layout"), v: t("cert.layoutOk", { n: layout.n_tensors ?? "?" }), tone: "pass" }
    : { k: t("cert.layout"), v: t("cert.layoutFail"), tone: "fail" };
}

function jobCertificate(job) {
  const res = job.result || {};
  const certMeta = res.certificate || res.v12_certificate || {};
  const modality = res.modality || job.modality || "llm";
  const dq = res.disk_quant_audit || null;
  const de = res.disk_exact_verification || null;
  const rustCert = de || dq || null;
  const skipped = Boolean(dq?.skipped) || job.config?.verify_mode === "off";
  const rustOk = rustCert ? Boolean(rustCert.global_ok) : Boolean(res.why3_cert_valid ?? true);
  const ok = skipped ? "skip" : rustOk;
  const checker = de ? "disk-exact" : (dq ? "disk-quant" : (modality === "llm" ? null : modality));

  const inMib = Number(job.input_size_mib || res.input_mib || 0);
  const outMib = Number(res.output_mib || 0);
  const deltaPct = inMib > 0 ? ((outMib - inMib) / inMib) * 100 : null;
  const sizeStr = inMib > 0 && outMib > 0
    ? `${fmtNum(inMib, 1)} → ${fmtNum(outMib, 1)} MiB (${deltaPct >= 0 ? "+" : ""}${fmtNum(deltaPct, 1)}%)`
    : `${fmtNum(outMib, 2)} MiB`;

  let spectral = { k: t("cert.spectral"), v: "—" };
  if (res.exact_zero_error) {
    spectral = { k: t("cert.spectral"), v: t("cert.exactZero"), tone: "pass" };
  } else if (certMeta.zero_weight_code_changes || res.zero_weight_code_changes) {
    spectral = { k: t("cert.spectral"), v: t("cert.zeroFlip"), tone: "pass" };
  } else if (res.spectral_bounds_summary) {
    const sb = res.spectral_bounds_summary;
    spectral.v = t("cert.spectralVal", { dh: fmtNum(sb.measured_final_rel_dh_pct, 2), rho: fmtNum(sb.mean_rho_emp, 3) });
  }

  const facts = [
    why3Fact(certMeta),
    spectral,
    { k: t("cert.achievedBpw"), v: res.achieved_bpw != null ? fmtNum(res.achieved_bpw, 3) : "—" },
    { k: t("cert.sizeDelta"), v: sizeStr },
    { k: t("cert.elapsed"), v: fmtSec(res.total_elapsed_s ?? job.elapsed_s) },
  ];
  if (res.compression_ratio != null && modality !== "llm") {
    facts.push({ k: t("cert.compression"), v: `${fmtNum(res.compression_ratio, 2)}×`, tone: res.compression_ratio >= 1.5 ? "pass" : null });
  }
  if (modality === "gaussian_splat_3d") {
    if (res.spatial_locality_reduction_pct != null) {
      facts.push({ k: t("cert.locality"), v: `-${fmtNum(res.spatial_locality_reduction_pct, 1)}%`, tone: "pass" });
    }
    if (res.max_pos_err != null) {
      facts.push({ k: t("cert.maxPosErr"), v: fmtNum(res.max_pos_err, 5) });
    }
    if (res.max_rot_mat_err != null) {
      facts.push({ k: t("cert.maxRotErr"), v: fmtNum(res.max_rot_mat_err, 5) });
    }
  } else {
    facts.push(layoutFact(res.layout_audit));
  }

  const fc = res.fairness_certificate;
  if (fc) {
    facts.push(
      { k: t("cert.fairness"), v: fc.calib_mode || "fair_intrinsic" },
      { k: t("cert.kappa"), v: `${fmtNum(fc.observed_max_kappa_fair, 1)} ≤ ${fmtNum(fc.fair_kappa_max_target, 0)}`, tone: fc.kappa_bound_satisfied ? "pass" : "warn" },
      { k: t("cert.fisher"), v: `${fmtNum(fc.observed_min_fisher_ratio, 4)} ≥ ${fmtNum(fc.fair_fisher_floor_tau, 2)}`, tone: fc.fisher_floor_satisfied ? "pass" : "warn" },
    );
  }

  const hashes = [];
  if (rustCert?.src_merkle_sha256) hashes.push({ k: t("cert.srcHash"), v: rustCert.src_merkle_sha256 });
  if (rustCert?.dst_merkle_sha256) hashes.push({ k: t("cert.dstHash"), v: rustCert.dst_merkle_sha256 });
  if (!hashes.length && res.sha256) hashes.push({ k: t("cert.dstHash"), v: res.sha256 });

  const dist = res.mckp?.distribution || res.distribution || res.bit_histogram || res.bit_allocation || null;
  const tagList = [
    modality === "llm" ? badge("badge-neutral", "Rust Zero-TCB") : badge("badge-accent", t(`mod.${modality}`)),
    checker ? badge("badge-neutral mono", checker) : null,
  ].filter(Boolean);

  return buildCertificate({
    ok,
    verdict: skipped ? t("cert.skipped") : (rustOk ? t("cert.pass") : t("cert.fail")),
    subtitle: `${job.model_name || baseName(job.src_path)}, Level ${job.level}`,
    tags: tagList,
    facts,
    hashes,
    extra: [dist ? buildDistribution(dist, t("cert.allocTitle")) : null],
    actions: [
      el("a", {
        class: "btn",
        href: api.certificateUrl(job.job_id),
        download: `verifopt_certificate_${job.job_id}.json`,
      }, svgIcon("download", "icon icon-sm"), t("cert.download")),
      modality === "llm"
        ? el("button", {
            type: "button",
            class: "btn",
            onClick: () => {
              $("v-src").value = job.src_path;
              $("v-dst").value = job.out_path;
              switchTab("verify", { focus: true });
            },
          }, svgIcon("shield", "icon icon-sm"), t("cert.reverify"))
        : null,
    ].filter(Boolean),
  });
}

function renderCertificate() {
  const root = $("certificate");
  if (!root) return;
  root.replaceChildren();
  const job = state.activeJob;
  if (job && job.status === "succeeded" && job.result) root.append(jobCertificate(job));
}

/* ==================== VERIFY TAB ==================== */
function renderVerifyModeHint() {
  const mode = document.querySelector('input[name="v-mode"]:checked')?.value || "auto";
  const hint = $("v-mode-hint");
  if (hint) hint.textContent = t(`v.modeHint.${mode}`);
}

async function runVerify(e) {
  e.preventDefault();
  const src = cleanPathInput($("v-src").value);
  const dst = cleanPathInput($("v-dst").value);
  if (!src || !dst) {
    $("v-hint").textContent = t("v.needPaths");
    $("v-hint").dataset.tone = "fail";
    return;
  }
  delete $("v-hint").dataset.tone;
  const mode = document.querySelector('input[name="v-mode"]:checked')?.value || "auto";
  const threads = Math.max(1, Math.min(512, Number($("v-threads").value) || 16));
  state.verifyBusy = true;
  state.verifyError = null;
  state.verifyResult = null;
  $("v-run").disabled = true;
  $("v-hint").textContent = t("v.running");
  renderVerifyResult();

  try {
    state.verifyResult = await api.verifyModel({
      src_path: src,
      dst_path: dst,
      mode,
      spec_path: cleanPathInput($("v-spec").value) || null,
      vcert_path: cleanPathInput($("v-vcert").value) || null,
      threads,
    });
  } catch (err) {
    state.verifyError = formatApiError(err);
  } finally {
    $("v-hint").textContent = "";
    state.verifyBusy = false;
    $("v-run").disabled = false;
    renderVerifyResult();
  }
}

function renderVerifyResult() {
  const root = $("verify-result");
  if (!root) return;
  root.replaceChildren();

  if (state.verifyError) {
    root.append(callout("fail", "alert", null, state.verifyError));
    return;
  }
  const r = state.verifyResult;
  if (!r) return;

  const rc = r.rust_certificate || {};
  const checked = rc.elements_verified != null
    ? t("v.elems", { n: fmtInt(rc.elements_verified) })
    : (rc.checked != null ? `${fmtInt(rc.checked)} / ${rc.total_quant != null ? fmtInt(rc.total_quant) : "?"}` : "—");

  const hashes = [];
  if (rc.src_merkle_sha256) hashes.push({ k: t("cert.srcHash"), v: rc.src_merkle_sha256 });
  if (rc.dst_merkle_sha256) hashes.push({ k: t("cert.dstHash"), v: rc.dst_merkle_sha256 });

  root.append(buildCertificate({
    ok: Boolean(r.ok),
    verdict: r.ok ? t("cert.pass") : t("cert.fail"),
    subtitle: `${baseName(r.src)} → ${baseName(r.dst)}`,
    tags: [badge("badge-neutral", "Rust Zero-TCB"), badge("badge-neutral mono", r.mode || "auto")],
    facts: [
      { k: t("cert.checker"), v: r.mode || "—" },
      { k: t("v.checked"), v: checked },
      { k: t("v.verifyMs"), v: rc.verify_ms != null ? `${fmtNum(rc.verify_ms, 1)} ms` : "—" },
      layoutFact(r.layout_audit),
      why3Fact(),
    ],
    hashes,
    actions: [
      el("button", {
        type: "button",
        class: "btn",
        onClick: () => downloadJson(r, `verifopt_verify_${Date.now()}.json`),
      }, svgIcon("download", "icon icon-sm"), t("v.downloadJson")),
    ],
    raw: r,
  }));
}

/* ==================== HISTORY TAB ==================== */
async function refreshJobs() {
  try {
    state.jobs = await api.listJobs();
  } catch { /* keep prior list */ }
  $("history-count").textContent = String(state.jobs.length);
  renderHistory();
}

async function openHistoryJob(jobId) {
  state.historyJobId = jobId;
  renderHistory();
  try {
    state.historyDetail = await api.getJob(jobId);
  } catch (err) {
    state.historyDetail = null;
    toast(formatApiError(err), "fail");
  }
  renderHistoryCert();
  scrollToEl($("history-cert"));
}

function renderHistoryCert() {
  const root = $("history-cert");
  if (!root) return;
  root.replaceChildren();
  const job = state.historyDetail;
  if (!job) return;
  if (job.status === "succeeded" && job.result) {
    root.append(jobCertificate(job));
    return;
  }
  const tone = job.status === "failed" ? "fail" : (job.status === "cancelled" ? "warn" : null);
  root.append(el("div", { class: "callout", dataset: toneSet(tone) },
    el("span", { class: "note-icon" }, svgIcon(tone ? "alert" : "info")),
    el("div", { class: "note-body" },
      el("div", { class: "note-title" }, `${t(`mon.status.${job.status}`)}: ${job.model_name || baseName(job.src_path)}`),
      job.error ? el("div", {}, job.error) : null,
      el("button", {
        type: "button",
        class: "btn btn-sm",
        onClick: () => {
          attachJob(job);
          switchTab("optimize");
          scrollToEl($("step-4"));
        },
      }, t("h.monitor")),
    ),
  ));
}

function renderHistory() {
  const root = $("history-body");
  if (!root) return;
  root.replaceChildren();

  if (!state.jobs.length) {
    root.append(el("div", { class: "empty-state" },
      el("p", {}, t("h.empty")),
      el("button", { type: "button", class: "btn", onClick: () => switchTab("optimize", { focus: true }) }, t("h.emptyAction")),
    ));
    return;
  }

  const rows = state.jobs.map((j) => el("tr", { class: state.historyJobId === j.job_id ? "is-selected" : null },
    el("td", { class: "num" }, fmtTime(j.created_at)),
    el("td", { class: "t-model", title: j.src_path }, j.model_name || baseName(j.src_path)),
    el("td", { class: "num" }, `Level ${j.level}`, el("span", { class: "t-sub" }, j.level_name || "")),
    el("td", {}, badge(STATUS_TONE[j.status] || "badge-neutral", t(`mon.status.${j.status}`))),
    el("td", { class: "t-num" }, j.output_mib != null ? `${fmtNum(j.input_size_mib, 1)} → ${fmtNum(j.output_mib, 1)}` : fmtNum(j.input_size_mib, 1)),
    el("td", { class: "t-num" }, j.achieved_bpw != null ? fmtNum(j.achieved_bpw, 3) : "—"),
    el("td", { class: "t-num" }, fmtSec(j.elapsed_s)),
    el("td", {},
      el("div", { class: "t-actions" },
        el("button", {
          type: "button",
          class: "btn btn-sm",
          "aria-controls": "history-cert",
          onClick: () => openHistoryJob(j.job_id),
        }, t("h.open")),
        j.status === "succeeded"
          ? el("a", {
              class: "btn btn-sm",
              href: api.certificateUrl(j.job_id),
              download: `verifopt_certificate_${j.job_id}.json`,
              title: t("cert.download"),
              "aria-label": `${t("cert.download")}: ${j.model_name || j.job_id}`,
            }, svgIcon("download", "icon icon-sm"), "JSON")
          : null,
      ),
    ),
  ));

  root.append(
    el("div", { class: "panel table-wrap" },
      el("table", { class: "table" },
        el("thead", {}, el("tr", {},
          el("th", { scope: "col" }, t("h.colStarted")),
          el("th", { scope: "col" }, t("h.colModel")),
          el("th", { scope: "col" }, t("h.colLevel")),
          el("th", { scope: "col" }, t("h.colStatus")),
          el("th", { scope: "col", class: "t-num" }, t("h.colSize")),
          el("th", { scope: "col", class: "t-num" }, t("h.colBpw")),
          el("th", { scope: "col", class: "t-num" }, t("h.colElapsed")),
          el("th", { scope: "col", class: "t-num" }, t("h.colAction")),
        )),
        el("tbody", {}, ...rows),
      ),
    ),
  );
}

/* ==================== CROSS-PLATFORM FILE / FOLDER BROWSER ==================== */
function openBrowser(targetId, mode = "model", initialPath = "") {
  const dlg = $("fb");
  if (!dlg) return;
  state.fb.targetId = targetId;
  state.fb.mode = mode;
  state.fb.filter = mode === "model" ? "models" : (mode === "calib" ? "calib" : "all");
  state.fb.error = null;

  const titleKey = { folder: "fb.titleFolder", calib: "fb.titleCalib", file: "fb.titleFile" }[mode] || "fb.titleModel";
  $("fb-title").textContent = t(titleKey);
  $("fb-pick-current").hidden = mode !== "folder";
  $("fb-hint").textContent = mode === "folder" ? t("fb.hintFolder") : t("fb.hintModel");

  renderBrowserFilterBar();
  if (!dlg.open) dlg.showModal();

  let start = initialPath;
  if (!start) {
    const curVal = cleanPathInput($(targetId)?.value);
    if (curVal) {
      const idx = Math.max(curVal.lastIndexOf("/"), curVal.lastIndexOf("\\"));
      start = idx > 0 ? curVal.slice(0, idx) : "";
    }
  }
  loadBrowserDir(start);
}

function renderBrowserFilterBar() {
  const host = $("fb-filter");
  if (!host) return;
  host.replaceChildren();
  const opts = state.fb.mode === "calib"
    ? [{ v: "calib", k: "fb.filterCalib" }, { v: "all", k: "fb.filterAll" }]
    : [{ v: "models", k: "fb.filterModels" }, { v: "all", k: "fb.filterAll" }];
  for (const o of opts) {
    const radio = el("input", {
      type: "radio",
      name: "fb-filt",
      value: o.v,
      checked: state.fb.filter === o.v,
      onChange: () => {
        state.fb.filter = o.v;
        loadBrowserDir(state.fb.data?.current_path || "");
      },
    });
    host.append(el("label", {}, radio, el("span", {}, t(o.k))));
  }
}

async function loadBrowserDir(dirPath) {
  state.fb.busy = true;
  state.fb.error = null;
  renderBrowserBody();
  try {
    state.fb.data = await api.browse(dirPath || "", state.fb.filter);
  } catch (err) {
    if (dirPath) {
      try {
        state.fb.data = await api.browse("", state.fb.filter);
      } catch (err2) {
        state.fb.error = formatApiError(err2);
      }
    } else {
      state.fb.error = formatApiError(err);
    }
  } finally {
    state.fb.busy = false;
    renderBrowserBody();
  }
}

function buildBreadcrumbs(curPath, sep) {
  const crumbs = $("fb-crumbs");
  if (!crumbs) return;
  crumbs.replaceChildren();
  if (!curPath || curPath === "__roots__") {
    crumbs.append(el("span", { class: "crumb", "aria-current": "location" }, t("fb.roots")));
    return;
  }

  const isWinDrive = /^[A-Za-z]:[\\/]/.test(curPath);
  const parts = curPath.split(/[\\/]+/).filter(Boolean);
  let acc = "";

  if (!isWinDrive && curPath.startsWith("/")) {
    crumbs.append(el("button", { type: "button", class: "crumb", onClick: () => loadBrowserDir("/") }, "/"));
  }

  parts.forEach((seg, idx) => {
    if (idx === 0 && isWinDrive) acc = `${seg}${sep}`;
    else acc = acc ? (acc.endsWith(sep) ? `${acc}${seg}` : `${acc}${sep}${seg}`) : `${sep}${seg}`;
    const target = acc;
    if (idx > 0) crumbs.append(el("span", { class: "crumb-sep", "aria-hidden": "true" }, sep));
    crumbs.append(el("button", {
      type: "button",
      class: "crumb",
      "aria-current": idx === parts.length - 1 ? "location" : null,
      onClick: () => loadBrowserDir(target),
    }, idx === 0 && isWinDrive ? `${seg}${sep}` : seg));
  });
}

function renderBrowserBody() {
  const scHost = $("fb-shortcuts");
  const list = $("fb-list");
  const upBtn = $("fb-up");
  if (!scHost || !list) return;

  scHost.replaceChildren();
  const data = state.fb.data;
  if (data) {
    for (const sc of data.shortcuts || []) {
      scHost.append(el("button", { type: "button", class: "chip", onClick: () => loadBrowserDir(sc.path) },
        svgIcon(sc.id === "home" ? "home" : "folder", "icon icon-sm"), sc.label));
    }
    scHost.append(el("button", { type: "button", class: "chip", onClick: () => loadBrowserDir("__roots__") },
      svgIcon("drive", "icon icon-sm"), t("s1.shortcutRoots")));
    upBtn.disabled = !data.parent_path;
    buildBreadcrumbs(data.current_path, data.path_sep || pathSep());
  } else {
    upBtn.disabled = true;
  }

  list.replaceChildren();
  if (state.fb.busy) {
    list.append(el("div", { class: "empty-state" }, el("p", {}, t("fb.loading"))));
    return;
  }
  if (state.fb.error) {
    list.append(callout("fail", "alert", null, state.fb.error));
    return;
  }
  const entries = data?.entries || [];
  if (!entries.length) {
    list.append(el("div", { class: "empty-state" }, el("p", {}, t("fb.empty"))));
    return;
  }

  for (const item of entries) {
    list.append(el("div", { class: "fb-row" },
      el("button", {
        type: "button",
        class: "fb-main",
        onClick: () => {
          if (item.is_dir) loadBrowserDir(item.path);
          else if (state.fb.mode !== "folder") pickPath(item.path);
        },
      },
        svgIcon(item.is_dir ? "folder" : "file"),
        el("span", { class: "fb-name mono", title: item.name }, item.name),
        item.model_kind ? badge("badge-neutral", KIND_LABEL[item.model_kind] || item.model_kind) : null,
      ),
      item.size_mib != null ? el("span", { class: "fb-size num" }, `${fmtNum(item.size_mib, 1)} MiB`) : null,
      item.is_model_dir && state.fb.mode === "model"
        ? el("button", { type: "button", class: "btn btn-sm", onClick: () => pickPath(item.path) }, t("fb.selectFolder"))
        : null,
    ));
  }
  if (data?.truncated) list.append(el("p", { class: "hint" }, t("fb.truncated")));
}

function pickPath(chosen) {
  const targetId = state.fb.targetId;
  const mode = state.fb.mode;
  $("fb")?.close();
  if (!targetId) return;

  if (targetId === "out-path" && mode === "folder") {
    const leaf = baseName(state.outPath || "") || "verifopt_out.gguf";
    state.outPath = joinPath(chosen, leaf);
    state.outPathCustom = true;
    $("out-path").value = state.outPath;
    syncOutHint();
    scheduleCliPreview();
    updateRunState();
    return;
  }

  if (targetId === "src-path") {
    runInspect(chosen);
    return;
  }
  const input = $(targetId);
  if (input) {
    input.value = chosen;
    input.dispatchEvent(new Event("input", { bubbles: true }));
  }
}

/* ==================== RENDER & BOOTSTRAP ==================== */
function renderAll() {
  renderTelemetry();
  renderQuickModels();
  renderInspector();
  renderLevels();
  syncOutHint();
  syncAdvancedControls();
  renderCliPreview();
  renderMonitor();
  renderCertificate();
  renderVerifyModeHint();
  renderVerifyResult();
  renderHistory();
  renderHistoryCert();
  updateRunState();
}

function wireEvents() {
  for (const btn of document.querySelectorAll(".lang-switch [data-lang]")) {
    btn.addEventListener("click", () => {
      setLang(btn.dataset.lang);
      syncLangUI();
    });
  }
  $("theme-toggle").addEventListener("click", toggleTheme);

  // Tabs: click, arrows, Home / End
  const tabBtns = [...document.querySelectorAll(".tab[data-tab]")];
  tabBtns.forEach((btn, idx) => {
    btn.addEventListener("click", () => switchTab(btn.dataset.tab));
    btn.addEventListener("keydown", (e) => {
      const n = tabBtns.length;
      const to = { ArrowRight: (idx + 1) % n, ArrowLeft: (idx + n - 1) % n, Home: 0, End: n - 1 }[e.key];
      if (to === undefined) return;
      e.preventDefault();
      switchTab(tabBtns[to].dataset.tab, { focus: true });
    });
  });

  // Step 1: type, paste, drop
  const src = $("src-path");
  src.addEventListener("input", (e) => {
    state.srcPath = e.target.value;
    syncOutHint();
    scheduleCliPreview();
    updateRunState();
  });
  src.addEventListener("keydown", (e) => {
    if (e.key === "Enter") {
      e.preventDefault();
      runInspect();
    }
  });
  src.addEventListener("paste", () => setTimeout(() => runInspect(), 0));
  $("src-inspect").addEventListener("click", () => runInspect());
  wireDropZone();

  // Step 3: output path
  $("out-path").addEventListener("input", (e) => {
    state.outPath = e.target.value;
    state.outPathCustom = true;
    syncOutHint();
    scheduleCliPreview();
    updateRunState();
  });
  $("out-reset").addEventListener("click", () => {
    state.outPathCustom = false;
    syncSuggestedOutPath();
    syncOutHint();
    scheduleCliPreview();
    updateRunState();
  });

  wireAdvancedControls();

  $("cli-copy").addEventListener("click", (e) => {
    copyText(state.cliResult?.command || $("cli-preview").textContent || "", e.currentTarget);
  });
  $("run-btn").addEventListener("click", startOptimization);

  // Verify tab
  for (const r of document.querySelectorAll('input[name="v-mode"]')) r.addEventListener("change", renderVerifyModeHint);
  $("verify-form").addEventListener("submit", runVerify);

  // History tab
  $("history-refresh").addEventListener("click", refreshJobs);

  // Browse triggers across all views
  for (const btn of document.querySelectorAll("[data-browse-target]")) {
    btn.addEventListener("click", () => openBrowser(btn.dataset.browseTarget, btn.dataset.browseMode || "model"));
  }

  // Browser dialog: native <dialog> gives the focus trap and Escape
  $("fb-close").addEventListener("click", () => $("fb").close());
  $("fb-cancel").addEventListener("click", () => $("fb").close());
  $("fb-up").addEventListener("click", () => {
    if (state.fb.data?.parent_path) loadBrowserDir(state.fb.data.parent_path);
  });
  $("fb-pick-current").addEventListener("click", () => {
    const cur = state.fb.data?.current_path;
    if (cur && cur !== "__roots__") pickPath(cur);
  });
  $("fb").addEventListener("click", (e) => {
    if (e.target === $("fb")) $("fb").close();
  });
}

async function init() {
  initLang();
  syncThemeButton();
  wireEvents();
  syncLangUI();
  switchTab(location.hash.slice(1) || "optimize");

  try {
    state.sysinfo = await api.getSysinfo();
  } catch (err) {
    toast(formatApiError(err), "fail");
  }
  renderAll();
  loadQuickModels();
  refreshCliPreview();
  refreshJobs();
}

init();
