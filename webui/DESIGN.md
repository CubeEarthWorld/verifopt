# VerifOpt Formal-Verification Workbench: Design System

The source of truth for `webui/static/`. Tokens live at the top of `static/styles.css`; this file explains them and the rules around them. If the two disagree, fix the code to match this file or update both together.

## 1. Direction

**A precision instrument in an editorial laboratory.** The people using it are ML engineers checking that a model transform is correct. The tool should feel calibrated and quiet, like a measuring device: graphite ink on neutral paper, hairline rules, tabular figures, and colour only when it reports a fact.

- Mode: *Operate* (an app screen). Recognisable patterns (tabs, radiogroups, disclosure, tables, a native modal) beat novel ones.
- One idea per region. Detail goes behind a disclosure (Advanced parameters, sequence tuning, log, raw JSON, verify options).
- The signature object is the **Formal Verification Certificate**. It looks the same in all three places it appears: Optimize step 04, the Verify tab, and History.

## 2. Colour tokens

Every colour is a custom property in `:root` (light) or `:root[data-theme="dark"]`. No literal colour appears after the token block.

| Role | Token | Light | Dark |
| --- | --- | --- | --- |
| Page paper | `--paper` | `#F2F3F4` | `#0F1012` |
| Surface (panels) | `--surface` | `#FFFFFF` | `#16181B` |
| Sunken (code, tracks) | `--surface-sunk` | `#ECEDEF` | `#0B0C0E` |
| Hairline / subtle / strong | `--line` `--line-subtle` `--line-strong` | `#DADCE0` `#E7E8EB` `#C2C5CB` | `#2A2D33` `#212328` `#3B3F47` |
| Ink / secondary / muted | `--ink` `--ink-2` `--ink-3` | `#16181B` `#4B5058` `#62676F` | `#ECEDEF` `#ADB2BA` `#8A9099` |
| Accent (cobalt) | `--accent` | `#1D4DB8` | `#7397F2` |
| Pass (forest) | `--pass` | `#126B47` | `#52C590` |
| Warn (ochre) | `--warn` | `#8F5509` | `#E2A54A` |
| Fail (crimson) | `--fail` | `#B1261F` | `#F2776D` |

Each state colour has a `-soft` fill and a `-line` border. `--on-accent` and `--on-state` set text on solid fills (white in light; near-black in dark, because white on the lighter dark-mode accent fails contrast).

### Semantic discipline

Colour is never decoration. Each hue has one meaning:

- **Accent (cobalt)**: primary action, current selection, live progress. Examples: Run button, selected level card, active tab count, progress fill, focus ring, a changed parameter's key.
- **Pass (forest)**: something verified. Examples: PASS verdict, Why3 `2,057 / 2,057 Valid, 0 Axioms`, exact-lossless strategy (Δ 0.000), satisfied fairness bounds, layout PASS.
- **Warn (ochre)**: composable, experimental, degraded, or opt-in. Examples: Composable badge, Level 0 `preserve_codes_denoise` strategy, experimental algorithms, CPU-only or missing checker, SDK-only CLI note, cancelled job.
- **Fail (crimson)**: errors and blocking states. Examples: FAIL verdict, same-path guard, invalid parameters, failed job.
- **Neutral graphite**: everything else, including the "Recommended" badge, which is advice, not a verified fact.

Categorical data (the tensor-type distribution) uses the graphite ramp `--data-1` to `--data-6` and is read through its legend, so it never borrows a state hue.

## 3. Typography

- `--font-sans`: the platform UI face (`system-ui`, Segoe UI, Hiragino Sans, Yu Gothic UI, Meiryo, Noto Sans JP). No web-font download, and Japanese and Latin render in the OS's tuned faces.
- `--font-mono`: JetBrains Mono, Cascadia Mono, SF Mono, Consolas. Used only for paths, parameter keys, CLI, hashes, and qtype names: real code and data, never as a "technical" costume.
- Scale (ratio about 1.17): `12 / 13 / 14 (base) / 16 / 19 / 23 px`. Headings use one weight per level and no display face.
- **Every number is tabular** (`font-variant-numeric: tabular-nums` via `.num`, `.mono`, `.fact dd`, `.t-num`, `.level-figs`, `.mon-meta`). Numbers are grouped with `en-US` separators (`1,881`, `1,048.7 MiB`).
- Labels are sentence case and untracked. There are no eyebrows, no ALL-CAPS labels, and no middle-dot meta strings. Separate values with layout (gaps, hairlines) or with a comma.

## 4. Space, radius, borders, elevation

- Spacing uses a 4px scale, `--s-1` to `--s-12` (4 to 48px).
- Radii are concentric: inner = outer − inset.
  - Panels `--r-panel: 12px`. Controls `--r-control: 8px`.
  - Tabs and segmented controls: 8px outer with a 4px inset, so the inner pill is `--r-inner: 4px`.
  - Tags and badges `--r-tag: 4px`. Pills only for tracks (progress, meter) and the count.
- All structure is drawn with 1px hairlines. Elevation is flat: `--shadow-1` on panels. `--shadow-pop` is only for the modal (light theme) and toasts; the dark modal gets a defined edge instead.
- **No card inside a card.** A `.panel` is split into `.panel-section`s by hairlines. Information inside a panel uses `.note` (icon + text, no box). A tinted `.callout` box only appears between panels.

## 5. Layout and progressive disclosure

- The container is capped at `--container: 1200px` and centred. At 1920px and wider only the gutters grow. `html` and `body` both use `overflow-x: clip`.
- Shell: a sticky top bar (brand mark, `VerifOpt v1.0` release badge, three tabs `最適化 / 形式検証 / 履歴`, JA/EN segmented control, theme toggle). Below it a single-row telemetry strip as a `<dl>`: OS, Compute, CUDA kernel (with ABI tooltip), Rust Zero-TCB checker, Why3. Tone appears only on values that carry state.
- Optimize is a four-step rail (`01` to `04`). The numbers are real sequence, not ornament.
  1. **Input model**: a path field that is also a drop zone (dropped `file://` URIs and pasted paths inspect automatically; Explorer's quoted paths are unquoted), Browse… and Inspect, plus up to six quick picks from `models/` and a "{n} more…" chip. The inspection result sits in the same panel: a heading row with modality and format badges (`LLM` / `Diffusion Image` / `Diffusion LM` / `3DGS`), a hairline facts grid tailored to the detected modality, structural/topology tags, distribution bar, and a mode note.
  2. **Degradation tolerance**: a five-card radiogroup (arrow keys, Home, End) whose copy and strategies adapt cleanly to the detected modality (LLM, Diffusion, or 3DGS). Each card shows the level code, name, a one-line trade-off, a strategy badge, the estimated BPW and size, and a trade-off meter (output ÷ input, `transform: scaleX`). Before inspection the cards say estimates are pending; there are no invented figures.
  3. **Output and parameters**: the output path with "Use suggested path", inline same-path guard (crimson hint and `aria-invalid`), and a `storage_mode` selector (`auto` / `packed` / `compat` / `vgs` / `ply`). Below it, Advanced parameters in a collapsed `<details>` with an override-count badge and "Reset defaults" (disabled when nothing changed), grouped into four fieldsets:
     - A: Compression and spectral bounds
     - B: Calibration and fairness
     - C: Algorithms, with an Experimental (opt-in) block
     - D: Verification and reproducibility

     Then the reproducible CLI preview with inline "Copied" feedback and an SDK-only note.
  4. **Run and certificate**: the monitor (status, % in large tabular figures, elapsed and ETA, cooperative Cancel, progress bar, horizontal stage stepper, collapsible log) followed by the certificate.
- Verify: two path fields side by side, a mode segmented control, optional spec, vcert, and threads behind "Options", then the shared certificate.
- History: a table (started, model, level, status badge, size, BPW, duration, Open / JSON download). Open renders that job's certificate below the table. Running or failed jobs get "Show in monitor" instead. The active tab is mirrored in the URL hash.

## 6. Certificate anatomy

1. **Verdict header**: a tinted section at the top of the panel, never a nested card. Shield or alert icon, `PASS / FAIL / skipped` as an `h3`, a subtitle naming the model and level, and neutral tags `Rust Zero-TCB` and `disk-exact` / `disk-quant`.
2. **Facts grid**: Why3 proof, spectral bound or fidelity (`KLD 0.000000`, `0 weight code changes`, or `rel Δh, ρ`), achieved BPW, size change, elapsed time, 256B layout. Fairness facts (`calib_mode`, `κ_fair ≤ κ_max`, `τ ≥ τ_fair`) appear when they are present. Each fact is coloured by its own outcome.
3. **SHA-256 Merkle roots**: source and output in mono, each with a copy button that confirms inline.
4. Quant-type allocation, when the result includes it.
5. **Actions**: Download certificate JSON (`/api/jobs/{id}/certificate`) and Re-verify. On the Verify tab: Save result as JSON, plus a raw JSON disclosure.

## 7. Motion and states

- Durations: `--dur-micro: 100ms` (press, switch thumb, chevron) and `--dur-short: 200ms` (progress and meter). One ease-out curve. Never `transition: all`.
- Only `transform` and `opacity` animate. Progress bars and meters use `transform: scaleX(...)`, never `width`. The monitor re-renders from the previous scale and forces a reflow, so the bar glides between SSE events.
- Press feedback: `scale(0.97)` on buttons, chips, and tabs; `0.985` on level cards. Hover is instant.
- `prefers-reduced-motion: reduce` collapses all durations; smooth scrolling falls back to instant.
- Every control has hover, active, `:focus-visible` (a 2px accent outline that appears instantly), and disabled states. Disabled uses three channels (fill, ink, cursor), not opacity alone.
- Data regions have loading, empty, error, and full states: inspecting note, empty monitor, empty history with an action, browser loading, empty, and error.

## 8. Accessibility

- Skip link, `role="tablist"` with roving tabindex (arrow keys, Home, End), radiogroups for language, levels, and modes, a `progressbar` with values, and `aria-current="step"` in the stepper.
- The file browser is a native `<dialog>` opened with `showModal()`, which provides the focus trap, Escape to close, and focus return. Backdrop click also closes it.
- Inputs focus with an outline (not a border change). Contrast for body and placeholder text is at least 4.5:1 in both themes.
- No flash of the wrong theme: an inline head script applies the stored theme, or the OS preference, before first paint.

## 9. Language

Japanese is the default. Every string is in `static/i18n.js`, with identical key sets in `ja` and `en` (`test_webui.py` audits this). Write it the way Japanese developer tools are written:

- Labels use noun phrases (`出力パス`, `検証モード`). Hints are short `です / ます` sentences.
- Use the product's own terms (`Composable`, `Q8_K デノイズ`, `verif_checker`) rather than calques.
- No em-dashes or middle dots in copy. Use 「」 for UI references and 〜 for ranges.

## 10. Verification record (2026-12-10)

- `sloplint --scope app --genre modern-minimal`: **0 FAIL**, 2 WARN accepted:
  - F7 pill: the pill shape is limited to tracks and the count.
  - F7 recipe: one control recipe is intentional for consistency.
  - The render tier was skipped because puppeteer is not installed. Screenshots were taken instead with headless Edge over CDP: 1440 light and dark, 1280 Verify with a real Rust PASS certificate, and 390 narrow, all without horizontal overflow.
- `impeccable detect`: 0 findings, after removing Inter, moving the paper from cream to neutral, and adding inset to badges.
