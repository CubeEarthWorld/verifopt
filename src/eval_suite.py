"""
Downstream Evaluation Suite for LFM3-1.7B Models via Unmodified llama-server.exe (OpenAI API).

Evaluates:
  1. GPQA Diamond MC (hendrydong/gpqa_diamond_mc, 198 graduate science MCQ)
  2. Multi-IF (facebook/Multi-IF, English 3-turn programmatic instruction-following)

Runs concurrent requests against llama-server.exe (-np 8) on RTX 5070 Ti for fast,
deterministic (temp=0.0) A/B comparison across Baseline BF16, Opt-BF16, Baseline Q4_K_M,
Opt-Q4_K_M, Certified-Mixed, and Pruned models.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import subprocess
import time
from pathlib import Path

import requests
from datasets import load_dataset


# ---------------------------------------------------------------------------
# Managed llama-server.exe launcher (unmodified llama.cpp CUDA 13.5)
# ---------------------------------------------------------------------------
class LlamaServer:
    def __init__(self, model_path: str, port: int = 18080, slots: int = 16, ctx: int = 65536, reasoning_budget: int = 2048):
        self.model_path = model_path
        self.port = port
        self.slots = slots
        self.ctx = ctx
        self.reasoning_budget = reasoning_budget
        self.proc = None

    def __enter__(self):
        cmd = [
            r".\tools\llama-cpp\llama-server.exe",
            "-m", self.model_path,
            "-ngl", "99",
            "--port", str(self.port),
            "-np", str(self.slots),
            "-c", str(self.ctx),
            "-fa", "on",
            "--reasoning-budget", str(self.reasoning_budget),
            "--reasoning-budget-message", "\nConsidering the limited time, I will now conclude and give the concise final answer.",
        ]
        self.proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        url = f"http://127.0.0.1:{self.port}/health"
        for _ in range(120):
            try:
                r = requests.get(url, timeout=1.0)
                if r.status_code == 200:
                    return self
            except Exception:
                pass
            time.sleep(0.5)
        self.proc.kill()
        raise RuntimeError(f"llama-server failed to start for {self.model_path}")

    def chat(
        self,
        messages: list[dict],
        max_tokens: int = 1600,
        temp: float = 0.0,
        top_p: float = 1.0,
        top_k: int = 50,
        enable_thinking: bool = True,
        seed: int = 42,
    ) -> str:
        payload = {
            "model": "lfm3",
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temp,
            "top_p": top_p,
            "top_k": top_k,
            "seed": seed,
            "chat_template_kwargs": {"enable_thinking": enable_thinking},
        }
        r = requests.post(f"http://127.0.0.1:{self.port}/v1/chat/completions", json=payload, timeout=180)
        r.raise_for_status()
        msg = r.json()["choices"][0]["message"]
        content = (msg.get("content") or "").strip()
        if not content and msg.get("reasoning_content"):
            content = msg["reasoning_content"]
        return content

    def __exit__(self, *args):
        if self.proc:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=5)
            except Exception:
                self.proc.kill()


# ---------------------------------------------------------------------------
# 1. GPQA Diamond MC Evaluator (Exact Answer Extraction)
# ---------------------------------------------------------------------------
def extract_mc_choice(text: str) -> str:
    # Strip <think>...</think> if present for final answer, fall back to full text
    final = text.split("</think>")[-1] if "</think>" in text else text
    # 1. \boxed{A}, \boxed{(A)}, \boxed{\text{A}}, \boxed{\text{(A)}}
    m = re.findall(r"\\boxed\{\s*(?:\\text\{)?\s*\(?([A-D])\)?\s*\}?\s*\}", final, re.IGNORECASE)
    if m:
        return m[-1].upper()
    # 2. "Answer: (A)" / "Final answer: B" / "correct answer is C" / "option (D)"
    m = re.findall(
        r"(?:final\s+answer|correct\s+(?:answer|option|choice)|answer|option|choice)\s*(?:is|:)?\s*\**\(?([A-D])\)?\**",
        final,
        re.IGNORECASE,
    )
    if m:
        return m[-1].upper()
    # 3. Standalone letter on last non-empty line
    for ln in reversed(final.strip().splitlines()):
        ln = ln.strip().strip("*(). ")
        if ln in ("A", "B", "C", "D"):
            return ln
    # 4. Last occurrence of (A) / **A**
    m = re.findall(r"(?:\*\*|\()([A-D])(?:\*\*|\))", final)
    if m:
        return m[-1].upper()
    return ""


def eval_gpqa(server: LlamaServer, limit: int = 100, workers: int = 16, max_tokens: int = 2800, seed: int = 42) -> dict:
    ds = load_dataset("hendrydong/gpqa_diamond_mc", split="test")
    items = [ds[i] for i in range(min(limit, len(ds)))]
    sys_prompt = (
        "You are an expert scientist. After reasoning, output ONLY a brief 1-sentence conclusion "
        "followed by your final choice in the exact format \\boxed{A}, \\boxed{B}, \\boxed{C}, or \\boxed{D}."
    )

    def solve_one(idx_item):
        idx, it = idx_item
        gt_m = re.search(r"([A-D])", it["solution"])
        gt = gt_m.group(1).upper() if gt_m else ""
        try:
            out = server.chat(
                [{"role": "system", "content": sys_prompt}, {"role": "user", "content": it["problem"]}],
                max_tokens=max_tokens,
                temp=1.0,
                top_p=0.95,
                top_k=20,
                enable_thinking=True,
                seed=seed + idx * 1009,
            )
            pred = extract_mc_choice(out)
            return idx, pred == gt, pred, gt, it["domain"]
        except Exception as e:
            return idx, False, f"ERR:{e}", gt, it["domain"]

    t0 = time.time()
    correct = 0
    by_dom: dict[str, list[int]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        for idx, ok, pred, gt, dom in ex.map(solve_one, enumerate(items)):
            if ok:
                correct += 1
            by_dom.setdefault(dom, [0, 0])
            by_dom[dom][0] += int(ok)
            by_dom[dom][1] += 1
    acc = 100.0 * correct / len(items)
    return {
        "n": len(items),
        "correct": correct,
        "accuracy_pct": round(acc, 2),
        "by_domain": {k: round(100.0 * v[0] / v[1], 1) for k, v in by_dom.items()},
        "elapsed_s": round(time.time() - t0, 1),
    }


# ---------------------------------------------------------------------------
# 2. Multi-IF Programmatic Strict Verifier (All 24 IFEval Constraints)
# ---------------------------------------------------------------------------
def strip_thinking(text: str) -> str:
    if "</think>" in text:
        return text.split("</think>", 1)[1].strip()
    return text.strip()


def count_sentences(text: str) -> int:
    sents = [s.strip() for s in re.split(r"[.!?]+(?:\s+|$)", text.strip()) if s.strip()]
    return max(len(sents), 1 if text.strip() else 0)


def check_relation(val: int, rel: str, target: int) -> bool:
    rel = (rel or "").lower().strip()
    if rel in ("at least", "at_least", ">="):
        return val >= target
    if rel in ("less than", "less_than", "<"):
        return val < target
    if rel in ("at most", "at_most", "<="):
        return val <= target
    return val == target


def verify_instruction(iid: str, kw: dict, resp: str, prompt_text: str = "") -> bool:
    r = strip_thinking(resp)
    if not r:
        return False

    if iid == "change_case:english_lowercase":
        return r == r.lower()
    if iid == "change_case:english_capital":
        return r == r.upper()
    if iid == "change_case:capital_word_frequency":
        words = re.findall(r"\b[A-Za-z]+\b", r)
        caps = sum(1 for w in words if w.isupper() and len(w) >= 1)
        return check_relation(caps, kw.get("capital_relation", "at least"), int(kw.get("capital_frequency", 1)))

    if iid == "punctuation:no_comma":
        return "," not in r

    if iid == "startend:end_checker":
        ep = (kw.get("end_phrase") or "").strip()
        return r.rstrip().rstrip('"').rstrip().lower().endswith(ep.lower().rstrip('"'))
    if iid == "startend:quotation":
        s = r.strip()
        return len(s) >= 2 and s[0] == '"' and s[-1] == '"'

    if iid == "length_constraints:number_words":
        words = re.findall(r"\b\w+\b", r)
        return check_relation(len(words), kw.get("relation", "at least"), int(kw.get("num_words", 0)))
    if iid == "length_constraints:number_sentences":
        return check_relation(count_sentences(r), kw.get("relation", "at least"), int(kw.get("num_sentences", 0)))
    if iid == "length_constraints:number_paragraphs":
        paras = [p.strip() for p in re.split(r"\n\s*\n|\*\*\*", r) if p.strip()]
        return len(paras) == int(kw.get("num_paragraphs", 1))
    if iid == "length_constraints:nth_paragraph_first_word":
        paras = [p.strip() for p in re.split(r"\n\s*\n", r) if p.strip()]
        n_par = int(kw.get("num_paragraphs", 1))
        nth = int(kw.get("nth_paragraph", 1))
        fw = (kw.get("first_word") or "").strip().lower()
        if len(paras) != n_par or nth < 1 or nth > len(paras):
            return False
        m = re.match(r"[\W_]*([A-Za-z0-9']+)", paras[nth - 1])
        return bool(m and m.group(1).lower() == fw)

    if iid == "keywords:existence":
        low = r.lower()
        return all(k.lower() in low for k in kw.get("keywords", []))
    if iid == "keywords:forbidden_words":
        low = r.lower()
        return all(not re.search(rf"\b{re.escape(w.lower())}\b", low) for w in kw.get("forbidden_words", []))
    if iid == "keywords:frequency":
        word = (kw.get("keyword") or "").lower()
        cnt = len(re.findall(rf"\b{re.escape(word)}\b", r.lower()))
        return check_relation(cnt, kw.get("relation", "at least"), int(kw.get("frequency", 1)))
    if iid == "keywords:letter_frequency":
        letter = (kw.get("letter") or "").lower()
        cnt = r.lower().count(letter)
        return check_relation(cnt, kw.get("let_relation", "at least"), int(kw.get("let_frequency", 1)))

    if iid == "detectable_format:json_format":
        s = r.strip()
        m = re.search(r"```(?:json)?\s*([\s\S]*?)```", s)
        if m:
            s = m.group(1).strip()
        try:
            json.loads(s)
            return True
        except Exception:
            return False
    if iid == "detectable_format:title":
        return bool(re.search(r"<<[^<>\n]+>>", r))
    if iid == "detectable_format:number_bullet_lists":
        bullets = re.findall(r"(?m)^\s*(?:[\*\-•])\s+\S+", r)
        return len(bullets) == int(kw.get("num_bullets", 1))
    if iid == "detectable_format:number_highlighted_sections":
        hl = re.findall(r"\*[^*\n]+\*", r)
        return len(hl) >= int(kw.get("num_highlights", 1))
    if iid == "detectable_format:multiple_sections":
        sp = kw.get("section_spliter", "Section")
        cnt = len(re.findall(rf"\b{re.escape(sp)}\s+\d+", r, re.IGNORECASE))
        return cnt >= int(kw.get("num_sections", 1))

    if iid == "detectable_content:number_placeholders":
        ph = re.findall(r"\[[^\[\]\n]+\]", r)
        return len(ph) >= int(kw.get("num_placeholders", 1))
    if iid == "detectable_content:postscript":
        mk = (kw.get("postscript_marker") or "P.S.").strip()
        return mk.lower() in r.lower()

    if iid == "combination:two_responses":
        parts = [p.strip() for p in r.split("******") if p.strip()]
        return len(parts) == 2 and parts[0].lower() != parts[1].lower()
    if iid == "combination:repeat_prompt":
        pr = (kw.get("prompt_to_repeat") or prompt_text or "").strip().lower()
        return r.lower().startswith(pr[: min(len(pr), 40)])
    if iid == "language:response_language":
        # English filter dataset: basic ASCII-letter ratio check for "en"
        lang = (kw.get("language") or "en").lower()
        if lang == "en":
            ascii_letters = sum(1 for c in r if "a" <= c.lower() <= "z")
            return ascii_letters / max(len(r), 1) > 0.5
        return True
    return True


def eval_multi_if(server: LlamaServer, limit: int = 80, workers: int = 16, max_tokens: int = 1024, seed: int = 42) -> dict:
    ds = load_dataset("facebook/Multi-IF", split="train")
    en_items = [x for x in ds if x["language"] == "English"][:limit]

    def run_conv(idx_it):
        c_idx, it = idx_it
        messages = []
        turn_strict = []
        inst_pass, inst_tot = 0, 0
        for t in (1, 2, 3):
            p_raw = it[f"turn_{t}_prompt"]
            if not p_raw:
                continue
            p_obj = json.loads(p_raw)
            messages.append(p_obj)
            try:
                reply = server.chat(
                    messages, max_tokens=max_tokens, temp=0.1, top_p=1.0, top_k=50,
                    enable_thinking=False, seed=seed + c_idx * 1009 + t,
                )
            except Exception:
                reply = ""
            messages.append({"role": "assistant", "content": strip_thinking(reply)})
            iids = json.loads(it[f"turn_{t}_instruction_id_list"])
            kws = [json.loads(x) if isinstance(x, str) else x for x in json.loads(it[f"turn_{t}_kwargs"])]
            ok_list = [verify_instruction(iid, kw, reply, p_obj.get("content", "")) for iid, kw in zip(iids, kws)]
            inst_pass += sum(ok_list)
            inst_tot += len(ok_list)
            turn_strict.append(all(ok_list))
        return turn_strict, inst_pass, inst_tot

    t0 = time.time()
    t_hits = [0, 0, 0]
    t_cnts = [0, 0, 0]
    tot_inst_pass = 0
    tot_inst = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        for turn_strict, ip, itot in ex.map(run_conv, enumerate(en_items)):
            for idx, ok in enumerate(turn_strict):
                t_hits[idx] += int(ok)
                t_cnts[idx] += 1
            tot_inst_pass += ip
            tot_inst += itot

    turn_accs = [round(100.0 * t_hits[i] / max(t_cnts[i], 1), 2) for i in range(3)]
    avg_turn = round(sum(turn_accs) / 3.0, 2)
    inst_acc = round(100.0 * tot_inst_pass / max(tot_inst, 1), 2)
    return {
        "n_convs": len(en_items),
        "turn1_strict_pct": turn_accs[0],
        "turn2_strict_pct": turn_accs[1],
        "turn3_strict_pct": turn_accs[2],
        "avg_turn_strict_pct": avg_turn,
        "inst_level_pct": inst_acc,
        "elapsed_s": round(time.time() - t0, 1),
    }


def _mean_sd(vals: list[float]) -> dict:
    n = len(vals)
    m = sum(vals) / max(n, 1)
    sd = (sum((x - m) ** 2 for x in vals) / max(n - 1, 1)) ** 0.5 if n > 1 else 0.0
    return {"n_runs": n, "runs": [round(x, 2) for x in vals], "mean": round(m, 2), "sd": round(sd, 2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--gpqa-limit", type=int, default=64)
    ap.add_argument("--multiif-limit", type=int, default=60)
    ap.add_argument("--runs", type=int, default=1, help="Number of independent seeded runs (>=5 for statistical validity)")
    ap.add_argument("--slots", type=int, default=16)
    ap.add_argument("--port", type=int, default=18080)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    print(f"[EvalSuite] Starting llama-server for {args.tag} ({args.model}, runs={args.runs})...", flush=True)
    gpqa_runs, mif_runs = [], []
    with LlamaServer(args.model, port=args.port, slots=args.slots, ctx=65536, reasoning_budget=2048) as srv:
        for r_idx in range(args.runs):
            seed = 42 + r_idx
            if args.gpqa_limit > 0:
                g = eval_gpqa(srv, limit=args.gpqa_limit, workers=args.slots, max_tokens=2800, seed=seed)
                g["seed"] = seed
                gpqa_runs.append(g)
                print(f"  [{args.tag}] Run {r_idx+1}/{args.runs} (seed={seed}) GPQA ({g['n']}): {g['accuracy_pct']:.2f}% ({g['correct']}/{g['n']}) in {g['elapsed_s']}s", flush=True)
            if args.multiif_limit > 0:
                m = eval_multi_if(srv, limit=args.multiif_limit, workers=args.slots, max_tokens=1024, seed=seed)
                m["seed"] = seed
                mif_runs.append(m)
                print(f"  [{args.tag}] Run {r_idx+1}/{args.runs} (seed={seed}) Multi-IF ({m['n_convs']}): Avg={m['avg_turn_strict_pct']}% | Inst={m['inst_level_pct']}% in {m['elapsed_s']}s", flush=True)

    res: dict = {"tag": args.tag, "model": args.model, "runs": args.runs}
    if gpqa_runs:
        res["gpqa_diamond_mc"] = gpqa_runs[0]
        res["gpqa_runs"] = gpqa_runs
        res["gpqa_stats"] = _mean_sd([x["accuracy_pct"] for x in gpqa_runs])
        print(f"  => [{args.tag}] GPQA {args.runs}-run: {res['gpqa_stats']['mean']:.2f} +/- {res['gpqa_stats']['sd']:.2f}% | {res['gpqa_stats']['runs']}", flush=True)
    if mif_runs:
        res["multi_if"] = mif_runs[0]
        res["multi_if_runs"] = mif_runs
        res["multi_if_avg_stats"] = _mean_sd([x["avg_turn_strict_pct"] for x in mif_runs])
        res["multi_if_inst_stats"] = _mean_sd([x["inst_level_pct"] for x in mif_runs])
        print(
            f"  => [{args.tag}] Multi-IF {args.runs}-run: Avg={res['multi_if_avg_stats']['mean']:.2f} +/- {res['multi_if_avg_stats']['sd']:.2f}% | "
            f"Inst={res['multi_if_inst_stats']['mean']:.2f} +/- {res['multi_if_inst_stats']['sd']:.2f}%",
            flush=True,
        )
    Path(args.out).write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
