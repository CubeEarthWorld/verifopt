"""
Official Terminal-Bench 2.1 Evaluator (harborframework/terminal-bench-2.1)
using real task Docker environments, official tests/test.sh verifiers,
and native OpenAI Function Calling (`bash` tool — matching OpenCode's agent loop)
backed by unmodified llama-server.exe.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import re
import subprocess
import time
import uuid
from pathlib import Path

import requests
from huggingface_hub import snapshot_download

from eval_suite import LlamaServer

TB21_TASKS = [
    "vulnerable-secret",
    "git-leak-recovery",
    "regex-log",
    "openssl-selfsigned-cert",
    "log-summary-date-ranges",
    "sqlite-db-truncate",
    "sanitize-git-repo",
    "polyglot-c-py",
    "cancel-async-tasks",
    "largest-eigenval",
]

BASH_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "bash",
            "description": "Execute a bash shell command inside the Linux container and return stdout, stderr, and exit code.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {
                        "type": "string",
                        "description": "The bash command to execute.",
                    }
                },
                "required": ["command"],
            },
        },
    }
]


def prepare_tb21_tasks(tasks: list[str], root: Path = Path("tb21_tasks")) -> dict[str, Path]:
    patterns = [f"tasks/{t}/**" for t in tasks]
    snapshot_download(
        repo_id="harborframework/terminal-bench-2.1",
        repo_type="dataset",
        local_dir=str(root),
        allow_patterns=patterns,
    )
    task_dirs = {}
    for t in tasks:
        tdir = root / "tasks" / t
        img = f"tb21-{t}"
        chk = subprocess.run(["docker", "image", "inspect", img], capture_output=True)
        if chk.returncode != 0:
            print(f"[TB2.1] Building Docker image {img} ...", flush=True)
            res = subprocess.run(
                ["docker", "build", "-t", img, str(tdir / "environment")],
                capture_output=True, text=True, encoding="utf-8", errors="replace",
            )
            if res.returncode != 0:
                print(f"[TB2.1] WARN: build failed for {t}", flush=True)
                continue
        task_dirs[t] = tdir
    return task_dirs


def run_docker_exec(cid: str, cmd: str, timeout: int = 30) -> tuple[int, str]:
    try:
        r = subprocess.run(
            ["docker", "exec", cid, "bash", "-lc", cmd],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
            timeout=timeout,
        )
        out = (r.stdout + "\n" + r.stderr).strip()
        if len(out) > 4000:
            out = out[:2000] + "\n...[truncated]...\n" + out[-1800:]
        return r.returncode, out
    except subprocess.TimeoutExpired:
        return 124, "[Command timed out after 30s]"


def fallback_parse_bash(text: str) -> str | None:
    body = text.split("</think>")[-1] if "</think>" in text else text
    m = re.search(r"```(?:bash|sh|shell)?\s*\n([\s\S]*?)```", body)
    if m:
        return m.group(1).strip()
    return None


def eval_one_task(port: int, task: str, tdir: Path, max_turns: int = 18, seed: int = 42) -> dict:
    img = f"tb21-{task}"
    cid = f"tb21-run-{task}-{uuid.uuid4().hex[:6]}"
    instruction = (tdir / "instruction.md").read_text(encoding="utf-8")
    t0 = time.time()

    start = subprocess.run(
        ["docker", "run", "-d", "--name", cid, img, "sleep", "600"],
        capture_output=True, text=True,
    )
    if start.returncode != 0:
        return {"task": task, "passed": False, "subtests_passed": 0, "error": start.stderr.strip(), "turns": 0, "elapsed_s": 0.0}

    turns_used = 0
    tool_calls_ok = 0
    try:
        sys_prompt = (
            "You are an expert Linux software and systems engineer solving a task inside a Docker container. "
            "Use the `bash` tool to inspect files, edit/create code, run tests, and verify your solution. "
            "Do NOT guess — always execute commands using the `bash` tool until you have verified the solution completely."
        )
        messages: list[dict] = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": instruction},
        ]

        url = f"http://127.0.0.1:{port}/v1/chat/completions"
        for turn in range(max_turns):
            turns_used = turn + 1
            payload = {
                "model": "lfm3",
                "messages": messages,
                "tools": BASH_TOOLS,
                "tool_choice": "auto",
                "max_tokens": 1280,
                "temperature": 0.1,
                "top_k": 50,
                "seed": seed + turn * 31,
                "chat_template_kwargs": {"enable_thinking": True},
            }
            try:
                r = requests.post(url, json=payload, timeout=120)
                r.raise_for_status()
                msg = r.json()["choices"][0]["message"]
            except Exception:
                break

            tcs = msg.get("tool_calls") or []
            if tcs:
                messages.append(msg)
                for tc in tcs:
                    fn = tc.get("function") or {}
                    try:
                        args = json.loads(fn.get("arguments") or "{}")
                        cmd = args.get("command") or ""
                    except Exception:
                        cmd = ""
                    if not cmd:
                        rc, out = 1, "Empty bash command"
                    else:
                        tool_calls_ok += 1
                        rc, out = run_docker_exec(cid, cmd, timeout=30)
                    messages.append({
                        "role": "tool",
                        "tool_call_id": tc.get("id", f"call_{turn}"),
                        "name": "bash",
                        "content": f"[exit_code={rc}]\n{out if out else '(no output)'}",
                    })
            else:
                content = msg.get("content") or ""
                cmd = fallback_parse_bash(content)
                if cmd and turn < max_turns - 1:
                    messages.append({"role": "assistant", "content": content})
                    tool_calls_ok += 1
                    rc, out = run_docker_exec(cid, cmd, timeout=30)
                    messages.append({
                        "role": "user",
                        "content": f"[exit_code={rc}]\n{out if out else '(no output)'}\nContinue using the `bash` tool if more work is needed, otherwise summarize completion.",
                    })
                else:
                    break

        # Copy official tests/ directory into container and execute tests/test.sh
        tests_dir = tdir / "tests"
        subprocess.run(["docker", "exec", cid, "mkdir", "-p", "/tests", "/logs/verifier"], capture_output=True)
        subprocess.run(["docker", "cp", f"{tests_dir}/.", f"{cid}:/tests/"], capture_output=True)
        subprocess.run(
            ["docker", "exec", cid, "bash", "-lc", "sed -i 's/\\r$//' /tests/*.sh 2>/dev/null || true; chmod +x /tests/test.sh"],
            capture_output=True,
        )
        v_rc, v_out = run_docker_exec(cid, "bash /tests/test.sh", timeout=90)
        _, reward_txt = run_docker_exec(cid, "cat /logs/verifier/reward.txt 2>/dev/null || echo ''", timeout=5)
        reward = reward_txt.strip()
        passed = (reward == "1") or (reward == "" and v_rc == 0)
        m_sub = re.findall(r"(\d+)\s+passed", v_out)
        sub_passed = int(m_sub[-1]) if m_sub else 0
        return {
            "task": task,
            "passed": bool(passed),
            "subtests_passed": sub_passed,
            "reward": reward or str(int(v_rc == 0)),
            "verifier_rc": v_rc,
            "turns": turns_used,
            "tool_calls": tool_calls_ok,
            "elapsed_s": round(time.time() - t0, 1),
            "verifier_tail": v_out[-250:],
        }
    finally:
        subprocess.run(["docker", "rm", "-f", cid], capture_output=True)


def _mean_sd(vals: list[float]) -> dict:
    n = len(vals)
    m = sum(vals) / max(n, 1)
    sd = (sum((x - m) ** 2 for x in vals) / max(n - 1, 1)) ** 0.5 if n > 1 else 0.0
    return {"n_runs": n, "runs": [round(x, 2) for x in vals], "mean": round(m, 2), "sd": round(sd, 2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prepare-only", action="store_true")
    ap.add_argument("--model", default=None)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--port", type=int, default=18082)
    ap.add_argument("--max-turns", type=int, default=18)
    ap.add_argument("--runs", type=int, default=1, help="Number of independent seeded runs (>=5 for statistical validity)")
    ap.add_argument("--workers", type=int, default=4, help="Concurrent Docker containers per run")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    tdirs = prepare_tb21_tasks(TB21_TASKS)
    print(f"[TB2.1] Ready tasks ({len(tdirs)}/{len(TB21_TASKS)}): {list(tdirs.keys())}", flush=True)
    if args.prepare_only:
        return

    t0 = time.time()
    all_runs = []
    slots = max(args.workers * 2, 4)
    ctx = max(slots * 6144, 24576)
    with LlamaServer(args.model, port=args.port, slots=slots, ctx=ctx, reasoning_budget=640) as srv:
        for r_idx in range(args.runs):
            seed = 42 + r_idx * 100
            t_r = time.time()
            task_items = list(tdirs.items())

            def _do(item):
                tk, td = item
                return eval_one_task(args.port, tk, td, max_turns=args.max_turns, seed=seed)

            with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
                results = list(ex.map(_do, task_items))
            passed_cnt = sum(1 for r in results if r["passed"])
            sub_cnt = sum(int(r.get("subtests_passed", 0)) for r in results)
            score = round(100.0 * passed_cnt / max(len(results), 1), 2)
            print(
                f"  [{args.tag}] TB2.1 Run {r_idx+1}/{args.runs} (seed={seed}): Full={passed_cnt}/{len(results)} ({score:.1f}%) | Sub-tests={sub_cnt} in {time.time()-t_r:.1f}s",
                flush=True,
            )
            all_runs.append({
                "seed": seed,
                "passed": passed_cnt,
                "pass_rate_pct": score,
                "subtests_passed": sub_cnt,
                "elapsed_s": round(time.time() - t_r, 1),
                "tasks": results,
            })

    full_stats = _mean_sd([r["pass_rate_pct"] for r in all_runs])
    sub_stats = _mean_sd([float(r["subtests_passed"]) for r in all_runs])
    summary = {
        "tag": args.tag,
        "model": args.model,
        "n_tasks": len(tdirs),
        "runs": args.runs,
        "passed": all_runs[0]["passed"],
        "pass_rate_pct": full_stats["mean"],
        "full_pass_stats": full_stats,
        "subtest_stats": sub_stats,
        "elapsed_s": round(time.time() - t0, 1),
        "run_details": all_runs,
    }
    print(
        f"[TB2.1] [{args.tag}] {args.runs}-run SUMMARY: Full={full_stats['mean']:.2f} +/- {full_stats['sd']:.2f}% {full_stats['runs']} | "
        f"Sub-tests={sub_stats['mean']:.2f} +/- {sub_stats['sd']:.2f} {sub_stats['runs']} in {summary['elapsed_s']}s",
        flush=True,
    )
    if args.out:
        Path(args.out).write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
