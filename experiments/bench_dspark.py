#!/usr/bin/env python3
"""WP1 harness: benchmark DSpark speculative decoding for LFM3-1.7B on llama-server (Vulkan).

One server process per config. Sends a short warmup request, then a task set (math/code/qa/structured/multilingual),
records per-request timings (including draft_n / draft_n_accepted when present) and usage, plus server log path.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import requests

WP1_ROOT = Path(__file__).resolve().parent.parent
WP2_ROOT = WP1_ROOT.parent / "WP2-hybrid-state-reuse"

TASKS = [
    {"id": "math_mul", "category": "math_reasoning", "prompt": "Compute 27 * 43 step by step, showing the intermediate arithmetic. Then give the final answer."},
    {"id": "math_train", "category": "math_reasoning", "prompt": "A train travels at 60 km/h for 2.5 hours. Explain how to compute the distance and state the answer."},
    {"id": "code_fib", "category": "code", "prompt": "Write a Python function that returns the nth Fibonacci number using an iterative loop. Include brief comments."},
    {"id": "code_pal", "category": "code", "prompt": "Write a short Python function that checks whether a string is a palindrome, ignoring spaces and letter case."},
    {"id": "qa_sky", "category": "qa_writing", "prompt": "Explain in three sentences why the sky is blue."},
    {"id": "qa_tcp", "category": "qa_writing", "prompt": "List three key differences between TCP and UDP."},
    {"id": "struct_paris", "category": "structured", "prompt": "Return a JSON object with keys \"city\" and \"country\" for Paris. Output JSON only."},
    {"id": "zh_quantum", "category": "multilingual", "prompt": "请用三句话解释什么是量子纠缠。"},
    {"id": "fr_lfm", "category": "multilingual", "prompt": "Présente LFM3 en deux phrases simples, en français."},
]


def wait_health(base_url: str, proc: subprocess.Popen, timeout_s: float = 240.0) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        if proc.poll() is not None:
            raise RuntimeError(f"llama-server exited early with code {proc.returncode}")
        try:
            if requests.get(f"{base_url}/health", timeout=2).status_code == 200:
                return
        except Exception:
            pass
        time.sleep(0.5)
    raise TimeoutError("llama-server did not become healthy")


def chat(base_url: str, messages: list[dict], max_tokens: int, seed: int, timeout: float = 600.0):
    body = {
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "seed": seed,
        "stream": False,
        "cache_prompt": True,
    }
    t0 = time.perf_counter()
    r = requests.post(f"{base_url}/chat/completions", json=body, timeout=timeout)
    wall_ms = (time.perf_counter() - t0) * 1000.0
    r.raise_for_status()
    return r.json(), wall_ms


def extract_record(task: dict, resp: dict, wall_ms: float) -> dict:
    usage = resp.get("usage", {}) or {}
    timings = resp.get("timings", {}) or {}
    choice = (resp.get("choices") or [{}])[0]
    msg = choice.get("message", {}) or {}
    content = msg.get("content") or ""
    return {
        "id": task["id"],
        "category": task["category"],
        "ok": True,
        "wall_ms": round(wall_ms, 3),
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
        "timings": timings,
        "finish_reason": choice.get("finish_reason"),
        "content_preview": content[:160],
        "content_sha256": hashlib.sha256(content.encode("utf-8")).hexdigest(),
        "content": content,
    }


def parse_log(log_path: Path) -> dict:
    text = ""
    if log_path.exists():
        text = log_path.read_text(encoding="utf-8", errors="replace")
    mem_lines = [ln.strip() for ln in text.splitlines() if any(k in ln for k in [
        "Vulkan0 (RX 5700 XT)", "projected to use", "KV self size", "RS buffer size",
        "speculative", "draft", "DSpark", "dspark", "error", "warning",
    ])]
    return {"mem_and_spec_lines": mem_lines[:80]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--server-exe", default=str(WP2_ROOT / "third_party" / "llama-bin-b13373" / "llama-server.exe"))
    ap.add_argument("--target", default=str(WP1_ROOT / "models" / "LFM3-1.7B-Q4_K_M.gguf"))
    ap.add_argument("--drafter", default=str(WP1_ROOT / "models" / "LFM3-1.7B-DSpark-Q8_0.gguf"),
                    help="path to DSpark GGUF drafter; empty or 'none' for baseline")
    ap.add_argument("--port", type=int, default=8099)
    ap.add_argument("--ctx-size", type=int, default=8192)
    ap.add_argument("--parallel", type=int, default=1)
    ap.add_argument("--n-max", type=int, default=4)
    ap.add_argument("--n-min", type=int, default=0)
    ap.add_argument("--p-min", type=float, default=0.0)
    ap.add_argument("--ngl", type=int, default=99)
    ap.add_argument("--ngl-draft", type=int, default=99)
    ap.add_argument("--spec-draft-sampling", default=None, choices=["greedy", "probabilistic"])
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--log-verbosity", type=int, default=3)
    ap.add_argument("--warmup", action="store_true", default=True)
    ap.add_argument("--tasks", default="all", help="all or comma-separated task ids")
    ap.add_argument("--out", default=None)
    ap.add_argument("--log", default=None)
    args = ap.parse_args()

    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_path = Path(args.out) if args.out else (WP1_ROOT / "results" / "raw" / f"dspark_{ts}.json")
    log_path = Path(args.log) if args.log else out_path.with_suffix(".log")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    target = Path(args.target)
    drafter = None if (not args.drafter or args.drafter.lower() == "none") else Path(args.drafter)
    server_exe = Path(args.server_exe)
    base_url = f"http://127.0.0.1:{args.port}"

    cmd = [str(server_exe), "-m", str(target), "-c", str(args.ctx_size), "-np", str(args.parallel),
           "-ngl", str(args.ngl), "-fa", "on", "--jinja", "--reasoning", "off",
           "--host", "127.0.0.1", "--port", str(args.port), "--log-verbosity", str(args.log_verbosity)]
    if drafter is not None:
        cmd += ["-md", str(drafter), "-ngld", str(args.ngl_draft), "--spec-type", "draft-dspark",
                "--spec-draft-n-max", str(args.n_max), "--spec-draft-n-min", str(args.n_min),
                "--spec-draft-p-min", str(args.p_min)]
        if args.spec_draft_sampling:
            cmd += ["--spec-draft-sampling", args.spec_draft_sampling]

    meta = {
        "started_utc": ts,
        "cmd": cmd,
        "target": str(target),
        "drafter": str(drafter) if drafter else None,
        "config": {
            "baseline": drafter is None,
            "n_max": None if drafter is None else args.n_max,
            "n_min": None if drafter is None else args.n_min,
            "p_min": None if drafter is None else args.p_min,
            "spec_draft_sampling": args.spec_draft_sampling,
            "max_tokens": args.max_tokens,
            "ctx_size": args.ctx_size,
        },
    }

    log_fh = log_path.open("w", encoding="utf-8", errors="replace")
    proc = subprocess.Popen(cmd, stdout=log_fh, stderr=subprocess.STDOUT,
                            creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0))
    results = []
    try:
        wait_health(base_url, proc)
        time.sleep(0.3)
        if args.warmup:
            try:
                chat(base_url, [{"role": "user", "content": "Say yes."}], 8, args.seed)
            except Exception:
                pass
        tasks = TASKS if args.tasks == "all" else [t for t in TASKS if t["id"] in args.tasks.split(",")]
        for task in tasks:
            msgs = [{"role": "user", "content": task["prompt"]}]
            try:
                resp, wall = chat(base_url, msgs, args.max_tokens, args.seed)
                results.append(extract_record(task, resp, wall))
            except Exception as e:
                results.append({"id": task["id"], "category": task["category"], "ok": False, "error": repr(e)})
    finally:
        try:
            proc.terminate(); proc.wait(timeout=10)
        except Exception:
            try: proc.kill()
            except Exception: pass
        try:
            log_fh.flush(); log_fh.close()
        except Exception: pass
        time.sleep(0.2)

    rows = []
    for r in results:
        if not r.get("ok"):
            rows.append(r)
            continue
        tm = r.get("timings") or {}
        rows.append({
            "id": r["id"], "category": r["category"], "ok": True,
            "prompt_tokens": r.get("prompt_tokens"), "completion_tokens": r.get("completion_tokens"),
            "prompt_n": tm.get("prompt_n"), "cache_n": tm.get("cache_n"), "prompt_ms": tm.get("prompt_ms"),
            "predicted_n": tm.get("predicted_n"), "predicted_ms": tm.get("predicted_ms"),
            "predicted_per_second": tm.get("predicted_per_second"),
            "draft_n": tm.get("draft_n"), "draft_n_accepted": tm.get("draft_n_accepted"),
            "wall_ms": r.get("wall_ms"), "finish_reason": r.get("finish_reason"),
            "content_preview": r.get("content_preview"),
            "content_sha256": r.get("content_sha256"),
            "content": r.get("content"),
        })

    def med(key):
        vals = [row.get(key) for row in rows if row.get("ok") and row.get(key) is not None]
        return round(statistics.median(vals), 3) if vals else None

    agg = {
        "n_ok": sum(1 for row in rows if row.get("ok")),
        "median_predicted_tps": med("predicted_per_second"),
        "mean_predicted_tps": round(statistics.mean([row["predicted_per_second"] for row in rows if row.get("ok") and row.get("predicted_per_second") is not None]), 3) if any(row.get("ok") for row in rows) else None,
        "median_prompt_ms": med("prompt_ms"),
        "median_wall_ms": med("wall_ms"),
        "sum_draft_n": sum((row.get("draft_n") or 0) for row in rows if row.get("ok")),
        "sum_draft_n_accepted": sum((row.get("draft_n_accepted") or 0) for row in rows if row.get("ok")),
    }
    sum_draft = agg["sum_draft_n"]
    agg["draft_accept_rate"] = round(agg["sum_draft_n_accepted"] / sum_draft, 4) if sum_draft else None
    sum_pred = sum((row.get("predicted_n") or 0) for row in rows if row.get("ok"))
    agg["sum_predicted_n"] = sum_pred
    # timings in llama.cpp server may report draft_n per step totals or per request; keep raw sums and derived rate only

    result = {"meta": meta, "rows": rows, "aggregate": agg, "server_log": parse_log(log_path)}
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"out": str(out_path), "log": str(log_path), "config": meta["config"], "aggregate": agg}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
