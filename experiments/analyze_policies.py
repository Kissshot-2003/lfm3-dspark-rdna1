#!/usr/bin/env python3
"""Summarize measured WP1 configurations into policy-level comparisons.

Policies on the same 9 tasks / same max_tokens:
  A. Q4_K_M baseline (fastest quantized target)
  B. F16 baseline
  C. F16 + DSpark (n-max=2, p-min=0)
  D. F16 adaptive: DSpark for tasks where it beat F16 baseline, else F16 baseline (oracle language/task route)

Uses per-task predicted_per_second from results/raw/wp1_*.json files.
"""
from __future__ import annotations

import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "results" / "raw"


def load(name: str) -> dict:
    d = json.loads((RAW / name).read_text(encoding="utf-8"))
    return {r["id"]: r for r in d["rows"] if r.get("ok")}


def describe(tps_by_task: dict[str, float]) -> dict:
    vals = list(tps_by_task.values())
    return {
        "median": round(statistics.median(vals), 1),
        "mean": round(statistics.mean(vals), 1),
        "min": round(min(vals), 1),
        "max": round(max(vals), 1),
    }


def main():
    sets = [
        ("max_tokens=64", "wp1_f16_baseline_all9.json", "wp1_f16_dq8_n2_p0_all9.json", "wp1_q4_baseline_all9.json"),
        ("max_tokens=256", "wp1_f16_baseline_all9_mt256.json", "wp1_f16_dq8_n2_p0_all9_mt256.json", "wp1_q4_baseline_all9_mt256.json"),
    ]
    lines = ["# WP1 策略级对照（9 任务，同 max_tokens）", ""]
    for title, f16b_f, f16d_f, q4b_f in sets:
        f16b = load(f16b_f)
        f16d = load(f16d_f)
        q4b = load(q4b_f)
        tasks = list(f16b.keys())
        p_f16b = {t: f16b[t]["predicted_per_second"] for t in tasks}
        p_f16d = {t: f16d[t]["predicted_per_second"] for t in tasks}
        p_q4b = {t: q4b[t]["predicted_per_second"] for t in tasks}
        p_adapt = {t: max(p_f16b[t], p_f16d[t]) for t in tasks}
        rows = []
        for t in tasks:
            rows.append({
                "task": t,
                "category": f16b[t]["category"],
                "f16_base": round(p_f16b[t], 1),
                "f16_dspark": round(p_f16d[t], 1),
                "dspark_vs_f16": round(p_f16d[t] / p_f16b[t], 3),
                "adaptive_f16": round(p_adapt[t], 1),
                "adaptive_vs_f16": round(p_adapt[t] / p_f16b[t], 3),
                "q4_base": round(p_q4b[t], 1),
                "q4_vs_f16_dspark": round(p_q4b[t] / p_f16d[t], 3),
                "q4_vs_f16": round(p_q4b[t] / p_f16b[t], 3),
            })
        s_b = describe(p_f16b); s_d = describe(p_f16d); s_a = describe(p_adapt); s_q = describe(p_q4b)
        lines += [f"## {title}", ""]
        lines += ["| 策略 | median tok/s | mean tok/s | min | max |", "|---|---|---|---|---|"]
        lines += [
            f"| Q4_K_M baseline | {s_q['median']} | {s_q['mean']} | {s_q['min']} | {s_q['max']} |",
            f"| F16 baseline | {s_b['median']} | {s_b['mean']} | {s_b['min']} | {s_b['max']} |",
            f"| F16 + DSpark (n2,p0) | {s_d['median']} | {s_d['mean']} | {s_d['min']} | {s_d['max']} |",
            f"| F16 adaptive (oracle route) | {s_a['median']} | {s_a['mean']} | {s_a['min']} | {s_a['max']} |",
            "",
        ]
        lines += ["| 任务 | 类别 | F16 base | F16+DSpark | DSpark/F16 | Q4 base | Q4/F16+DSpark |", "|---|---|---|---|---|---|---|"]
        for r in rows:
            lines.append(f"| {r['task']} | {r['category']} | {r['f16_base']} | {r['f16_dspark']} | {r['dspark_vs_f16']}x | {r['q4_base']} | {r['q4_vs_f16_dspark']}x |")
        lines.append("")
        # headline ratios
        lines.append(f"- F16 + DSpark vs F16 baseline: median ratio {round(statistics.median([p_f16d[t]/p_f16b[t] for t in tasks]),3)}x, mean ratio {round(statistics.mean([p_f16d[t]/p_f16b[t] for t in tasks]),3)}x")
        lines.append(f"- F16 adaptive vs F16 baseline: mean ratio {round(statistics.mean([p_adapt[t]/p_f16b[t] for t in tasks]),3)}x")
        lines.append(f"- Q4 baseline vs F16 baseline: mean ratio {round(statistics.mean([p_q4b[t]/p_f16b[t] for t in tasks]),3)}x; Q4 baseline vs F16+DSpark: mean ratio {round(statistics.mean([p_q4b[t]/p_f16d[t] for t in tasks]),3)}x")
        lines.append("")
    out = "\n".join(lines) + "\n"
    (ROOT / "results" / "2026-12-17-policy-analysis.md").write_text(out, encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
