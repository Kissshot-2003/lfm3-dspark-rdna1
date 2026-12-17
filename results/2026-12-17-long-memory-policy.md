# WP1：长输出复核、F16 显存核实与策略级对照（2026-12-17 续）

> 环境同前：RX 5700 XT 8GB Vulkan0，llama.cpp b13373 预编译包，`-ngl 99 -fa on --jinja --reasoning off`，drafter `-ngld 99`，temperature=0，seed=42，ctx=8192。新脚本参数：`bench_dspark.py --log-verbosity 4` 保存完整日志，响应同时保存完整 `content` 与 `content_sha256`。

## 1. F16 显存核实（全部层在 GPU，8GB 足够）

从 `--log-verbosity 4` 日志（`wp1_f16_baseline_all9_mt256.log`、`wp1_f16_dq8_n2_p0_all9_mt256.log`）：

| 组件 | F16 baseline | F16 + DSpark Q8_0 |
|---|---|---|
| Target model buffer (Vulkan0) | 3298.17 MiB（offloaded 25/25 layers） | 3298.17 MiB（25/25） |
| Target KV buffer | 96.00 + 7.50 MiB | 96.00 + 7.50 MiB |
| Target recurrent/RS buffer | 0.61 MiB | 1.83 MiB |
| Target compute buffer | 73.77 MiB | 73.77 MiB |
| Draft model buffer | — | **320.74 MiB（offloaded 5/5 layers）** |
| Draft KV buffer | — | 16.00 + 4.50 MiB |
| Draft compute buffer | — | 316.50 / 504.49 MiB（sched reserve） |
| Draft layer input buffer | — | 64.00 MiB |
| 合计估算 | **~3.48 GiB** | **~4.3 GiB**（余 ~3 GiB 空闲） |

- 日志中 `failed to measure the memory of the extra model, fitting without it` 仅发生在 `common_fit_params` 的“额外模型显存估算”阶段（dflash 临时 ctx 需要 ctx_other）；实际加载时 target 与 draft 均显示 `offloaded 25/25` / `5/5 layers to GPU`，Vulkan0 空闲从 3865 MiB 继续分配给 draft，说明**并非 CPU 回退**。
- 结论：8GB RX 5700 XT 上 F16 target + Q8_0 drafter + 8K ctx 稳定可运行；更长 ctx 需按 12 KiB/token（global KV）计算余量。

## 2. 长输出复核（max_tokens=256，全 9 任务）

`results/raw/wp1_f16_baseline_all9_mt256.json`、`wp1_f16_dq8_n2_p0_all9_mt256.json`、`wp1_q4_baseline_all9_mt256.json`：

| 任务 | 类别 | F16 baseline tok/s | F16 + DSpark(n2,p0) tok/s | DSpark / F16 | Q4 baseline tok/s | Q4 / F16+DSpark | 完整内容 sha256 与 baseline 一致 |
|---|---|---|---|---|---|---|---|
| math_mul | math_reasoning | 80.8 | 134.9 | 1.67× | 185.2 | 1.37× | ✓ |
| math_train | math_reasoning | 80.7 | 141.4 | 1.75× | 184.7 | 1.31× | ✓ |
| code_fib | code | 80.6 | 134.9 | 1.67× | 184.6 | 1.37× | ✓ |
| code_pal | code | 80.6 | 131.9 | 1.64× | 183.7 | 1.39× | ✗ |
| qa_sky | qa_writing | 80.2 | 104.9 | 1.31× | 183.8 | 1.75× | ✓ |
| qa_tcp | qa_writing | 79.2 | 106.6 | 1.35× | 183.7 | 1.72× | ✗ |
| struct_paris | structured | 80.1 | 146.1 | **1.82×** | 182.3 | 1.25× | ✓ |
| zh_quantum | multilingual (zh) | 80.6 | 67.7 | **0.84×** | 184.4 | 2.72× | ✓ |
| fr_lfm | multilingual (fr) | 80.7 | 69.4 | **0.86×** | 183.6 | 2.65× | ✓ |
| **汇总** | 9 任务 | median 80.6 / mean 80.4 | **median 131.9 / mean 115.3** | median **1.64×** / mean 1.43× | median 183.8 / mean 184.0 | mean 1.73× | **7/9** |

- 长输出（256 tokens）下 F16+DSpark 收益更大（median 从 64 token 时的 +50% 提高到 **+64%**），因为固定草稿/验证启动开销被更多生成 token 摊薄；任务/语言模式一致：英文数学/代码/结构化 1.3–1.8×，中文/法语 0.84–0.86× 仍回退。
- **贪心等价性注意**：`code_pal` 与 `qa_tcp` 在 256 token 时与 F16 baseline 完整内容 sha256 不一致（64 token 时 9/9 preview 一致；256 token 时 7/9 完全一致）。检查差异位置：`code_pal` 约第 232 字符处 baseline 选 `when / spaces are removed and letters are treated case-insensitively`，DSpark 选 `and all letters are treated as lowercase`（baseline 252 tokens 以 stop 结束，DSpark 256 length）；`qa_tcp` 约第 716 字符处同义改写。用同一 DSpark 配置重复运行 2 次（`wp1_determinism_run1/2.json`），**DSpark 输出完全可复现**（两次 sha256 与首次 DSpark 一致，仍不等于 baseline）→ 并非随机噪声，而是**批量验证与单 token 顺序解码的数值路径不同**，在 Vulkan 上触发近似平票翻转；与社区 Vulkan 报告“temperature 0 输出不保证逐 token 相同”一致。报告需明确：DSpark 在 Vulkan 上语义/质量接近但非 bit-exact；若要求与 baseline 逐 token 一致需注意。

## 3. 策略级对照（9 任务，median/mean tok/s）

从 `experiments/analyze_policies.py` 生成（完整表见 `results/2026-12-17-policy-analysis.md`）：

| 策略 | max_tokens=64 median / mean | max_tokens=256 median / mean | 相对 F16 baseline (256) | 相对 Q4 baseline (256) |
|---|---|---|---|---|
| **Q4_K_M baseline** | 177.3 / 175.4 | **183.8 / 184.0** | 2.29× | 1.00× |
| F16 baseline | 78.1 / 77.8 | 80.6 / 80.4 | 1.00× | 0.44× |
| F16 + DSpark (n2, p0) | 117.4 / 109.9 | 131.9 / 115.3 | 1.43× mean（median 1.64×） | 0.58× |
| F16 adaptive（DSpark 仅英文任务，多语言回退 F16 baseline，oracle 路由） | 117.4 / 113.0 | 131.9 / 118.0 | 1.47× mean（median 1.64×） | 0.64× |

**关键结论（诚实版）**：

1. **如果 Q4_K_M 的质量可接受，Q4_K_M baseline 在所有 9 个任务上都是绝对吞吐赢家**（median 183.8 tok/s @256 tokens）；F16 + DSpark 即使最好的英文任务也只有 132–146 tok/s（比 Q4 baseline 慢 1.25–1.39×），多语言慢 2.6–2.7×。因此在 5700XT 上，**量化本身带来的 2.29× 加速大于 F16+DSpark 的 1.43–1.64× 加速**，纯追求吞吐时不需要 DSpark。
2. **只有必须使用 F16 精度/质量时**（如不能接受 Q4 量化误差），F16 + DSpark(n-max=2,p-min=0) 才是有价值的加速手段：英文数学/代码/结构化任务相对 F16 baseline 1.3–1.82×；中文/法语反而变慢，应回退 F16 baseline（或接受 Q4 baseline），oracle 语言路由相对 F16 baseline mean +47%。
3. 置信度调度方面：p-min 阈值能提高草稿接受率（单调上升）但不会提升吞吐；最优固定配置为 F16 target + Q8_0 drafter + n-max=2 + p-min=0。量化 target 上 DSpark 全配置负收益；在 Vulkan 上 DSpark 与 baseline 贪心文本不保证 bit-exact（长输出 7/9 一致）。

## 4. WP1 结论摘要

- RQ1 收益边界：**F16 target 上正收益（英文 1.3–1.8×，median +50%~+64%），Q4/Q8 量化 target 上负收益；整体部署若允许 Q4 则 Q4 baseline 最快**。
- RQ2 校准：p-min 阈值与接受率单调一致（confidence head 有排序能力），但高阈值减少提交 token 导致吞吐下降；p-min 最优在 0–0.2。
- RQ3 自适应：F16 强制场景下按语言/任务路由（英文任务开 DSpark，中文/法语回退）避免回退；但 Q4 baseline 仍快于 F16+DSpark，因此优先级是先决定精度预算，再决定是否启用 DSpark。
- 后续：整理 WP1 最终报告/开源仓库；若需继续实验可做更长输出/多轮/重复统计或不同温度/采样，以及探索更激进的量化（Q3/Q2）基线对比。
