# WP1 技术报告：DSpark 投机解码在 LiquiAI LFM3-1.7B 与 AMD RX 5700 XT（RDNA1 / Vulkan）上的实测研究

> 版本：2026-12-17
> 项目：LFM3 × DeepInfer 机制开源研究 — WP1（置信度调度投机解码）
> 硬件：Windows 11 + AMD Radeon RX 5700 XT 8GB（RDNA1/gfx1010，Vulkan0）
> 引擎：llama.cpp `b13373`（commit `677fdb7d`，Windows Vulkan 预编译包）
> 许可：代码/数据 MIT；LFM3 权重 LFM Open License v1.0；DSpark drafter Apache-2.0；llama.cpp MIT

## 摘要

本文在 **RX 5700 XT（RDNA1，8GB，Vulkan）** 上实测了社区 DSpark 投机解码器（`rasyosef/LFM3-1.7B-DSpark`，约 0.3B，block size 8，带 confidence head）对 **LFM3-1.7B** 的加速效果。扫描了 Q4_K_M / Q8_0 / F16 三种 target、Q8_0 / F16 两种 drafter、`--spec-draft-n-max ∈ {1,2,4,6,8}`、`--spec-draft-p-min ∈ {0,0.2,0.4,0.6,0.8}` 以及 9 个任务（数学/代码/QA/结构化/多语言，64 与 256 输出 tokens）。

主要结论：

1. **F16 target 是 DSpark 在 5700XT 上有效的必要条件**：F16 + DSpark（Q8_0 drafter，n-max=2，p-min=0）相对 F16 baseline 在 9 任务上 median **+50%（64 tokens）/ +64%（256 tokens）**；英文数学/代码/结构化任务 **1.3–1.82×**，QA 约 1.24–1.35×。
2. **量化 target 上 DSpark 全部负收益**：Q4_K_M 最佳 n-max=2 仍 -10% ~ -15%；Q8_0 最佳约 -12%；`p-min` 提高能单调提升接受率但会降低吞吐。
3. **多语言（中文/法语）是明确回退区**：F16+DSpark 下中文/法语约 **0.84–0.86×**（变慢），需回退 baseline。
4. **如果 Q4_K_M 质量可接受，Q4_K_M baseline 仍是最快方案**（9 任务 median 183.8 tok/s @256，比 F16+DSpark 中位快 1.25–1.39×，比 F16 baseline 快 2.29×）；DSpark 仅在“必须使用 F16 精度”时才有部署价值。
5. **校准**：`p-min` 阈值与接受率单调一致（confidence head 排序有效），但高阈值减少每步提交 token 数，最优在 p-min=0~0.2。
6. **非 bit-exact 注意**：256 tokens 长输出下与 F16 baseline 完整内容 sha256 7/9 一致；2/9 出现同义改写差异且同配置重复可复现，归因于 Vulkan 上批量验证与逐 token 解码的数值路径差异触发近似平票，而非随机错误。

## 1. 背景

- **LFM3-1.7B**（Liquid AI，2026）：1.73B dense tri-hybrid，24 层 = 13 gated short conv + 5 SWA（window 256）+ 6 global attention，GQA 16Q/4KV，128K 词表，256K 上下文，4-bit 约 1GB。RX 5700 XT Vulkan 上 Q4_K_M baseline 约 177–184 tok/s（本机实测），Q8_0 约 133 tok/s，F16 约 80 tok/s。
- **DSpark drafter**（`rasyosef/LFM3-1.7B-DSpark`，Apache-2.0）：约 0.3B，4 层 attention + rank-256 Markov head + confidence head，block size 8，32K draft 词表。llama.cpp `b13373` 已支持 `--spec-type draft-dspark`、`--spec-draft-n-max`、`--spec-draft-p-min`（按 confidence head 预测接受率截断 draft 块）。
- 参考结果：原作者在 A100 BF16 上报平均 2.88×；社区 RTX 4050 Vulkan 量化 target 上默认 n-max=8 变慢、n-max=4 英文约 +30%；Liquid 官方文档提示量化 target 上收益远小于 16-bit target。

## 2. 方法

### 2.1 环境

- OS：Windows 11 专业工作站版 Build 26300；CPU Ryzen 5 5600；RAM 31.9GB
- GPU：AMD Radeon RX 5700 XT 8GB，驱动 32.0.21030.2001，Vulkan0 8176 MiB（7382 free），`fp16=1, bf16=0, matrix cores=none`
- 推理：llama-server `b13373`（官方 Windows Vulkan 预编译包），`-ngl 99 -fa on --jinja --reasoning off`，drafter `-ngld 99`
- 采样：temperature=0，seed=42，ctx=8192，非流式

### 2.2 模型与获取

经 `hf-mirror.com` 下载：

| 角色 | 文件 | 大小 | 来源 |
|---|---|---|---|
| target | `LFM3-1.7B-Q4_K_M.gguf` | 1048.7 MiB | `LiquidAI/LFM3-1.7B-GGUF` |
| target | `LFM3-1.7B-Q8_0.gguf` | 1760.7 MiB | 同上 |
| target | `LFM3-1.7B-F16.gguf` | 3306 MiB | 同上 |
| drafter | `LFM3-1.7B-DSpark-Q8_0.gguf` | 328.6 MiB | `rasyosef/LFM3-1.7B-DSpark-GGUF` |
| drafter | `LFM3-1.7B-DSpark-F16.gguf` | 611.3 MiB | 同上 |

RDNA1 无原生 BF16，未使用 BF16 drafter。

### 2.3 任务集（9 个）

| 任务 ID | 类别 | 内容 |
|---|---|---|
| math_mul | math_reasoning | 分步计算 27×43 |
| math_train | math_reasoning | 60 km/h × 2.5 h 行程解释 |
| code_fib | code | 迭代版 Fibonacci Python 函数 |
| code_pal | code | 回文判断 Python 函数 |
| qa_sky | qa_writing | 三句话解释天空为何蓝 |
| qa_tcp | qa_writing | TCP 与 UDP 三点区别 |
| struct_paris | structured | 输出 `{"city":"Paris","country":"France"}` JSON |
| zh_quantum | multilingual | 中文三句话解释量子纠缠 |
| fr_lfm | multilingual | 法语两句话介绍 LFM3 |

### 2.4 实验脚本

`experiments/bench_dspark.py`：每个配置启动全新 llama-server；先发 1 次无关短 warmup；逐任务请求 `/v1/chat/completions`；采集 `usage`、`timings`（含 `prompt_n`、`prompt_ms`、`predicted_n`、`predicted_ms`、`predicted_per_second`、`draft_n`、`draft_n_accepted`）、完整内容及 sha256、server 日志。`--log-verbosity 4` 用于记录显存/offload 明细。

## 3. 结果

### 3.1 F16 target：n-max 扫描（4 任务，max_tokens=64）

| 配置 | median tok/s | 相对 F16 baseline | draft 接受率 |
|---|---|---|---|
| F16 baseline | 79.8 | — | — |
| DSpark Q8_0, n-max=1, p=0 | 105.7 | +32.5% | 57.2%（91/159） |
| **DSpark Q8_0, n-max=2, p=0** | **116.3** | **+45.7%** | 42.2%（114/270） |
| DSpark Q8_0, n-max=4, p=0 | 109.8 | +37.6% | 28.1%（131/467） |
| DSpark Q8_0, n-max=8, p=0.4 | 53.7 | -32.7% | 42.5%（114/268） |
| DSpark F16 drafter, n-max=2, p=0 | 113.6 | +42.4% | 42.2%（114/270） |

### 3.2 F16 target：p-min 扫描（4 任务，max_tokens=64）

| n-max | p-min=0 | 0.2 | 0.4 | 0.6 | 0.8 |
|---|---|---|---|---|---|
| 2：median tok/s | 116.3 | 116.1 | 114.6 | 104.0 | 92.3 |
| 2：接受率 | 42.2% | 45.2% | 62.5% | 75.0% | 87.2% |
| 4：median tok/s | 109.8 | 108.7 | 111.6 | 100.5 | — |
| 4：接受率 | 28.1% | 36.4% | 59.0% | 77.4% | — |
| 8：median tok/s（p=0.4） | 53.7 | — | — | — | — |

- p-min 越高接受率越高但每步提交 token 越少；吞吐在 p=0/0.2 最佳。

### 3.3 F16 target：9 任务明细（DSpark Q8_0, n-max=2, p-min=0）

| 任务 | 类别 | 64 tok baseline→draft（比例） | 256 tok baseline→draft（比例） | 256 tok 完整内容 = baseline |
|---|---|---|---|---|
| math_mul | math | 76.9 → 123.6（1.61×） | 80.8 → 134.9（1.67×） | ✓ |
| math_train | math | 76.5 → 142.2（1.86×） | 80.7 → 141.4（1.75×） | ✓ |
| code_fib | code | 76.4 → 140.7（1.84×） | 80.6 → 134.9（1.67×） | ✓ |
| code_pal | code | 77.8 → 117.4（1.51×） | 80.6 → 131.9（1.64×） | ✗ |
| qa_sky | QA | 78.6 → 100.0（1.27×） | 80.2 → 104.9（1.31×） | ✓ |
| qa_tcp | QA | 78.9 → 98.2（1.24×） | 79.2 → 106.6（1.35×） | ✗ |
| struct_paris | structured | 78.3 → 138.2（1.77×） | 80.1 → 146.1（1.82×） | ✓ |
| zh_quantum | 中文 | 78.7 → 62.8（0.80×） | 80.6 → 67.7（0.84×） | ✓ |
| fr_lfm | 法语 | 78.1 → 66.1（0.85×） | 80.7 → 69.4（0.86×） | ✓ |
| **median / mean** | — | **78.1→117.4（1.50×）/ 109.9** | **80.6→131.9（1.64×）/ 115.3** | **7/9** |

### 3.4 量化 target：全部负收益

Q4_K_M（4 任务 baseline 180.5 tok/s）：

| 配置 | p=0 | p=0.2 | p=0.4 | p=0.6 | p=0.8 |
|---|---|---|---|---|---|
| n-max=2 median tok/s | 162.4 | 153.6 | 154.1 | 143.7 | 135.3 |
| n-max=2 接受率 | 40.7% | 44.4% | 59.6% | 72.5% | 83.9% |
| n-max=8 median tok/s | 58.3 | 65.0 | 78.0 | 77.7 | 72.3 |

Q8_0（4 任务 baseline 132.9 tok/s）：

| 配置 | p=0 | p=0.2 | p=0.4 | p=0.6 | p=0.8 |
|---|---|---|---|---|---|
| n-max=4 median tok/s | 110.0 | 106.8 | 116.4 | 112.6 | 99.2 |
| n-max=4 接受率 | 25.8% | 32.6% | 51.7% | 71.6% | 81.1% |

Q4_K_M 9 任务（n-max=2,p=0）：baseline median 177.3 → draft 171.1（-3.5%）；仅 math_train 1.12×、code_fib 1.07×、code_pal 1.02×、struct 1.02× 略正；qa_sky 0.86×、qa_tcp 0.78×、zh 0.53×、fr 0.52×。

### 3.5 显存核实（F16 + DSpark）

来自 `--log-verbosity 4` 日志：

- F16 baseline：`offloaded 25/25 layers to GPU`；model buffer 3298.17 MiB + KV 96+7.5 MiB + RS 0.61 + compute 73.77 ≈ **3.48 GiB**。
- F16 + DSpark Q8_0：额外 draft `offloaded 5/5 layers`；draft model buffer 320.74 MiB + draft KV 16+4.5 + compute 316.5/504.5 + layer input 64 ≈ 合计 **~4.3 GiB**，8GB（7349 MiB free）足够。
- memory-fitting 阶段的 `failed to measure the memory of the extra model` 警告不影响实际加载与推理（全部层在 Vulkan0）。

### 3.6 策略级对照（`experiments/analyze_policies.py`）

| 策略 | mt=64 median / mean | mt=256 median / mean |
|---|---|---|
| **Q4_K_M baseline** | **177.3 / 175.4** | **183.8 / 184.0** |
| F16 baseline | 78.1 / 77.8 | 80.6 / 80.4 |
| F16 + DSpark (n2,p0) | 117.4 / 109.9 | 131.9 / 115.3 |
| F16 adaptive（DSpark 仅英文任务，多语言回退 F16 baseline） | 117.4 / 113.0 | 131.9 / 118.0 |

关键结论：**允许 Q4 时 Q4_K_M baseline 在全部 9 任务上吞吐最高**；F16+DSpark 只在必须使用 F16 精度时有意义（英文任务相对 F16 baseline 1.3–1.8×，多语言回退，oracle 路由 mean +47%）。

### 3.7 贪心输出一致性

- 64 tokens：9/9 内容 preview 与 baseline 一致。
- 256 tokens：完整内容 sha256 **7/9 与 baseline 一致**；`code_pal`（约 char 232 分叉：`when / case-insensitively` vs `and all / as lowercase`，baseline 252 tokens stop vs draft 256 length）与 `qa_tcp`（约 char 716 分叉）出现同义改写差异。
- 同一 DSpark 配置重复 2 次（`results/raw/wp1_determinism_run1/2.json`）输出完全一致，仍不等于 baseline → 非随机噪声，归因于 Vulkan 上批量验证与逐 token 解码的数值路径差异触发近似平票翻转，与社区 Vulkan 报告一致。需要 bit-exact 的应用需注意。

## 4. 讨论

- **为什么量化 target 负收益**：Q4/Q8 本身已把 decode 带宽/计算大幅降低（baseline 130–180 tok/s），而 DSpark 需要在同一 GPU 上额外执行 0.3B drafter（5/5 层 + compute 缓冲），验证步也增加计算/同步；当 baseline 已经很快时，单位提交 token 节省的时间低于 drafter+验证开销。F16 target baseline 较慢（~80 tok/s），DSpark 的 +1.4~1.6× 才能体现为净收益。
- **为什么多语言回退**：中文/法语任务 draft 接受率显著低（mean len ~1.1–1.2），额外草稿/验证几乎没有换来提交 token 增加；语言/任务自适应路由是必要修复（英文/代码/结构化开 DSpark，中文/法语回退）。
- **p-min / confidence head**：接受率随 p-min 单调升高说明 confidence head 对草稿可接受性有排序能力；但高阈值截断会减少每步提交 token 数，且在 5700XT 上 drafter 本身相对便宜，故最优策略是 p-min=0~0.2，而不是高阈值。
- **方法限制**：单一 seed、每配置一次运行（任务间相对稳定但缺多次统计）；9 个手写 prompt（非完整基准）；未测 Q4 vs F16 的质量差异（假设 Q4 可接受仅基于常见实践，需按应用验证）；仅 Vulkan/RDNA1；confidence head 原始数值未直接导出，仅通过 p-min 阈值曲线间接评估；长输出贪心与 baseline 非完全 bit-exact。

## 5. 可复现命令

```powershell
# 环境准备（在 WP1 根目录；需联网/hf-mirror）
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/fetch_llama.ps1
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/download_models.ps1

# 最优配置（F16 target + DSpark Q8_0, n-max=2, p-min=0，全 9 任务，256 tokens）
python experiments/bench_dspark.py `
  --server-exe third_party\llama-bin-b13373\llama-server.exe `
  --target models\LFM3-1.7B-F16.gguf `
  --drafter models\LFM3-1.7B-DSpark-Q8_0.gguf `
  --n-max 2 --p-min 0 --tasks all --max-tokens 256 `
  --log-verbosity 4 --out results\raw\repro_f16_dspark.json

# baseline 对照（去掉 --drafter 或 --drafter none）
python experiments\bench_dspark.py --server-exe third_party\llama-bin-b13373\llama-server.exe --target models\LFM3-1.7B-F16.gguf --drafter none --tasks all --max-tokens 256 --out results\raw\repro_f16_base.json

# 策略汇总
python experiments\analyze_policies.py
```

## 6. 数据文件索引

- 首轮扫描：`results/2026-12-17-initial-sweep.md`
- p-min/全任务/F16 扫描：`results/2026-12-17-full-sweep-f16.md`
- 长输出/显存/策略对照：`results/2026-12-17-long-memory-policy.md`
- 策略表：`results/2026-12-17-policy-analysis.md`（由脚本生成）
- 原始 JSON/日志：`results/raw/wp1_*.json`、`smoke_*.json`、`*.log`
- 工作日志：`notes/log.md`、开题方案：`docs/00-proposal.md`

## 7. 引用与致谢

- Liquid AI, *LFM3 Technical Report* (arXiv:2612.00514), *Introducing LFM3* blog, docs.
- `rasyosef/LFM3-1.7B-DSpark`（Apache-2.0）与 `ggml-org/llama.cpp`（MIT）。
- 社区 RX 5700 XT / Vulkan 与 RTX 4050 Vulkan 实测参考（见 `README.md`）。

本仓库实验脚本、数据整理与技术报告在 AI coding agent 协助下完成；作者对全部内容负责。
