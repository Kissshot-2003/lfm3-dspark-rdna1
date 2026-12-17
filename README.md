# LFM3-1.7B × DSpark on AMD RX 5700 XT (RDNA1 / Vulkan)

在 8GB 的 AMD RX 5700 XT（RDNA1，Windows 11，Vulkan）上实测 **DSpark 投机解码** 对 **Liquid AI LFM3-1.7B** 的收益边界、置信度阈值（`p-min`）校准、显存占用与多任务表现。

> **English TL;DR**: Measured DSpark speculative decoding (`rasyosef/LFM3-1.7B-DSpark`) for LFM3-1.7B on an RX 5700 XT 8GB (RDNA1, Vulkan, llama.cpp b13373). On the **F16** target, DSpark gives **+50% median throughput at 64 output tokens and +64% at 256 tokens** (9 tasks; math/code/structured 1.3-1.8x), but Chinese/French tasks regress to 0.84-0.86x. On **Q4_K_M / Q8_0 targets DSpark is slower** for every tested `n-max`/`p-min`. If Q4 quality is acceptable, **Q4_K_M without DSpark remains fastest** (183.8 tok/s median vs 131.9 for F16+DSpark). Greedy text on Vulkan is not guaranteed bit-exact vs baseline (7/9 full-content sha256 matches at 256 tokens).

## 核心结果

| 策略（9 任务） | max_tokens=64 median / mean tok/s | max_tokens=256 median / mean tok/s |
|---|---|---|
| **Q4_K_M baseline** | **177.3 / 175.4** | **183.8 / 184.0** |
| F16 baseline | 78.1 / 77.8 | 80.6 / 80.4 |
| F16 + DSpark Q8_0 (n-max=2, p-min=0) | 117.4 / 109.9 | 131.9 / 115.3 |
| F16 adaptive（英文开 DSpark，多语言回退 F16 baseline，oracle 路由） | 117.4 / 113.0 | 131.9 / 118.0 |

F16 target 下 DSpark（n-max=2,p=0）逐任务（max_tokens=64）：

| 任务 | 相对 F16 baseline | 任务 | 相对 F16 baseline |
|---|---|---|---|
| math_train | **1.86×** | struct_paris | **1.77×** |
| code_fib | **1.84×** | math_mul | **1.61×** |
| code_pal | **1.51×** | qa_sky / qa_tcp | 1.27× / 1.24× |
| zh_quantum（中文） | **0.80×** | fr_lfm（法语） | **0.85×** |

要点：

- **F16 target 是 RX 5700 XT 上 DSpark 有效的必要条件**：F16 + DSpark Q8_0，`n-max=2`，`p-min=0`，约 4.3 GiB 显存（target 3298 MiB + draft 321 MiB + KV/compute，全部层 offload 到 Vulkan0）。
- **量化 target 上全部负收益**：Q4_K_M 最佳 162.4 vs baseline 180.5 tok/s（-10%）；Q8_0 最佳约 -12%。`p-min` 越高草稿接受率越高（最高 ~84–87%）但吞吐反而下降，最优在 `p-min=0~0.2`。
- **多语言回退**：中文/法语草稿接受率低，F16+DSpark 约 0.80–0.86×，应回退 baseline。
- **部署建议**：若 Q4_K_M 质量可接受，直接用 Q4_K_M baseline（183.8 tok/s @256，全面快于 F16+DSpark 的 131.9）；只有必须使用 F16 精度时，英文数学/代码/结构化/QA 任务用 F16+DSpark，多语言回退 F16 baseline。
- **贪心等价性**：64 tokens 时 9/9 preview 一致；256 tokens 完整内容 sha256 **7/9 一致**，2 个任务出现同义改写差异且同配置重复输出一致（归因 Vulkan 上批量验证与逐 token 解码数值路径差异，非随机错误）。

完整技术报告见 **[REPORT.md](REPORT.md)**；分阶段数据见 `results/`。

## 环境

- Windows 11（Build 26300），AMD Ryzen 5 5600，31.9GB RAM
- GPU：AMD Radeon RX 5700 XT 8GB（RDNA1/gfx1010），驱动 32.0.21030.2001，Vulkan0 8176 MiB（`fp16=1, bf16=0, matrix cores=none`）
- llama.cpp `b13373`（commit `677fdb7d`，官方 Windows Vulkan 预编译包）
- target：`LiquidAI/LFM3-1.7B-GGUF` Q4_K_M / Q8_0 / F16；drafter：`rasyosef/LFM3-1.7B-DSpark-GGUF` Q8_0 / F16（Apache-2.0）
- 模型权重不随仓库分发，用脚本从 hf-mirror 下载（见下）

## 快速开始（复现）

```powershell
# 1) 下载 llama.cpp b13373 Windows Vulkan 预编译包到 third_party/llama-bin-b13373
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/fetch_llama.ps1

# 2) 下载 target 与 drafter GGUF 到 models/（hf-mirror，可断点续传）
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/download_models.ps1

# 3) 最优 F16 + DSpark 配置（n-max=2, p-min=0），9 任务，256 tokens
python experiments/bench_dspark.py `
  --server-exe third_party\llama-bin-b13373\llama-server.exe `
  --target models\LFM3-1.7B-F16.gguf `
  --drafter models\LFM3-1.7B-DSpark-Q8_0.gguf `
  --n-max 2 --p-min 0 --tasks all --max-tokens 256 --log-verbosity 4 `
  --out results\raw\repro_f16_dspark.json

# 4) F16 baseline 对照（--drafter none）
python experiments\bench_dspark.py --server-exe third_party\llama-bin-b13373\llama-server.exe `
  --target models\LFM3-1.7B-F16.gguf --drafter none --tasks all --max-tokens 256 `
  --out results\raw\repro_f16_base.json

# 5) 策略级对照（Q4 baseline vs F16 baseline vs F16+DSpark vs adaptive）
python experiments\analyze_policies.py
```

> 若直连 GitHub Releases 较慢，可给 `fetch_llama.ps1` 传 `-BaseUrl https://gh-proxy.com/https://github.com/ggml-org/llama.cpp/releases/download`，或手动解压 b13373 包到 `third_party/llama-bin-b13373`。

## 仓库结构

```
├── REPORT.md                       # 完整技术报告
├── LICENSE                         # MIT（代码与文档）
├── README.md
├── docs/
│   ├── 00-proposal.md              # 开题方案
│   └── 01-environment.md           # 环境指纹
├── experiments/
│   ├── bench_dspark.py             # 基准脚本（server 启动、warmup、9 任务、timings/日志/显存）
│   └── analyze_policies.py         # 策略级对照汇总
├── scripts/
│   ├── fetch_llama.ps1
│   └── download_models.ps1
├── notes/log.md                    # 工作日志
└── results/
    ├── 2026-12-17-initial-sweep.md
    ├── 2026-12-17-full-sweep-f16.md
    ├── 2026-12-17-long-memory-policy.md
    ├── 2026-12-17-policy-analysis.md
    └── raw/                        # 原始 wp1_*.json / smoke_*.json 与 server 日志
```

`models/` 与 `third_party/` 被 `.gitignore` 排除，不随仓库分发。

## 限制

- 单张 RX 5700 XT / Windows 11 / Vulkan / llama.cpp b13373；未覆盖 Linux RADV、其他 GPU。
- 9 个手写 prompt、单 seed（42）、每配置单次运行（显然存在运行间噪声，但任务间与配置间差异显著）。
- 未测 Q4_K_M 与 F16 的质量差异；“Q4 可接受”是部署前提，不是本文测量结论。
- confidence head 的原始数值未导出，仅通过 `--spec-draft-p-min` 阈值与接受率曲线间接评估。
- Vulkan 上 DSpark 与 baseline 长输出非 bit-exact（见 REPORT.md §3.7）。

## 许可与致谢

- 本仓库自有代码与文档：MIT（见 `LICENSE`）。
- 模型权重：LFM3 为 LFM Open License v1.0；DSpark drafter 与相关训练代码为 Apache-2.0；llama.cpp 为 MIT。
- 感谢 `LiquidAI`、`rasyosef` 与 `ggml-org/llama.cpp` 的开源工作。
- 本仓库实验脚本、数据整理与技术报告在 AI coding agent 协助下完成；作者对全部内容负责。
