# WP1 开题方案：置信度调度投机解码（DSpark）在 RDNA1/Vulkan + 量化 LFM3 上的校准与自适应策略

- 版本：v0.1（2026-12-17）
- 状态：启动（M0：环境、脚本与初步扫描）
- 硬件：Windows 11 + AMD Radeon RX 5700 XT 8GB（RDNA1 / gfx1010，Vulkan0，fp16=1, bf16=0, matrix cores=none）
- 引擎：llama.cpp `b13373`（commit `677fdb7d`，Windows Vulkan 预编译包，与 WP2 相同）
- 模型：
  - target：`LiquidAI/LFM3-1.7B-GGUF`：Q4_K_M（1048.7 MiB，主配置）、Q8_0（1760.7 MiB，对照）；可选 F16（3.47 GiB，若能放入 8GB 显存，官方称 16-bit target 上 DSpark 收益最大）
  - drafter：`rasyosef/LFM3-1.7B-DSpark-GGUF`（Apache-2.0）：Q8_0（328.6 MiB）、F16（611.3 MiB）；RDNA1 无原生 BF16，避免 BF16 drafter

## 1. 背景

- LFM3-1.7B 已有社区训练的 DSpark drafter（`rasyosef/LFM3-1.7B-DSpark`，约 0.3B，4 层 attention + rank-256 Markov head + confidence head，block size 8，32K draft 词表），并发布 GGUF sidecar。
- llama.cpp 主线（b13373）已支持 DSpark：`--spec-type draft-dspark`、`-md` / `-hfd`、`--spec-draft-n-max`、`--spec-draft-n-min`、`--spec-draft-p-min`（按 confidence head 预测接受率截断草稿块，默认 0 关闭）。
- 已有结果的不对称：
  - 原作者（A100 40GB，BF16 target，block size 8）：平均 2.88×（math 3.14×、HumanEval 2.63×），平均接受长度 2.83（math 4.10）；
  - 社区（RTX 4050 Laptop 6GB，Vulkan，Q4_K_M / Q8_0 量化 target）：默认 `n-max=8` 反而变慢（73 → 50.9 tok/s），`n-max=4` 时英文约 +30%；
  - Liquid 官方文档明确提示：量化 target 上 DSpark 收益远小于 16-bit，需在目标硬件实测。
- 我们的环境（RX 5700 XT + Vulkan）与上述桌面 GPU 又不同（更老的 RDNA1、无 BF16/矩阵核、显存 8GB），且 LFM3 在 5700XT 上 baseline 约 170–178 tok/s（Q4_K_M）/~104–125 tok/s（Q8_0），验证核 batch 成本可能使投机解码不一定划算。

## 2. 研究问题

- **RQ1（收益边界）**：在 RX 5700 XT + Vulkan + LFM3-1.7B 量化 target（Q4_K_M / Q8_0；可选 F16）上，DSpark 在哪些 `n-max` / `p-min` / 任务类型下能带来净加速？最坏/最好情况是多少？
- **RQ2（置信度校准）**：DSpark 的 confidence head 在量化 target 下是否仍然校准？如何通过 `--spec-draft-p-min` 阈值扫描 + 日志中的 `draft_n`/`draft_n_accepted` 推断“置信度阈值 vs 实际接受率”的关系？
- **RQ3（自适应调度）**：能否根据 prompt 类型或在线估计的接受率动态选择 `n-max` / `p-min`，稳定优于任何固定配置？

## 3. 假设

- H1：在 Q4_K_M target 上，默认 `n-max=8` 很可能负收益；较小 `n-max`（2/4）在某些任务可能有小幅正收益，但在 5700XT 高 baseline 吞吐下整体净收益有限。
- H2：Q8_0（或 F16）target 上验证成本占比不同，最优 `n-max` / `p-min` 会移动；F16 target 若显存可行可能收益最大（待显存验证）。
- H3：`p-min` 阈值扫描的接受率曲线可近似反映 confidence head 的排序能力；若校准良好，保留高置信前缀可提高每验证 token 的有效产出/计算比。

## 4. 方法

### 4.1 工具与脚本

- `experiments/bench_dspark.py`：启动 llama-server（base 或带 `-md drafter --spec-type draft-dspark ...`），执行预热请求 + 任务集，采集每个响应的 `timings`（`prompt_n`、`prompt_ms`、`predicted_n`、`predicted_ms`、`predicted_per_second`、`draft_n`、`draft_n_accepted` 等）与 `usage`，同时保存 server 日志供显存/警告分析。
- 每个配置独立启动 server；固定 temperature=0、seed=42、`--jinja`、`--reasoning off`、`-fa on -ngl 99`（drafter 同样 offload）；记录完整命令行与 commit。

### 4.2 任务集（初版）

| 类别 | 示例 prompt |
|---|---|
| math_reasoning | 分步计算 27×43；火车 60 km/h 行驶 2.5 小时的行程解释 |
| code | 迭代版 Fibonacci；回文判断函数 |
| qa_writing | 解释天空为何是蓝色（3 句）；TCP vs UDP 三点区别 |
| structured | 输出巴黎 city/country 的 JSON |
| multilingual | 中文解释量子纠缠；法语简短介绍 LFM3 |

每个请求 `max_tokens=128`（后续可按需调整到 192/256 以覆盖完整 thinking+answer）；每配置先发一次无关短 warmup。

### 4.3 实验矩阵

| 因素 | 取值 |
|---|---|
| target | Q4_K_M、Q8_0（可选 F16） |
| drafter | Q8_0、F16（RDNA1 不用 BF16） |
| `--spec-type` | 无（baseline） / `draft-dspark` |
| `--spec-draft-n-max` | 2, 4, 6, 8（block size 8 上限） |
| `--spec-draft-p-min` | 0（默认）、0.2、0.4、0.6、0.8（按阶段扫描） |
| 任务集 | 上述 6 类 8 个 prompt（待补充中/英/法混合） |

### 4.4 指标

- 生成吞吐：`predicted_per_second`、相对同 target baseline 的 speedup（同 prompt 配对）
- 延迟：`prompt_ms`、`wall_ms`（含 warmup 后）
- 投机效率：每响应 `draft_n`、`draft_n_accepted`、平均接受长度（`predicted_n` / 验证轮数或由 `draft_n`/`draft_n_accepted` 推导，字段语义以实测日志为准）、按 `p-min` 的接受率曲线
- 资源：日志中的显存估算（模型 + KV + 计算缓冲）、是否 OOM/回退

### 4.5 里程碑

| 里程碑 | 内容 | 验收 |
|---|---|---|
| **M0 启动（当前）** | 环境确认、drafter 下载、脚本、baseline 与首个 DSpark smoke | 跑通 baseline + 至少一个 DSpark 配置，明确 timings 字段语义 |
| M1 初步扫描 | Q4_K_M/Q8_0 × n-max ∈ {2,4,6,8} × p-min=0（baseline 对照） | 得到每配置吞吐/接受率汇总表，识别是否有正收益区 |
| M2 阈值与校准 | p-min 扫描 + 按任务类型分析；可选 F16 target | 接受率/置信度曲线与最优操作点建议 |
| M3 自适应与报告 | 轻量自适应策略原型 + 完整报告/开源 | 可复现数据 + 结论（含负结果边界） |

## 5. 风险

| 风险 | 应对 |
|---|---|
| 5700XT Vulkan 上 DSpark 可能完全不划算 | 负结果也有价值：给出量化 target/老 GPU 的边界条件与原因拆解 |
| drafter 与 target 同时占显存（8GB） | 先测 Q4_K_M+Q8_0 drafter（约 1.4+0.4GB），F16 target 仅作尝试 |
| timings 字段含义/版本差异 | 先 smoke 打印完整 timings，与日志核对 |
| 量化 target 生成速度本身高（~170 tok/s），小收益被噪声淹没 | 多 prompt 配对统计，固定 warmup；必要时重复 2–3 次 |

## 6. 参考

- DSpark drafter：<https://huggingface.co/rasyosef/LFM3-1.7B-DSpark>；GGUF：<https://huggingface.co/rasyosef/LFM3-1.7B-DSpark-GGUF>
- Liquid AI 投机解码文档：<https://docs.liquid.ai/lfm/key-concepts/speculative-decoding>
- llama.cpp 投机解码文档：<https://github.com/ggml-org/llama.cpp/blob/master/docs/speculative.md>
- 社区 RTX 4050 Vulkan 实测：<https://gist.github.com/yaka0007/8a4ab4b7e882a962cf7af9ea209dd2a6>
- WP2 环境/基线：`../WP2-hybrid-state-reuse/docs/01-environment.md`、`results/2026-12-17-m1-controls.md`
