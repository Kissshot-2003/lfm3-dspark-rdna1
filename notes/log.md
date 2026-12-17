# WP1 工作日志

## 2026-12-17（启动）

- 决策：在 WP2 的 A2 因上游已有 open PR（#32358/#30970 等）不能重复提交、B1 需用户确认才可公开动作的前提下，启动原计划的 WP1（完全本地/可自决的研究）。
- 环境与工具：沿用 WP2 的 llama.cpp b13373 预编译包，复制到 `WP1/third_party/llama-bin-b13373/`；WP2 的 Q4_K_M/Q8_0 target 通过 hardlink 放到 `WP1/models/`。经 hf-mirror 下载 `rasyosef/LFM3-1.7B-DSpark-GGUF`：Q8_0（328.6 MiB）、F16（611.3 MiB）。
- 写完 `docs/00-proposal.md`（研究问题、假设、实验矩阵、指标、里程碑、风险）与 `experiments/bench_dspark.py`（单配置启动 server + warmup + 9 个任务 prompt，抓 timings/usage/日志）。
- DSpark 加载正常：`adding speculative implementation 'draft-dspark'`, `n_max=4, n_min=0, p_min=0.00`, `block_size=8`, `n_extract=4`, `sample_from_anchor=true`。timings 中 `draft_n` 为生成草稿 token 数、`draft_n_accepted` 为被接受草稿 token 数；server 日志输出 `draft acceptance = rate, mean len`。
- 首轮扫描（max_tokens=64，temperature=0，seed=42，`-ngl 99 -fa on --reasoning off`）：
  - Q4_K_M（4 任务 math_mul/code_fib/qa_sky/zh_quantum）：baseline 180.5 tok/s；DSpark Q8_0 p-min=0 时 n-max=2: 162.4 (-10.0%, acc 112/275=40.7%)；n-max=4: 104.3 (-42.2%, 128/479)；n-max=6: 84.0 (-53.4%, 129/706)；n-max=8: 58.3 (-67.7%, 118/1005)。
  - Q8_0（3 任务 math_mul/code_fib/zh_quantum）：baseline 134.0 tok/s；DSpark Q8_0 p-min=0 n-max=4: 130.6 (-2.5%, 94/369)；n-max=8: 97.4 (-27.3%, 96/705)。
  - 单任务日志：math_mul acc 39/91 (42.9%, mean len 2.70)；code_fib 44/74 (59.5%, mean len 3.32)；zh_quantum 10/204 (4.9%, mean len 1.19) → 语言/任务差异极大。
- 初步结论：在 5700XT Vulkan + 量化 target 上 DSpark 目前全部负收益；与 Liquid 官方“量化 target 收益小”一致。结果写入 `results/2026-12-17-initial-sweep.md` 并更新 README。
- 下一步：p-min 阈值扫描（Q4 n-max=2 / Q8 n-max=4）；按任务/语言拆分；尝试 F16 target（3.47GB，8GB 显存可行性）；自适应/负结果报告。

## 2026-12-17 续（p-min 扫描、F16 target、全任务拆分）

- 下载 `LFM3-1.7B-F16.gguf`（3306 MiB）成功；8GB 显存可运行（启动 memory-fitting 警告但不影响，F16 baseline 79.8 tok/s、DSpark 116+ tok/s）。
- F16 target 4 任务：baseline 79.8；DSpark Q8_0 n-max=1 p0 105.7 (+32.5%)；n2 p0 **116.3 (+45.7%)**；n2 p0.2 116.1、p0.4 114.6、p0.6 104.0、p0.8 92.3；n4 p0 109.8 (+37.6%)；n8 p0.4 53.7 (-32.7%)；F16 drafter n2 p0 113.6 (+42.4%)。最佳配置 Q8_0 drafter n-max=2 p-min=0。
- F16 全 9 任务（baseline median 78.1）：DSpark n2 p0 median 117.4 / mean 109.9（+50% median），9/9 content preview 与 baseline 一致；明细 math_mul 1.61×、math_train 1.86×、code_fib 1.84×、code_pal 1.51×、qa_sky 1.27×、qa_tcp 1.24×、struct_paris 1.77×、zh_quantum 0.80×、fr_lfm 0.85×。F16 n4 p0 all9 median 100.8（全面弱于 n2）。→ 自适应策略：英文/代码/结构化用 DSpark n2，多语言回退 baseline。
- Q4_K_M p-min 扫描（4 任务 baseline 180.5）：n2 p0/.2/.4/.6/.8 = 162.4/153.6/154.1/143.7/135.3 tok/s；接受率 40.7/44.4/59.6/72.5/83.9%（单调升，吞吐降）。n8 p0/.2/.4/.6/.8 = 58.3/65.0/78.0/77.7/72.3。Q8_0（4 任务 baseline 132.9）：n4 p0/.2/.4/.6/.8 = 110.0/106.8/116.4/112.6/99.2 tok/s；接受率 25.8/32.6/51.7/71.6/81.1%。量化 target 均负收益。
- Q4_K_M 全 9 任务：baseline median 177.3 → DSpark n2 p0 171.1（-3.5%）；math_train 1.12×、code_fib 1.07×、code_pal 1.02×、struct 1.02× 略正，math_mul 0.96、qa 0.86/0.78、zh 0.53、fr 0.52。
- 结论：**F16 target + DSpark n-max=2 p-min=0 是有效配置（英文任务 1.2–1.9×，9 任务 median +50%）**；量化 target 负收益；DSpark confidence head 随 p-min 阈值校准良好（接受率单调升）但高阈值减少提交 token 导致吞吐下降。
- 结果写入 `results/2026-12-17-full-sweep-f16.md`，README 更新。下一步：自适应路由原型/显存核实/长输出复核与报告。

## 2026-12-17 续二（长输出、显存核实、策略级对照）

- 显存核实（--log-verbosity 4）：F16 baseline offloaded 25/25 layers，Vulkan0 模型 buffer 3298.17 MiB + KV 96+7.5 + RS 0.61 + compute 73.77 ≈ 3.48 GiB；F16+DSpark Q8_0 额外 draft model buffer 320.74 MiB（5/5 layers）+ draft KV 16+4.5 + compute 316.5/504.5 + layer input 64 ≈ 4.3 GiB 合计，8GB 足够。memory-fitting 警告仅估算阶段，实际全部层在 GPU。
- bench_dspark.py 增强：支持 `--log-verbosity`，响应保存完整 content 与 content_sha256。
- 长输出 max_tokens=256 全 9 任务：F16 baseline median 80.6 / mean 80.4 tok/s；F16+DSpark(n2,p0) median 131.9 / mean 115.3（median +63.6%）；Q4 baseline median 183.8 / mean 184.0。任务：math_mul 1.67×、math_train 1.75×、code_fib 1.67×、code_pal 1.64×、qa_sky 1.31×、qa_tcp 1.35×、struct_paris 1.82×、zh_quantum 0.84×、fr_lfm 0.86×。完整 sha256 7/9 与 baseline 一致；code_pal 与 qa_tcp 在长输出出现同义改写差异（约 char 232 / 716 分叉）；同配置重复 2 次 DSpark 输出完全一致（deterministic），归因于批量验证数值路径与逐 token 解码差异在 Vulkan 上触发近票翻转（与社区 Vulkan 报告一致），非随机/状态错误。
- 策略级分析脚本 `experiments/analyze_policies.py` 输出 `results/2026-12-17-policy-analysis.md`：mt64/256 下 Q4 baseline 全部任务最快（median 177.3/183.8）；F16+DSpark vs F16base mean 1.416×/1.434×，oracle F16 路由 mean 1.455×/1.468×；Q4 baseline vs F16+DSpark mean 1.742×/1.726×。核心结论：若 Q4 质量可接受则只用 Q4 baseline（量化 2.29× 优于 DSpark 1.4–1.6×）；仅当必须 F16 精度时用 F16+DSpark 英文任务、多语言回退 F16 baseline；p-min 最优 0–0.2。
- 写入 `results/2026-12-17-long-memory-policy.md`，README 更新。WP1 主体研究完成，下一步整理公开报告/仓库。

## 2026-12-17 收尾（独立公开仓库）

- 撰写最终技术报告 `REPORT.md`、重建仓库落地页 `README.md`、新增 `LICENSE`（MIT）、`.gitignore`（排除 models/third_party）、`scripts/fetch_llama.ps1`、`scripts/download_models.ps1`、`docs/01-environment.md`。
- 在 `WP1-confidence-spec-decoding/` 初始化独立 git 仓库（main 分支），提交 `9a01f14`（115 files，含 REPORT/README/scripts/docs/notes/results/raw；不含模型权重与第三方二进制）。
- 创建并推送公开 GitHub 仓库：https://github.com/Kissshot-2003/lfm3-dspark-rdna1 （public，main 分支）。
- WP1 研究主体与开源发布完成；根 README 已更新链接。WP2 仍保留在本地，A2 与上游 open PR 重叠不提交、B1 待用户确认后才做公开动作。
