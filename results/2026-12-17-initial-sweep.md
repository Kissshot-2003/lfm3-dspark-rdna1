# WP1 初步结果：DSpark 在 RX 5700 XT + 量化 LFM3-1.7B 上的首轮扫描（2026-12-17）

> 环境：Windows 11 + RX 5700 XT 8GB（Vulkan0），llama.cpp 官方 b13373 预编译包（`third_party/llama-bin-b13373`），`-ngl 99 -fa on --jinja --reasoning off`，drafter 同样 `-ngld 99`，temperature=0、seed=42，`--spec-type draft-dspark --spec-draft-n-min 0 --spec-draft-p-min 0`。
> 脚本：`experiments/bench_dspark.py`。每个配置新起 server，先发 1 次短 warmup，再按固定顺序跑任务；`max_tokens=64`。
> 原始数据：`results/raw/smoke_*.json`、`results/raw/wp1_*.json` 及同名 `.log`。

## 1. DSpark 加载与 timings 字段确认

DSpark drafter `rasyosef/LFM3-1.7B-DSpark-GGUF`（Q8_0，328.6 MiB；另下载 F16 611.3 MiB）在 b13373 上正常加载：

```
loading draft model 'models\LFM3-1.7B-DSpark-Q8_0.gguf'
adding speculative implementation 'draft-dspark'
- n_max=4, n_min=0, p_min=0.00
- block_size=8, mask_token_id=125033, n_extract=4
- sample_from_anchor=true, has_markov_context=false
```

每个响应 `timings` 包含 `draft_n`（生成的草稿 token 总数）与 `draft_n_accepted`（被 target 接受的草稿 token 数）；server 日志同时输出 `draft acceptance = rate (accepted/generated), mean len = ...`。
注意：`draft_n_accepted` 是草稿接受数，不是最终生成 token 数；我们记录 `sum_draft_n` / `sum_draft_n_accepted` 与 `draft_accept_rate = accepted / drafted`。

## 2. 首轮扫描（Q4_K_M，4 个任务：math_mul, code_fib, qa_sky, zh_quantum）

| 配置 | median predicted tok/s | 相对 baseline | sum draft_n | sum accepted | draft_accept_rate | 结论 |
|---|---|---|---|---|---|---|
| baseline（无 draft） | 180.5 | — | 0 | 0 | — | — |
| DSpark Q8_0，n-max=2，p-min=0 | 162.4 | **-10.0%** | 275 | 112 | 40.7% | 最接近但仍负收益 |
| DSpark Q8_0，n-max=4，p-min=0 | 104.3 | -42.2% | 479 | 128 | 26.7% | 明显变慢 |
| DSpark Q8_0，n-max=6，p-min=0 | 84.0 | -53.4% | 706 | 129 | 18.3% | 更慢 |
| DSpark Q8_0，n-max=8，p-min=0 | 58.3 | -67.7% | 1005 | 118 | 11.7% | 最慢 |

## 3. Q8_0 target 初扫（3 个任务：math_mul, code_fib, zh_quantum）

| 配置 | median predicted tok/s | 相对 baseline | sum draft_n | sum accepted | draft_accept_rate |
|---|---|---|---|---|---|
| baseline（无 draft） | 134.0 | — | 0 | 0 | — |
| DSpark Q8_0，n-max=4，p-min=0 | 130.6 | **-2.5%** | 369 | 94 | 25.5% |
| DSpark Q8_0，n-max=8，p-min=0 | 97.4 | -27.3% | 705 | 96 | 13.6% |

## 4. 观察与初步结论

- 在 RX 5700 XT（Vulkan，RDNA1，无 BF16/矩阵核）+ **量化 target** 上，p-min=0 的 DSpark 目前**全部为负收益**；`n-max` 越大越慢（草稿接受率随块长下降，但验证/草稿成本更高）。
- Q4_K_M 上 `n-max=2` 是最佳点（-10%），Q8_0 上 `n-max=4` 约 -2.5%；说明 Q8_0 target 的更高验证开销/更慢 baseline（134 vs 180 tok/s）使投机相对成本占比较小，但绝对收益仍未转正。
- 任务差异明显：smoke 中 `math_mul`/`code_fib` 的接受率约 43–59%（mean len 2.7–3.3），中文任务 `zh_quantum` 仅 4.9%（mean len 1.19）→ 任务类型/语言对接受率影响巨大；后续需要按任务分别报告，并优先关注高接受任务能否翻正。
- 与 Liquid 官方“量化 target 上 DSpark 收益小，建议 16-bit target”的提示一致；与社区 RTX 4050 Vulkan 结果部分一致（n-max=8 变慢，但这里 n-max=4 也未转正）。

## 5. 下一步

1. **p-min 阈值扫描**：固定最佳 n-max（Q4: 2，Q8: 4）扫 p-min ∈ {0, 0.2, 0.4, 0.6, 0.8}，看置信度截断能否降低无效验证开销、把高接受任务翻正；同时用接受率 vs p-min 曲线评估 confidence head 的排序/校准。
2. **任务分类型分析**：把 math/code/qa/structured/multilingual 分开汇报加速比与接受长度（english vs 中文/法文）。
3. **F16 target 试验**：下载 `LFM3-1.7B-F16.gguf`（3.47GB）验证 8GB 显存能否容纳 target+drafter；若可行，测试官方推荐配置（16-bit target）在 5700XT 上能否真正加速（预计 baseline 生成更慢但草稿接受率/验证效率可能更高）。
4. **自适应/负结果报告**：若 p-min 扫描仍无法转正，则形成“量化 target + RDNA1 Vulkan 上 DSpark 的边界与负结果”报告，并分析 draft/verify 瓶颈（可加 per-step 日志/计时）。
