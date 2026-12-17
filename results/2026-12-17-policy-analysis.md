# WP1 策略级对照（9 任务，同 max_tokens）

## max_tokens=64

| 策略 | median tok/s | mean tok/s | min | max |
|---|---|---|---|---|
| Q4_K_M baseline | 177.3 | 175.4 | 170.7 | 177.7 |
| F16 baseline | 78.1 | 77.8 | 76.4 | 78.9 |
| F16 + DSpark (n2,p0) | 117.4 | 109.9 | 62.8 | 142.2 |
| F16 adaptive (oracle route) | 117.4 | 113.0 | 78.1 | 142.2 |

| 任务 | 类别 | F16 base | F16+DSpark | DSpark/F16 | Q4 base | Q4/F16+DSpark |
|---|---|---|---|---|---|---|
| math_mul | math_reasoning | 76.9 | 123.6 | 1.608x | 177.6 | 1.437x |
| math_train | math_reasoning | 76.5 | 142.2 | 1.86x | 175.4 | 1.234x |
| code_fib | code | 76.4 | 140.7 | 1.84x | 172.3 | 1.225x |
| code_pal | code | 77.8 | 117.4 | 1.509x | 177.7 | 1.513x |
| qa_sky | qa_writing | 78.6 | 100.0 | 1.272x | 171.8 | 1.717x |
| qa_tcp | qa_writing | 78.9 | 98.2 | 1.244x | 177.7 | 1.81x |
| struct_paris | structured | 78.3 | 138.2 | 1.765x | 170.7 | 1.235x |
| zh_quantum | multilingual | 78.7 | 62.8 | 0.798x | 177.6 | 2.829x |
| fr_lfm | multilingual | 78.1 | 66.1 | 0.846x | 177.3 | 2.682x |

- F16 + DSpark vs F16 baseline: median ratio 1.509x, mean ratio 1.416x
- F16 adaptive vs F16 baseline: mean ratio 1.455x
- Q4 baseline vs F16 baseline: mean ratio 2.254x; Q4 baseline vs F16+DSpark: mean ratio 1.742x

## max_tokens=256

| 策略 | median tok/s | mean tok/s | min | max |
|---|---|---|---|---|
| Q4_K_M baseline | 183.8 | 184.0 | 182.3 | 185.2 |
| F16 baseline | 80.6 | 80.4 | 79.2 | 80.8 |
| F16 + DSpark (n2,p0) | 131.9 | 115.3 | 67.7 | 146.1 |
| F16 adaptive (oracle route) | 131.9 | 118.0 | 80.6 | 146.1 |

| 任务 | 类别 | F16 base | F16+DSpark | DSpark/F16 | Q4 base | Q4/F16+DSpark |
|---|---|---|---|---|---|---|
| math_mul | math_reasoning | 80.8 | 134.9 | 1.669x | 185.2 | 1.373x |
| math_train | math_reasoning | 80.7 | 141.4 | 1.753x | 184.7 | 1.306x |
| code_fib | code | 80.6 | 134.9 | 1.673x | 184.6 | 1.369x |
| code_pal | code | 80.6 | 131.9 | 1.636x | 183.7 | 1.393x |
| qa_sky | qa_writing | 80.2 | 104.9 | 1.309x | 183.8 | 1.751x |
| qa_tcp | qa_writing | 79.2 | 106.6 | 1.345x | 183.7 | 1.724x |
| struct_paris | structured | 80.1 | 146.1 | 1.824x | 182.3 | 1.248x |
| zh_quantum | multilingual | 80.6 | 67.7 | 0.841x | 184.4 | 2.722x |
| fr_lfm | multilingual | 80.7 | 69.4 | 0.86x | 183.6 | 2.647x |

- F16 + DSpark vs F16 baseline: median ratio 1.636x, mean ratio 1.434x
- F16 adaptive vs F16 baseline: mean ratio 1.468x
- Q4 baseline vs F16 baseline: mean ratio 2.289x; Q4 baseline vs F16+DSpark: mean ratio 1.726x

