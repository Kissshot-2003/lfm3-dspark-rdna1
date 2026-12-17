# WP1 Environment Fingerprint

- Collected: 2026-12-17
- OS: Microsoft Windows 11 Professional for Workstations, Version 10.0.26300, Build 26300
- System: MS-7B86; AMD Ryzen 5 5600 6-Core; RAM 31.9 GB
- GPU: AMD Radeon RX 5700 XT 8GB (RDNA1 / gfx1010), driver 32.0.21030.2001, Vulkan device API 1.4.315, deviceID 0x731f, AMD proprietary driver 25.10.30.02
- Vulkan backend facts (ggml): `Vulkan0: AMD Radeon RX 5700 XT (8176 MiB, 7382 MiB free) | fp16: 1, bf16: 0, fp8: 0, matrix cores: none, warp size: 32, shared memory: 32768`
- llama.cpp: release `b13373`, commit `677fdb7db2d8805896a99f1227a249238c710da5`, official Windows Vulkan x64 prebuilt (`llama-server.exe`, build 13373)
- Python: 3.14.8; packages used by harness: requests
- Runtime flags used for benchmark: `-ngl 99 -fa on --jinja --reasoning off`, drafter `-ngld 99`, `--spec-type draft-dspark --spec-draft-n-min 0 --spec-draft-n-max N --spec-draft-p-min P`, `ctx=8192`, `temperature=0`, `seed=42`, non-streaming
- Models (via hf-mirror):
  - `LiquidAI/LFM3-1.7B-GGUF`: Q4_K_M 1048.7 MiB, Q8_0 1760.7 MiB, F16 3306 MiB
  - `rasyosef/LFM3-1.7B-DSpark-GGUF`: Q8_0 328.6 MiB, F16 611.3 MiB
- Note: `--reasoning off` was passed to server, but LFM3 responses under these prompts still contained thinking-style text; generation token counts/time are unaffected as benchmark targets raw decode throughput.

Detailed host fingerprint (same machine) also recorded in `../WP2-hybrid-state-reuse/docs/01-environment.md`.
