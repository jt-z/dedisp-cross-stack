# 原始测量记录
测量时间：2026-12-11（同日多轮，取各轮最优/中位）
范围：只含本仓库实测的两张卡（W7900D / RTX 4090），不含其它平台。
条件说明：数值取自**GPU 空闲**时的运行（并发一个视频生成任务会让 XL 规模从 3.17 ms 退化到 5.84 ms，实测过）；GPU 侧数字为多次迭代的中位数（HIP 50/10 次、Triton 50/10 次），CPU 侧为 5 次最小值。

## AMD Radeon PRO W7900D 48G — HIP 手写版

```
GPU: AMD Radeon Graphics  CU=48  VRAM=48.0 GB  ROCm/HIP 7.2
[f32/S] nF=16 nT=512 nDm=4 out=2048  GPU 0.018 ms (1.78 Gelem/s, 7.6 GB/s)  CPU 0.020 ms  speedup 1.1x
[f32/M] nF=256 nT=1024 nDm=32 out=32768  GPU 0.110 ms (76.34 Gelem/s, 306.6 GB/s)  CPU 0.120 ms  speedup 1.1x
[f32/L] nF=967 nT=1024 nDm=64 out=65536  GPU 0.369 ms (171.00 Gelem/s, 684.7 GB/s)  CPU 0.845 ms  speedup 2.3x
[f16/M] nF=256 nT=1024 nDm=32 out=32768  GPU 0.109 ms (76.20 Gelem/s, 153.0 GB/s)  CPU 1.110 ms  speedup 10.2x
[f32/XL] nF=1024 nT=16384 nDm=64 out=1048576  GPU 3.172 ms (338.51 Gelem/s, 1355.3 GB/s)  (CPU 未跑，按 68 Gelem/s 估 ≈90 s)
unroll-4 变体：S 0.022 / M 0.170 / L 0.605 / XL 2.247 ms / f16 0.170 ms
```

单线程 CPU 对照（同程序 OMP_NUM_THREADS=1）：S 0.0035 ms / M 0.755 ms / L 5.939 ms。

## AMD Radeon PRO W7900D 48G — Triton 版（同一份代码也跑在 4090 上）

```
GPU: AMD Radeon Graphics  SM=48  VRAM=48.0 GB  L2=6 MB  torch=2.10.0+rocm7.2.4
[f32/S] nF=16 nT=512 nDm=4 GPU 0.019 ms (2 Gelem/s, 7 GB/s)  CPU 0.094 ms  4.9x
[f32/M] nF=256 nT=1024 nDm=32 GPU 0.108 ms (78 Gelem/s, 313 GB/s)  CPU 12.128 ms  112.6x
[f32/L] nF=967 nT=1024 nDm=64 GPU 0.361 ms (176 Gelem/s, 703 GB/s)  CPU 93.309 ms  258.4x
[f32/XL] nF=1024 nT=16384 nDm=64 GPU 2.139 ms (502 Gelem/s, 2010 GB/s)
[f16/M] nF=256 nT=1024 nDm=32 GPU 0.109 ms (77 Gelem/s, 308 GB/s)  CPU 28.320 ms  max_abs=2.74e-02
```
（Triton 版的 CPU 列是 Python 逐块 numpy 实现，比 C++ 版慢一个量级，仅作数值对拍用，不作为 CPU 基线。）

## NVIDIA RTX 4090 24G — Triton 版（同一份代码）

```
GPU: NVIDIA GeForce RTX 4090  SM=128  VRAM=23.5 GB  L2=72 MB  torch=2.11.0+cu130
[f32/S] nF=16 nT=512 nDm=4 GPU 0.027 ms (1 Gelem/s, 5 GB/s)  max_abs=0.00e+00
[f32/M] nF=256 nT=1024 nDm=32 GPU 0.035 ms (241 Gelem/s, 969 GB/s)
[f32/L] nF=967 nT=1024 nDm=64 GPU 0.084 ms (757 Gelem/s, 3030 GB/s)
[f32/XL] nF=1024 nT=16384 nDm=64 GPU 0.801 ms (1341 Gelem/s, 5368 GB/s)
[f16/M] nF=256 nT=1024 nDm=32 GPU 0.035 ms (241 Gelem/s, 968 GB/s)  max_abs=2.74e-02
```

## 三份实现的数值一致性

- HIP 版 vs 其 C++ CPU 参考：全部规模 `max_abs = 0`（f32）
- Triton 版 vs 其 numpy 参考：`max_abs = 0`（f32）；f16 为 `2.74e-02`（半精度累加的正常范围）
- 三份实现使用同一偏移公式与同一截断/参考频率约定（见 README §1）

## 规范形状复盘（2026-12-11，GPU 空闲）

三组规范形状（967×1024×64 / 1024×4096×128 / 1000×4096×1000）用于跨卡对照。

### W7900D — HIP 标量版

```
[f32/L]  nF=967  nT=1024 nDm=64   GPU 0.367 ms (172.58 Gelem/s, 691 GB/s)   CPU 0.496 ms  max_abs=0
[f32/M2] nF=1024 nT=4096 nDm=128  GPU 2.249 ms (238.71 Gelem/s, 956 GB/s)   CPU 1.961 ms  max_abs=0
[f32/PROD] nF=1000 nT=4096 nDm=1000 GPU 15.178 ms (269.87 Gelem/s, 1081 GB/s)  (CPU 未跑)
```

### W7900D — Triton 版

```
[f32/L]    nF=967  nT=1024 nDm=64   GPU 0.357 ms (177 Gelem/s, 710 GB/s)
[f32/M2]   nF=1024 nT=4096 nDm=128  GPU 1.122 ms (478 Gelem/s, 1915 GB/s)
[f32/PROD] nF=1000 nT=4096 nDm=1000 GPU 7.439 ms (551 Gelem/s, 2205 GB/s)
```

### RTX 4090 — Triton 版（同一份代码）

```
[f32/L]    nF=967  nT=1024 nDm=64   GPU 0.084 ms (756 Gelem/s, 3029 GB/s)
[f32/M2]   nF=1024 nT=4096 nDm=128  GPU 0.380 ms (1413 Gelem/s, 5657 GB/s)
[f32/PROD] nF=1000 nT=4096 nDm=1000 GPU 3.188 ms (1285 Gelem/s, 5145 GB/s)
```

