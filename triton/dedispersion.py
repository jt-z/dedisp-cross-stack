#!/usr/bin/env python3
"""去色散算子（delay-and-sum）Triton 版 —— 用于 NVIDIA 卡的对照实测
   语义与昇腾 AscendC / AMD HIP 版完全一致:
     out[d][t] = Σ_i data[i][ t + off(d,i) ], 0 ≤ t+off < nT
     off = (int)(4.15e3 * dm[d] * (1/f_i^2 - 1/f_ref^2) / timeReso / dtr)   trunc 向零, f_ref = freq[nF-1]
"""
import os, sys, time
import numpy as np
import torch
import triton
import triton.language as tl

K = 4.15e3


@triton.jit
def dd_kernel(data_ptr, invf2_ptr, dm_ptr, out_ptr,
              nF, nT, invTimeReso, invFref2, BLOCK: tl.constexpr):
    pid_t = tl.program_id(0)
    d = tl.program_id(1)
    offs = pid_t * BLOCK + tl.arange(0, BLOCK)
    mask_t = offs < nT
    dmd = tl.load(dm_ptr + d)
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for i in range(nF):
        invf2 = tl.load(invf2_ptr + i)
        off = (4150.0 * dmd * (invf2 - invFref2) * invTimeReso).to(tl.int32)   # 向零截断
        idx = offs + off
        m = mask_t & (idx >= 0) & (idx < nT)
        v = tl.load(data_ptr + i * nT + idx, mask=m, other=0.0)
        acc += v
    tl.store(out_ptr + d * nT + offs, acc, mask=mask_t)


def run(nF, nT, nDm, dtype=np.float32, tag="", do_cpu=True):
    rng = np.random.default_rng(42)
    data = rng.standard_normal((nF, nT)).astype(dtype)
    f = 1500.0 - np.arange(nF) * (300.0 / max(1, nF - 1))
    invf2 = (1.0 / (f * f)).astype(np.float32)
    invFref2 = np.float32(1.0 / (f[-1] * f[-1]))
    dm = (100.0 + np.arange(nDm) * (900.0 / max(1, nDm - 1))).astype(np.float32)
    invTimeReso = np.float32(1.0 / 0.1)

    dg = torch.as_tensor(data, device="cuda")
    d_invf2 = torch.as_tensor(invf2, device="cuda")
    d_dm = torch.as_tensor(dm, device="cuda")
    out = torch.empty((nDm, nT), dtype=dg.dtype, device="cuda")

    BLOCK = 256
    grid = (triton.cdiv(nT, BLOCK), nDm)
    dd_kernel[grid](dg, d_invf2, d_dm, out, nF, nT,
                    float(invTimeReso), float(invFref2), BLOCK=BLOCK)
    torch.cuda.synchronize()

    iters = 10 if nDm * nT > 200000 else 50
    ts = []
    for _ in range(iters):
        e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
        e0.record()
        dd_kernel[grid](dg, d_invf2, d_dm, out, nF, nT,
                        float(invTimeReso), float(invFref2), BLOCK=BLOCK)
        e1.record(); torch.cuda.synchronize()
        ts.append(e0.elapsed_time(e1))
    ts.sort()
    gpu_ms = ts[len(ts) // 2]

    cpu_ms = None; maxabs = None
    if do_cpu:
        acc = np.zeros((nDm, nT), dtype=np.float32)
        best = 1e18
        for _ in range(3):
            t0 = time.perf_counter()
            for d in range(nDm):
                acc[d, :] = 0
                for i in range(nF):
                    off = int(K * dm[d] * (invf2[i] - invFref2) * float(invTimeReso))
                    lo = max(0, -off); hi = min(nT, nT - off)
                    if hi > lo:
                        acc[d, lo:hi] += data[i, lo + off:hi + off]
            best = min(best, (time.perf_counter() - t0) * 1e3)
        cpu_ms = best
        maxabs = float(np.max(np.abs(out.float().cpu().numpy() - acc)))

    elems = nDm * nF * nT
    gbs = (elems * 4 + nDm * nT * 4) / (gpu_ms / 1e3) / 1e9
    line = f"[{tag}] nF={nF} nT={nT} nDm={nDm} GPU {gpu_ms:.3f} ms ({elems/gpu_ms/1e6:.0f} Gelem/s, {gbs:.0f} GB/s)"
    if cpu_ms:
        line += f"  CPU {cpu_ms:.3f} ms ({elems/cpu_ms/1e6:.1f} Gelem/s, {cpu_ms/gpu_ms:.1f}x)  max_abs={maxabs:.2e}"
    print(line, flush=True)


if __name__ == "__main__":
    p = torch.cuda.get_device_properties(0)
    print(f"GPU: {p.name}  SM={p.multi_processor_count}  VRAM={p.total_memory/2**30:.1f} GB  L2={getattr(p,'L2_cache_size',0)/2**20:.0f} MB  torch={torch.__version__}")
    run(16, 512, 4, tag="f32/S")
    run(256, 1024, 32, tag="f32/M")
    run(967, 1024, 64, tag="f32/L")
    run(1024, 16384, 64, tag="f32/XL", do_cpu=False)
    run(256, 1024, 32, dtype=np.float16, tag="f16/M")
