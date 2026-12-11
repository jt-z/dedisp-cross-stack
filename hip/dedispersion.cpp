// 非相干去色散 (delay-and-sum) —— ROCm/HIP 版
//   与昇腾 AscendC 版 (dsip_v2/op_kernel_dedisperse.cpp) 同一语义:
//     out[d][t] = Σ_i data[i][ t + off(d,i) ], 仅当 0 ≤ t+off < nT
//     off = (int)(4.15e3 * dm[d] * (1/f_i^2 - 1/f_ref^2) / timeReso / dtr)   // trunc 向零, f_ref = freq[nF-1]
//   量纲: f 用 MHz, timeReso 用 ms
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <random>
#include <algorithm>
#include <string>
#include <chrono>

#define HIPCK(x) do { hipError_t e = (x); if (e != hipSuccess) { \
    printf("HIP error %s at %s:%d\n", hipGetErrorString(e), __FILE__, __LINE__); exit(1);} } while (0)

static const float K = 4.15e3f;

template <typename T>
__host__ __device__ __forceinline__ float to_f(T v);
template <> __host__ __device__ __forceinline__ float to_f<float>(float v) { return v; }
template <> __host__ __device__ __forceinline__ float to_f<__half>(__half v) { return __half2float(v); }

template <typename T>
__host__ __device__ __forceinline__ T from_f(float v);
template <> __host__ __device__ __forceinline__ float from_f<float>(float v) { return v; }
template <> __host__ __device__ __forceinline__ __half from_f<__half>(float v) { return __float2half(v); }

// 每个线程一个输出元素 (d, t)，按 i 累加；同 warp 内 t 连续 → 每次 i 的读是连续的
template <typename T>
__global__ void dd_kernel(const T* __restrict__ data, const float* __restrict__ invf2,
                          const float* __restrict__ dm, T* __restrict__ out,
                          int nF, int nT, int nDm, float invTimeReso, float invFref2) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    int d = blockIdx.y;
    if (t >= nT || d >= nDm) return;
    float dmd = dm[d];
    float acc = 0.f;
    for (int i = 0; i < nF; ++i) {
        int off = (int)(K * dmd * (invf2[i] - invFref2) * invTimeReso);
        int idx = t + off;
        if (idx >= 0 && idx < nT) acc += to_f<T>(data[(size_t)i * nT + idx]);
    }
    out[(size_t)d * nT + t] = from_f<T>(acc);
}


// 变体 B：每线程 4 个 t，提升 ILP（同一 i 的 4 次读地址连续）
template <typename T>
__global__ void dd_kernel4(const T* __restrict__ data, const float* __restrict__ invf2,
                           const float* __restrict__ dm, T* __restrict__ out,
                           int nF, int nT, int nDm, float invTimeReso, float invFref2) {
    int t0 = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    int d = blockIdx.y;
    if (t0 >= nT || d >= nDm) return;
    float dmd = dm[d];
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    for (int i = 0; i < nF; ++i) {
        int off = (int)(K * dmd * (invf2[i] - invFref2) * invTimeReso);
        const T* row = data + (size_t)i * nT;
        int b = t0 + off;
        int t1 = t0 + 1, t2 = t0 + 2, t3 = t0 + 3;
        if (b   >= 0 && b   < nT) a0 += to_f<T>(row[b]);
        if (b+1 >= 0 && b+1 < nT && t1 < nT) a1 += to_f<T>(row[b+1]);
        if (b+2 >= 0 && b+2 < nT && t2 < nT) a2 += to_f<T>(row[b+2]);
        if (b+3 >= 0 && b+3 < nT && t3 < nT) a3 += to_f<T>(row[b+3]);
    }
    T* o = out + (size_t)d * nT;
    o[t0] = from_f<T>(a0);
    if (t0 + 1 < nT) o[t0 + 1] = from_f<T>(a1);
    if (t0 + 2 < nT) o[t0 + 2] = from_f<T>(a2);
    if (t0 + 3 < nT) o[t0 + 3] = from_f<T>(a3);
}

// CPU 参考实现：按 d 并行，i 外层、t 内层连续访存（预计算偏移，避免内层除法）
template <typename T>
void dd_cpu(const T* data, const float* invf2, const float* dm, T* out,
            int nF, int nT, int nDm, float invTimeReso, float invFref2) {
    std::vector<int> offs((size_t)nDm * nF);
    for (int d = 0; d < nDm; ++d)
        for (int i = 0; i < nF; ++i)
            offs[(size_t)d * nF + i] = (int)(K * dm[d] * (invf2[i] - invFref2) * invTimeReso);
#pragma omp parallel for schedule(static)
    for (int d = 0; d < nDm; ++d) {
        float* acc = (float*)alloca(0); (void)acc;
        std::vector<float> a(nT, 0.f);
        for (int i = 0; i < nF; ++i) {
            int off = offs[(size_t)d * nF + i];
            int lo = off < 0 ? -off : 0;
            int hi = std::min(nT, nT - off);
            const T* row = data + (size_t)i * nT;
            for (int t = lo; t < hi; ++t) a[t] += to_f<T>(row[t + off]);
        }
        T* o = out + (size_t)d * nT;
        for (int t = 0; t < nT; ++t) o[t] = from_f<T>(a[t]);
    }
}

static double now_ms() {
    using namespace std::chrono;
    return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

template <typename T>
int run(int nF, int nT, int nDm, const char* tag, bool do_cpu) {
    size_t nData = (size_t)nF * nT, nOut = (size_t)nDm * nT;
    std::vector<T> hData(nData), hOut(nOut), hCpu(nOut);
    std::vector<float> invf2(nF), dm(nDm);
    // FRB 常见参数：1.2–1.5 GHz, 0.1 ms, DM 0–1000
    for (int i = 0; i < nF; ++i) { float f = 1500.f - i * (300.f / std::max(1, nF - 1)); invf2[i] = 1.f / (f * f); }
    float fref = 1500.f - (nF - 1) * (300.f / std::max(1, nF - 1));
    float invFref2 = 1.f / (fref * fref);
    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.f, 1.f);
    for (auto& x : hData) x = from_f<T>(nd(rng));
    for (int d = 0; d < nDm; ++d) dm[d] = 100.f + d * (900.f / std::max(1, nDm - 1));
    float invTimeReso = 1.f / 0.1f;      // timeReso = 0.1 ms → 10 /ms

    T *dData, *dOut; float *dInvf2, *dDm;
    HIPCK(hipMalloc(&dData, nData * sizeof(T)));
    HIPCK(hipMalloc(&dOut, nOut * sizeof(T)));
    HIPCK(hipMalloc(&dInvf2, nF * sizeof(float)));
    HIPCK(hipMalloc(&dDm, nDm * sizeof(float)));
    HIPCK(hipMemcpy(dData, hData.data(), nData * sizeof(T), hipMemcpyHostToDevice));
    HIPCK(hipMemcpy(dInvf2, invf2.data(), nF * sizeof(float), hipMemcpyHostToDevice));
    HIPCK(hipMemcpy(dDm, dm.data(), nDm * sizeof(float), hipMemcpyHostToDevice));

    dim3 block(256), grid((nT + 255) / 256, nDm);
    dd_kernel<T><<<grid, block>>>(dData, dInvf2, dDm, dOut, nF, nT, nDm, invTimeReso, invFref2);
    HIPCK(hipDeviceSynchronize());

    const int iters = (nOut > 20000000ull) ? 10 : 50;
    hipEvent_t e0, e1; HIPCK(hipEventCreate(&e0)); HIPCK(hipEventCreate(&e1));
    dim3 grid4(( (nT + 3) / 4 + 255) / 256, nDm);
    dd_kernel4<T><<<grid4, block>>>(dData, dInvf2, dDm, dOut, nF, nT, nDm, invTimeReso, invFref2);
    HIPCK(hipDeviceSynchronize());
    std::vector<double> ts4;
    for (int k = 0; k < iters; ++k) {
        HIPCK(hipEventRecord(e0));
        dd_kernel4<T><<<grid4, block>>>(dData, dInvf2, dDm, dOut, nF, nT, nDm, invTimeReso, invFref2);
        HIPCK(hipEventRecord(e1)); HIPCK(hipEventSynchronize(e1));
        float ms4 = 0; HIPCK(hipEventElapsedTime(&ms4, e0, e1)); ts4.push_back(ms4);
    }
    std::sort(ts4.begin(), ts4.end());
    double gpu4_ms = ts4[ts4.size() / 2];
    std::vector<double> ts;
    for (int k = 0; k < iters; ++k) {
        HIPCK(hipEventRecord(e0));
        dd_kernel<T><<<grid, block>>>(dData, dInvf2, dDm, dOut, nF, nT, nDm, invTimeReso, invFref2);
        HIPCK(hipEventRecord(e1)); HIPCK(hipEventSynchronize(e1));
        float ms = 0; HIPCK(hipEventElapsedTime(&ms, e0, e1)); ts.push_back(ms);
    }
    std::sort(ts.begin(), ts.end());
    double gpu_ms = ts[ts.size() / 2];
    HIPCK(hipMemcpy(hOut.data(), dOut, nOut * sizeof(T), hipMemcpyDeviceToHost));

    double gpu_gelem = (double)nDm * nF * nT / gpu_ms / 1e6;                 // Gelem/s
    double bytes = (double)nDm * nF * nT * sizeof(T) + (double)nOut * sizeof(T);
    double gpu_gbs = bytes / (gpu_ms / 1e3) / 1e9;

    double cpu_ms = -1, cpu_gelem = -1, maxabs = -1;
    if (do_cpu) {
        std::vector<double> cts;
        for (int r = 0; r < 5; ++r) {          // 取 5 次最小值，滤掉调度抖动
            double t0 = now_ms();
            dd_cpu<T>(hData.data(), invf2.data(), dm.data(), hCpu.data(), nF, nT, nDm, invTimeReso, invFref2);
            cts.push_back(now_ms() - t0);
        }
        std::sort(cts.begin(), cts.end());
        cpu_ms = cts.front();
        cpu_gelem = (double)nDm * nF * nT / cpu_ms / 1e6;
        maxabs = 0;
        for (size_t k = 0; k < nOut; ++k) {
            double a = (double)to_f<T>(hOut[k]), b = (double)to_f<T>(hCpu[k]);
            maxabs = std::max(maxabs, std::fabs(a - b));
        }
    }
    printf("        (unroll4: %.3f ms, %.0f Gelem/s)\n", gpu4_ms, (double)nDm * nF * nT / gpu4_ms / 1e6);
    printf("[%s] nF=%d nT=%d nDm=%d out=%zu  GPU %.3f ms (%.2f Gelem/s, %.1f GB/s)  CPU %s  max_abs=%s\n",
           tag, nF, nT, nDm, nOut, gpu_ms, gpu_gelem, gpu_gbs,
           do_cpu ? std::to_string(cpu_ms).c_str() : "-",
           do_cpu ? std::to_string(maxabs).c_str() : "-");
    if (do_cpu) printf("       CPU %.3f ms (%.3f Gelem/s)  speedup %.1fx\n", cpu_ms, cpu_gelem, cpu_ms / gpu_ms);

    HIPCK(hipFree(dData));
    HIPCK(hipFree(dOut));
    HIPCK(hipFree(dInvf2));
    HIPCK(hipFree(dDm));
    return 0;
}

int main(int argc, char** argv) {
    hipDeviceProp_t prop; HIPCK(hipGetDeviceProperties(&prop, 0));
    printf("GPU: %s  CU=%d  VRAM=%.1f GB  ROCm/HIP %d.%d\n", prop.name, prop.multiProcessorCount,
           prop.totalGlobalMem / 1073741824.0, HIP_VERSION_MAJOR, HIP_VERSION_MINOR);

    bool cpu = !(argc > 1 && std::string(argv[1]) == "--no-cpu");
    // 三组规划中的规模 + 一组压力规模
    run<float>(16, 512, 4, "f32/S", cpu);
    run<float>(256, 1024, 32, "f32/M", cpu);
    run<float>(967, 1024, 64, "f32/L", cpu);
    run<__half>(256, 1024, 32, "f16/M", cpu);
    // 真实观测规模：输入 1024×16384×4B = 64 MB，超出 Infinity Cache 的舒适区
    run<float>(1024, 16384, 64, "f32/XL(无CPU)", false);
    return 0;
}
