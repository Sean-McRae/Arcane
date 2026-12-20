// ARCANE_HALO_FUSE (layers/halo_fuse.h) kernels of the decode and verify MoE half: two pairs of small kernels in
// one launch each. Every value keeps the expressions and the order of the kernels it replaces, so results are bitwise
// equal; only kernel boundaries go. Included by engine.hip only (one TU defines these kernels).
#pragma once

#include <cstdint>

#include "ablation.h"
#include "moe_rows.h"
#include "moe_stage.h"

namespace arcane {

// Rows the fused route+unique kernel can hold in its LDS route state. Qwen4 (256 experts) fits all kPackedRows;
// Flash-Next (512 experts) needs the smaller kMaxRows block so the state stays under the 64 KB LDS limit.
#ifdef QWEN4_MODEL_TARGET
constexpr int kHaloRouteRows = kPackedRows;
#else
constexpr int kHaloRouteRows = kMaxRows;
#endif

// ---- bit 1: MoeRouteKernel + MoeRowsUniqueKernel ----------------------------------------------------------------
// One block of 512 threads (16 waves, MoeRowsUniqueBody's block). Wave w routes rows w, w + 16, ... with
// MoeStageRouteRow (moe_stage.h; the R = 1 MoeStageKernel already routes this way): the same winners in the same rank
// order and the same softmax expressions and sum order as MoeRouteKernel for rows of non-NaN logits, so sel and wts
// are bitwise equal (a row with a NaN logit is non-finite on either path and sel stays in range, as moe_stage.h notes;
// the ARCANE_DEBUG_NONFINITE probes sit in MoeRouteKernel, so that build keeps the separate kernels).
// sel and wts go to global memory exactly as MoeRouteKernel writes them (the combine reads wts, the route dump sel);
// the block then runs MoeRowsUniqueBody on the LDS copy of sel, which holds the same values.
__global__ void __launch_bounds__(512) MoeRouteUniqueKernel(const float* __restrict__ logits, int R,
                                                            int* __restrict__ sel, float* __restrict__ wts,
                                                            const ExpertPtrs* __restrict__ experts, LinJob* gu,
                                                            LinJob* dn, int* __restrict__ map,
                                                            int* __restrict__ mapj, int* __restrict__ rows,
                                                            unsigned* __restrict__ done) {
  __shared__ MoeRouteState<kHaloRouteRows> st;
  const int t = threadIdx.x;
  if (R < 1 || R > kHaloRouteRows) __builtin_trap();
  for (int r = t >> 5; r < R; r += blockDim.x >> 5)
    MoeStageRouteRow<kHaloRouteRows>(logits + (size_t)r * (kExperts + 1), r, st);
  __syncthreads();
  if (t < R * kTopK) sel[t] = st.sel[t];
  if (t < R * kSlots) wts[t] = st.wts[t];
  MoeRowsUniqueBody(st.sel, R, experts, gu, dn, map, mapj, rows, done);
}

// ---- bit 2: MoeRowsCombineKernel<true> + AblateWriteKernel ------------------------------------------------------
// One block of kAblateThreads per row. Wave w computes MoeRowsCombineKernel's y for its share of the row's column
// blocks (stride kAblateThreads / 32; the same loads, Hadamard, scale and slot order) and keeps it in LDS instead of
// storing it to abl_y_. After a block barrier the block runs AblateWriteKernel's body on that LDS row: thread t reads
// the same y floats (t + 256 k), with the same fma chain, the same halving tree of __fadd_rn and the same write-back
// fma per stream (the stock-row branch included). H is therefore bitwise equal to the two-launch path; abl_y_ is not
// written (no other kernel reads it between the two launches).
// The loop below works for any kHidden that is a whole number of 128-wide column blocks (Qwen4: 2048, Flash-Next:
// 2560), so the old "two blocks per wave" assertion is not needed.
static_assert(kHidden % 128 == 0 && kHidden >= 128, "combine column blocks are 128 wide");
__global__ void __launch_bounds__(kAblateThreads) MoeRowsCombineAblateKernel(const LinJob* __restrict__ dn,
                                                                             const int* __restrict__ map,
                                                                             const int* __restrict__ mapj,
                                                                             const float* __restrict__ wts,
                                                                             const float* __restrict__ ab,
                                                                             const float* __restrict__ post,
                                                                             float* __restrict__ H, int ldh, int R,
                                                                             uint32_t stock) {
  __shared__ float yrow[kHidden];
  const int r = blockIdx.x, t = threadIdx.x;
  {
    constexpr int kCombBlocks = kHidden / 128;
    const int lane = threadIdx.x & 31;
    for (int blk = threadIdx.x >> 5; blk < kCombBlocks; blk += kAblateThreads / 32) {
      // MoeRowsCombineKernel's body for wave (r, blk), unchanged up to the store of y.
      const int c0 = blk * 128 + lane * 4;
      float raw[kSlots][4], sv[kSlots][4], wk[kSlots];
#pragma unroll
      for (int k = 0; k < kSlots; ++k) {
        const int u = k < kTopK ? map[r * kTopK + k] : MoeSharedJob(R, r);
        const int j = k < kTopK ? mapj[r * kTopK + k] : MoeSharedRow(r);
        const LinJob& d = dn[u];
        const float4 p = *reinterpret_cast<const float4*>(d.partial + (size_t)j * d.O + c0);
        raw[k][0] = p.x;
        raw[k][1] = p.y;
        raw[k][2] = p.z;
        raw[k][3] = p.w;
#pragma unroll
        for (int i = 0; i < 4; ++i) sv[k][i] = __half2float(d.svh[c0 + i]);
        wk[k] = wts[r * kSlots + k];
      }
      float y[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int k = 0; k < kSlots; ++k) {
        float v[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = 0.f + raw[k][i];  // LinOutBlock's S=1 sum, signed zeros included
        Wht128Dpp(v);
#pragma unroll
        for (int i = 0; i < 4; ++i) y[i] += wk[k] * (v[i] * (kHadNorm * sv[k][i]));
      }
#pragma unroll
      for (int i = 0; i < 4; ++i) yrow[c0 + i] = y[i];
    }
  }
  __syncthreads();
  // AblateWriteKernel's body (ablation_device.h) with yr = the LDS row.
  const float* yr = yrow;
  if (r < 32 && (stock >> r & 1u)) {
    float g[kStreams];
#pragma unroll
    for (int s = 0; s < kStreams; ++s) g[s] = post[r * kStreams + s];
    float* hr = H + (size_t)r * ldh;
#pragma unroll
    for (int k = 0; k < kAblatePer; ++k) {
      const int d = t + kAblateThreads * k;
#pragma unroll
      for (int s = 0; s < kStreams; ++s) hr[s * kHidden + d] = __fmaf_rn(g[s], yr[d], hr[s * kHidden + d]);
    }
    return;
  }
  const float* a = ab;
  const float* b = ab + kHidden;
  __shared__ float part[kAblateThreads];
  float acc = 0.f;
#pragma unroll
  for (int k = 0; k < kAblatePer; ++k) acc = __fmaf_rn(yr[t + kAblateThreads * k], a[t + kAblateThreads * k], acc);
  part[t] = acc;
  __syncthreads();
  for (int s = kAblateThreads / 2; s > 0; s >>= 1) {
    if (t < s) part[t] = __fadd_rn(part[t], part[t + s]);
    __syncthreads();
  }
  const float c = part[0];
  float g[kStreams];
#pragma unroll
  for (int s = 0; s < kStreams; ++s) g[s] = post[r * kStreams + s];
  float* hr = H + (size_t)r * ldh;
#pragma unroll
  for (int k = 0; k < kAblatePer; ++k) {
    const int d = t + kAblateThreads * k;
    const float v = __fmaf_rn(-c, b[d], yr[d]);
#pragma unroll
    for (int s = 0; s < kStreams; ++s) hr[s * kHidden + d] = __fmaf_rn(g[s], v, hr[s * kHidden + d]);
  }
}

}  // namespace arcane
