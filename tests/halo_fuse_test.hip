// ARCANE_HALO_FUSE (engine/layers/halo_fuse.h): every fused kernel against the kernels it replaces, bitwise, on
// random inputs (Qwen4 geometry). GPU test: build with `make build/tests/halo_fuse_test`, run with the switch unset.
// Exit 0 and a last line "halo_fuse_test: PASS (0 failed)" when every check holds.
//   bit 1  MoeRouteUniqueKernel       = MoeRouteKernel + MoeRowsUniqueKernel   (sel, wts, map, mapj, rows, jobs, done)
//   bit 2  MoeRowsCombineAblateKernel = MoeRowsCombineKernel<true> + AblateWriteKernel (H, stock rows included)
//   bit 4  HcQ8FusedKernel            = HcQ8DotsKernel + HcQ8MixKernel         (x, post; repeated launches)
//   bit 8  Bf16SquareRowsKernel       = LaunchBf16Linear's 4-row groups        (y, R = 5..16)
//   bit 64 HcQ8FusedKernel + ablation = AblateWriteKernel, then the HC read    (H, x, post; stock rows included)
#ifndef QWEN4_MODEL_TARGET
#define QWEN4_MODEL_TARGET 1
#endif
#include "../engine/model/flashnext/model.h"
#include "../engine/layers/ops.h"
#include "../engine/layers/moe_rows.h"
#include "../engine/layers/ablation_device.h"
#include "../engine/layers/halo_fused.h"
#include "../engine/layers/hc_int8.h"
#include "../engine/layers/hc_wmma.h"
#include "../engine/layers/qwen4_kernels.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace arcane;

namespace {

int g_fails = 0;

template <class T>
T* Up(const std::vector<T>& h) {
  T* d;
  HIP_OK(hipMalloc(&d, h.size() * sizeof(T)));
  HIP_OK(hipMemcpy(d, h.data(), h.size() * sizeof(T), hipMemcpyHostToDevice));
  return d;
}
template <class T>
void Put(T* d, const std::vector<T>& h) {
  HIP_OK(hipMemcpy(d, h.data(), h.size() * sizeof(T), hipMemcpyHostToDevice));
}
template <class T>
std::vector<T> Down(const T* d, size_t n) {
  HIP_OK(hipDeviceSynchronize());
  std::vector<T> h(n);
  HIP_OK(hipMemcpy(h.data(), d, n * sizeof(T), hipMemcpyDeviceToHost));
  return h;
}
template <class T>
void Same(const char* what, const std::string& where, const std::vector<T>& a, const std::vector<T>& b) {
  if (a.size() != b.size() || std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) != 0) {
    std::fprintf(stderr, "FAIL %s %s\n", what, where.c_str());
    ++g_fails;
  }
}

std::vector<float> Floats(size_t n, float scale, std::mt19937& g) {
  std::normal_distribution<float> d(0.f, scale);
  std::vector<float> v(n);
  for (float& f : v) f = d(g);
  return v;
}

// ---- bit 1 ------------------------------------------------------------------------------------------------------
void RouteUniqueCase() {
  std::mt19937 g(11);
  constexpr int kJobs = MoeExpertJobs(kPackedRows);
  std::vector<ExpertPtrs> eh(kExperts);
  for (int e = 0; e < kExperts; ++e)
    for (int k = 0; k < 3; ++k) {
      eh[e].tiles[k] = reinterpret_cast<const uint32_t*>(uintptr_t(0x100000) * (e * 3 + k + 1));
      eh[e].suh[k] = reinterpret_cast<const __half*>(uintptr_t(0x200000) * (e * 3 + k + 1));
      eh[e].svh[k] = reinterpret_cast<const __half*>(uintptr_t(0x300000) * (e * 3 + k + 1));
      eh[e].K[k] = 2 + (e + k) % 5;
    }
  ExpertPtrs* experts = Up(eh);
  std::vector<LinJob> gu0(2 * kJobs), dn0(kJobs);
  for (size_t i = 0; i < gu0.size(); ++i) std::memset(&gu0[i], int(0x11 + i % 7), sizeof(LinJob));
  for (size_t i = 0; i < dn0.size(); ++i) std::memset(&dn0[i], int(0x23 + i % 5), sizeof(LinJob));
  LinJob *gu = Up(gu0), *dn = Up(dn0);
  const std::vector<int> map0(kPackedRows * kTopK, -7), rows0(kJobs * kMaxRows, -9);
  const std::vector<unsigned> done0(kJobs, 5u);
  const std::vector<int> sel0(kPackedRows * kTopK, -3);
  const std::vector<float> wts0(kPackedRows * kSlots, -1.f);
  int *map = Up(map0), *mapj = Up(map0), *rows = Up(rows0), *sel = Up(sel0);
  unsigned* done = Up(done0);
  float* wts = Up(wts0);
  float* logits = nullptr;
  HIP_OK(hipMalloc(&logits, sizeof(float) * kPackedRows * (kExperts + 1)));
  for (int family = 0; family < 3; ++family)
    for (int R = 1; R <= kPackedRows; ++R) {
      std::vector<float> lg = Floats((size_t)R * (kExperts + 1), 2.f, g);
      if (family == 1)  // a coarse grid: many ties, also across the eighth place
        for (float& f : lg) f = std::round(f * 2.f) * 0.5f;
      if (family == 2)  // signed zeros and equal values
        for (size_t i = 0; i < lg.size(); ++i) lg[i] = (i % 3 == 0) ? -0.f : (i % 3 == 1 ? 0.f : 0.25f);
      lg.resize((size_t)kPackedRows * (kExperts + 1), 0.f);
      Put(logits, lg);
      auto reset = [&] {
        Put(gu, gu0); Put(dn, dn0); Put(map, map0); Put(mapj, map0); Put(rows, rows0); Put(done, done0);
        Put(sel, sel0); Put(wts, wts0);
      };
      struct Out { std::vector<int> sel, map, mapj, rows; std::vector<float> wts; std::vector<LinJob> gu, dn;
                   std::vector<unsigned> done; };
      auto take = [&] {
        return Out{Down(sel, sel0.size()), Down(map, map0.size()), Down(mapj, map0.size()), Down(rows, rows0.size()),
                   Down(wts, wts0.size()), Down(gu, gu0.size()), Down(dn, dn0.size()), Down(done, done0.size())};
      };
      reset();
      MoeRouteKernel<<<R, kExperts>>>(logits, sel, wts);
      MoeRowsUniqueKernel<<<1, 512>>>(sel, R, experts, gu, dn, map, mapj, rows, done);
      HIP_OK(hipGetLastError());
      const Out a = take();
      reset();
      MoeRouteUniqueKernel<<<1, 512>>>(logits, R, sel, wts, experts, gu, dn, map, mapj, rows, done);
      HIP_OK(hipGetLastError());
      const Out b = take();
      const std::string at = "family " + std::to_string(family) + " R " + std::to_string(R);
      Same("route+unique sel", at, a.sel, b.sel);
      Same("route+unique wts", at, a.wts, b.wts);
      Same("route+unique map", at, a.map, b.map);
      Same("route+unique mapj", at, a.mapj, b.mapj);
      Same("route+unique rows", at, a.rows, b.rows);
      Same("route+unique gu", at, a.gu, b.gu);
      Same("route+unique dn", at, a.dn, b.dn);
      Same("route+unique done", at, a.done, b.done);
    }
  for (void* p : {(void*)experts, (void*)gu, (void*)dn, (void*)map, (void*)mapj, (void*)rows, (void*)sel, (void*)done,
                  (void*)wts, (void*)logits})
    HIP_OK(hipFree(p));
}

// ---- bit 2 ------------------------------------------------------------------------------------------------------
void CombineAblateCase() {
  std::mt19937 g(22);
  constexpr int kJobs = MoeExpertJobs(kPackedRows);
  std::vector<float*> parts(kJobs);
  std::vector<__half*> svhs(kJobs);
  std::vector<LinJob> dh(kJobs);
  for (int u = 0; u < kJobs; ++u) {
    parts[u] = Up(Floats((size_t)kMaxRows * kHidden, 1.f, g));
    std::vector<__half> sv(kHidden);
    for (auto& h : sv) h = __float2half(0.5f + 0.01f * float(g() % 100));
    svhs[u] = Up(sv);
    std::memset(&dh[u], 0, sizeof(LinJob));
    dh[u].partial = parts[u];
    dh[u].svh = svhs[u];
    dh[u].O = kHidden;
  }
  LinJob* dn = Up(dh);
  std::vector<float> a = Floats(kHidden, 1.f, g);
  double n2 = 0;
  for (float v : a) n2 += double(v) * v;
  for (float& v : a) v = float(v / std::sqrt(n2));
  std::vector<float> ab(a);
  for (float v : a) ab.push_back(2.f * v);
  float* dab = Up(ab);
  float *y = nullptr, *H = nullptr;
  HIP_OK(hipMalloc(&y, sizeof(float) * kPackedRows * kHidden));
  HIP_OK(hipMalloc(&H, sizeof(float) * kPackedRows * kWide));
  for (int R = 1; R <= kPackedRows; ++R)
    for (uint32_t stock : {0u, 0x5u, 0xffffffffu}) {
      std::vector<int> mh(R * kTopK), mj(R * kTopK);
      for (int i = 0; i < R * kTopK; ++i) {
        mh[i] = int(g() % (R * kTopK));
        mj[i] = int(g() % kMaxRows);
      }
      int *map = Up(mh), *mapj = Up(mj);
      float* wts = Up(Floats((size_t)R * kSlots, 0.5f, g));
      float* post = Up(Floats((size_t)R * kStreams, 1.f, g));
      const std::vector<float> h0 = Floats((size_t)R * kWide, 3.f, g);
      Put(H, h0);
      MoeRowsCombineKernel<true><<<(R * (kHidden / 128) + 7) / 8, 256>>>(dn, map, mapj, wts, nullptr, y, R);
      AblateWriteKernel<<<R, kAblateThreads>>>(y, dab, post, H, kWide, stock);
      HIP_OK(hipGetLastError());
      const std::vector<float> want = Down(H, h0.size());
      Put(H, h0);
      MoeRowsCombineAblateKernel<<<R, kAblateThreads>>>(dn, map, mapj, wts, dab, post, H, kWide, R, stock);
      HIP_OK(hipGetLastError());
      const std::vector<float> got = Down(H, h0.size());
      Same("combine+ablate H", "R " + std::to_string(R) + " stock " + std::to_string(stock), want, got);
      for (void* p : {(void*)map, (void*)mapj, (void*)wts, (void*)post}) HIP_OK(hipFree(p));
    }
  for (int u = 0; u < kJobs; ++u) {
    HIP_OK(hipFree(parts[u]));
    HIP_OK(hipFree(svhs[u]));
  }
  for (void* p : {(void*)dn, (void*)dab, (void*)y, (void*)H}) HIP_OK(hipFree(p));
}

// ---- bit 4 ------------------------------------------------------------------------------------------------------
void HcCase() {
  std::mt19937 g(33);
  constexpr int M = kRank + kStreams;
  const size_t fn_bytes = Hc8Bytes(M, kWide, kHc8FnGroup), up_bytes = Hc8Bytes(kWide, kRank, kHc8UpGroup);
  std::vector<uint8_t> fnh(fn_bytes), uph(up_bytes);
  for (auto& b : fnh) b = uint8_t(g());
  for (auto& b : uph) b = uint8_t(g());
  auto scales = [&](std::vector<uint8_t>& block, size_t offset, size_t count) {
    for (size_t i = 0; i < count; ++i) {
      const _Float16 f = (_Float16)(0.0005f + 0.001f * float(g() % 1000) / 1000.f);
      std::memcpy(block.data() + offset + 2 * i, &f, 2);
    }
  };
  scales(fnh, Hc8ScaleOffset(M, kWide), Hc8Tiles(M) * 16 * (kWide / kHc8FnGroup));
  scales(uph, Hc8ScaleOffset(kWide, kRank), Hc8Tiles(kWide) * 16 * (kRank / kHc8UpGroup));
  uint8_t *fn = Up(fnh), *up = Up(uph);
  std::vector<float> w1h = Floats(kWide, 1.f, g);
  float* w1 = Up(w1h);
  float* H = Up(Floats((size_t)kPackedRows * kWide, 2.f, g));
  float *x = nullptr, *post = nullptr, *part = nullptr, *pss = nullptr;
  unsigned* ctl = nullptr;
  HIP_OK(hipMalloc(&x, sizeof(float) * kPackedRows * kHidden));
  HIP_OK(hipMalloc(&post, sizeof(float) * kPackedRows * kStreams));
  HIP_OK(hipMalloc(&part, sizeof(float) * 4 * kStreams * kHcWRows * kHcWPad));
  HIP_OK(hipMalloc(&pss, sizeof(float) * 4 * kStreams * kHcWRows));
  HIP_OK(hipMalloc(&ctl, sizeof(unsigned) * qwen4::kHcQ8FusedCtl));
  HIP_OK(hipMemset(ctl, 0, sizeof(unsigned) * qwen4::kHcQ8FusedCtl));
  HcWScratch two{}, one{};
  two.part = one.part = part;
  two.pss = one.pss = pss;
  one.halo_ctl = ctl;
  HcW8 q8{fn, up};
  const std::vector<float> x0((size_t)kPackedRows * kHidden, -5.f), p0((size_t)kPackedRows * kStreams, -5.f);
  for (int R = 1; R <= kPackedRows; ++R)
    for (int rep = 0; rep < 3; ++rep) {
      Put(x, x0);
      Put(post, p0);
      qwen4::LaunchHcQ8Rows(q8, M, w1, H, R, x, post, two);
      HIP_OK(hipGetLastError());
      const std::vector<float> xa = Down(x, x0.size()), pa = Down(post, p0.size());
      Put(x, x0);
      Put(post, p0);
      qwen4::LaunchHcQ8Rows(q8, M, w1, H, R, x, post, one);
      HIP_OK(hipGetLastError());
      const std::vector<float> xb = Down(x, x0.size()), pb = Down(post, p0.size());
      const std::string at = "R " + std::to_string(R) + " repeat " + std::to_string(rep);
      Same("hc x", at, xa, xb);
      Same("hc post", at, pa, pb);
    }
  // Bit 64: the attention ablation write-back inside the HC read launch.
  {
    std::vector<float> a = Floats(kHidden, 1.f, g);
    double n2 = 0;
    for (float v : a) n2 += double(v) * v;
    for (float& v : a) v = float(v / std::sqrt(n2));
    std::vector<float> ab(a);
    for (float v : a) ab.push_back(2.f * v);
    float* dab = Up(ab);
    float* y = Up(Floats((size_t)kPackedRows * kHidden, 1.f, g));
    const std::vector<float> h0 = Floats((size_t)kPackedRows * kWide, 2.f, g);
    const std::vector<float> g0 = Floats((size_t)kPackedRows * kStreams, 1.f, g);
    for (int R = 1; R <= kPackedRows; ++R)
      for (uint32_t stock : {0u, 0x2u, 0x301u}) {
        Put(H, h0);
        Put(x, x0);
        Put(post, g0);
        AblateWriteKernel<<<R, kAblateThreads>>>(y, dab, post, H, kWide, stock);
        qwen4::LaunchHcQ8Rows(q8, M, w1, H, R, x, post, two);
        HIP_OK(hipGetLastError());
        const std::vector<float> ha = Down(H, h0.size()), xa = Down(x, x0.size()), pa = Down(post, g0.size());
        Put(H, h0);
        Put(x, x0);
        Put(post, g0);
        qwen4::LaunchHcQ8Rows(q8, M, w1, H, R, x, post, one, nullptr, qwen4::HcQ8Ablate{y, dab, stock});
        HIP_OK(hipGetLastError());
        const std::vector<float> hb = Down(H, h0.size()), xb = Down(x, x0.size()), pb = Down(post, g0.size());
        const std::string at = "R " + std::to_string(R) + " stock " + std::to_string(stock);
        Same("hc+ablate H", at, ha, hb);
        Same("hc+ablate x", at, xa, xb);
        Same("hc+ablate post", at, pa, pb);
      }
    HIP_OK(hipFree(dab));
    HIP_OK(hipFree(y));
  }
  // The control words are zero again after every launch.
  const std::vector<unsigned> c = Down(ctl, qwen4::kHcQ8FusedCtl);
  if (c[0] || c[1] || c[2] || c[3]) {
    std::fprintf(stderr, "FAIL hc control words not reset (%u %u %u %u)\n", c[0], c[1], c[2], c[3]);
    ++g_fails;
  }
  for (void* p : {(void*)fn, (void*)up, (void*)w1, (void*)H, (void*)x, (void*)post, (void*)part, (void*)pss,
                  (void*)ctl})
    HIP_OK(hipFree(p));
}

// ---- bit 8 ------------------------------------------------------------------------------------------------------
void SquareRowsCase() {
  std::mt19937 g(44);
  std::vector<uint16_t> wh((size_t)kHidden * kHidden);
  for (auto& w : wh) {
    const float f = std::normal_distribution<float>(0.f, 0.05f)(g);
    uint32_t u;
    std::memcpy(&u, &f, 4);
    w = uint16_t(u >> 16);
  }
  uint16_t* W = Up(wh);
  float* xs = Up(Floats((size_t)16 * kHidden, 1.f, g));
  float *ya = nullptr, *yb = nullptr;
  HIP_OK(hipMalloc(&ya, sizeof(float) * 16 * kHidden));
  HIP_OK(hipMalloc(&yb, sizeof(float) * 16 * kHidden));
  for (int R = 1; R <= 16; ++R) {
    HIP_OK(hipMemset(ya, 0xff, sizeof(float) * 16 * kHidden));
    HIP_OK(hipMemset(yb, 0xff, sizeof(float) * 16 * kHidden));
    qwen4::LaunchBf16Linear(W, kHidden, kHidden, xs, kHidden, ya, kHidden, nullptr, R, false, false);
    qwen4::LaunchBf16SquareRows(W, kHidden, kHidden, xs, kHidden, yb, kHidden, R);
    HIP_OK(hipGetLastError());
    Same("bf16 square rows y", "R " + std::to_string(R), Down(ya, (size_t)16 * kHidden), Down(yb, (size_t)16 * kHidden));
  }
  for (void* p : {(void*)W, (void*)xs, (void*)ya, (void*)yb}) HIP_OK(hipFree(p));
}

}  // namespace

int main() {
  if (arcane::SwitchText("ARCANE_HALO_FUSE")) {
    std::fprintf(stderr, "halo_fuse_test: run with ARCANE_HALO_FUSE unset\n");
    return 2;
  }
  RouteUniqueCase();
  CombineAblateCase();
  HcCase();
  SquareRowsCase();
  std::printf("halo_fuse_test: %s (%d failed)\n", g_fails ? "FAIL" : "PASS", g_fails);
  return g_fails ? 1 : 0;
}
