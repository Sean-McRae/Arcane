// Modular link verification smoke test (Architecture 3 Phase 1):
// Links pure host C++20 TUs (addon_pipeline.cc, version_tu.cc, constraint_xgr.cc)
// with all six standalone gfx1151 kernel TUs (exl3, layers, hc, gdn, qsa, moe_tile)
// without -fgpu-rdc and without devsplit.py, and verifies host entry points offline.
#define MODULAR_BUILD 1
#include "../engine/cli/version.h"
#include "../engine/exl3/dense_rows.h"
#include "../engine/exl3/front_order.h"
#include "../engine/layers/ablation_device.h"
#include "../engine/layers/ple_args.h"
#include "../engine/layers/prefill_hc.h"
#include "../engine/layers/prefill_hc_hi.h"
#include "../engine/layers/prefill_ple.h"
#include "../engine/runtime/addon_pipeline.h"

#include <hip/hip_runtime_api.h>
#include <cassert>
#include <cstdio>
#include <cstring>
#include <vector>

namespace arcane {
struct HcWScratch;
struct HcW8;
struct LookaheadState;
struct QsaArgs;
struct PrefillMoe;
struct Exl3GemmJob;
struct Exl3GemmItem;

void HcW2Launch(const __half* fn, const __half* fnf, int M, const __half* up, const __half* upf,
                const float* w1, const float* H, int R, float* x, float* post, const HcWScratch& sc,
                unsigned epoch, const HcW8& q8);
void HcLookaheadInit(LookaheadState* s);
void LaunchQsaRetainRaw(const QsaArgs& a, hipStream_t stream);
void LaunchPrefillMoeTilePairModular(int kmax, const PrefillMoe& a, int lead);
void LaunchPrefillMoeTileDownModular(int kmax, const Exl3GemmJob* jobs, const Exl3GemmItem* items, const int* count);
void LaunchPrefillMoePcEngineModular(int kmax, const PrefillMoe& a, int lead);
void LaunchPrefillMoePcDownEngineModular(int kmax, const Exl3GemmJob* jobs, const Exl3GemmItem* items, const int* count);

namespace prefill {
struct GdnPrefill;
struct QsaPrefill;
struct QsaUnion;

bool GdnScanGateFits();
void LaunchGdnMaterialize(const std::vector<float*>& states, hipStream_t stream);
void LaunchGdnPrepQkHalo(GdnPrefill a, hipStream_t stream, int halo);
void LaunchGdnScanGate(GdnPrefill a, unsigned long long* prog, unsigned gen, hipStream_t stream, int halo);
void LaunchGdnLanes(GdnPrefill a, hipStream_t stream, bool sgpr, int halo);
void LaunchGdnMicro(GdnPrefill a, float* chunk_y, bool save_raw, hipStream_t stream);
void LaunchQsaPrefillCache(const QsaArgs& q, hipStream_t stream, bool cache_units);
void LaunchQsaPrefillCb(QsaPrefill a, void (*mark)(void*, const char*), void* ctx, hipStream_t stream, int skip);
void LaunchQsaPrefillUnionCb(QsaPrefill a, QsaUnion u, void (*mark)(void*, const char*), void* ctx, hipStream_t stream,
                             int skip);
}  // namespace prefill
}  // namespace arcane

int main() {
  // Verify pure host TUs linked and execute cleanly.
  assert(std::strlen(arcane::BuildVersion()) > 0);
  const auto pipe = arcane::AddonPipeline::Compile(arcane::AddonSet::Stock());
  assert(pipe.IsStockFastPath());

  // Take function pointers of extracted HIP kernel launch wrappers so the linker
  // proves every modular .hip TU symbol resolves without launching on a GPU.
  volatile uintptr_t syms[] = {
      reinterpret_cast<uintptr_t>(&arcane::LaunchFrontColumns),
      reinterpret_cast<uintptr_t>(&arcane::LaunchEngineToFront),
      reinterpret_cast<uintptr_t>(&arcane::LaunchExl3DenseRows),
      reinterpret_cast<uintptr_t>(&arcane::LaunchPrefillPle),
      reinterpret_cast<uintptr_t>(&arcane::LaunchPrefillPleRing),
      reinterpret_cast<uintptr_t>(&arcane::LaunchAblateWrite),
      reinterpret_cast<uintptr_t>(&arcane::LaunchPrefillPack),
      reinterpret_cast<uintptr_t>(&arcane::LaunchHcFragFn),
      reinterpret_cast<uintptr_t>(&arcane::LaunchHcFragUp),
      reinterpret_cast<uintptr_t>(&arcane::LaunchPrefillHcDots),
      reinterpret_cast<uintptr_t>(&arcane::LaunchPrefillDenseHalf),
      reinterpret_cast<uintptr_t>(&arcane::LaunchPrefillHcMidPack),
      reinterpret_cast<uintptr_t>(&arcane::LaunchPrefillHcMix),
      reinterpret_cast<uintptr_t>(&arcane::HcW2Launch),
      reinterpret_cast<uintptr_t>(&arcane::HcLookaheadInit),
      reinterpret_cast<uintptr_t>(&arcane::prefill::GdnScanGateFits),
      reinterpret_cast<uintptr_t>(&arcane::prefill::LaunchGdnMaterialize),
      reinterpret_cast<uintptr_t>(&arcane::prefill::LaunchGdnPrepQkHalo),
      reinterpret_cast<uintptr_t>(&arcane::prefill::LaunchGdnScanGate),
      reinterpret_cast<uintptr_t>(&arcane::prefill::LaunchGdnLanes),
      reinterpret_cast<uintptr_t>(&arcane::prefill::LaunchGdnMicro),
      reinterpret_cast<uintptr_t>(&arcane::LaunchQsaRetainRaw),
      reinterpret_cast<uintptr_t>(&arcane::prefill::LaunchQsaPrefillCache),
      reinterpret_cast<uintptr_t>(&arcane::prefill::LaunchQsaPrefillCb),
      reinterpret_cast<uintptr_t>(&arcane::prefill::LaunchQsaPrefillUnionCb),
      reinterpret_cast<uintptr_t>(&arcane::LaunchPrefillMoeTilePairModular),
      reinterpret_cast<uintptr_t>(&arcane::LaunchPrefillMoeTileDownModular),
      reinterpret_cast<uintptr_t>(&arcane::LaunchPrefillMoePcEngineModular),
      reinterpret_cast<uintptr_t>(&arcane::LaunchPrefillMoePcDownEngineModular),
  };
  for (uintptr_t addr : syms) {
    assert(addr != 0);
  }
  std::printf("modular_link_smoke passed (%s, %zu kernel wrappers linked across 6 HIP TUs)\n",
              arcane::VersionLine().c_str(), sizeof(syms) / sizeof(syms[0]));
  return 0;
}
