// Standalone GDN-epilogue fused prefill GEMM kernel translation unit for modular CMake + Ninja builds
// (zero -fgpu-rdc). Exports ADL launch wrappers for PrefillGemmOut/Wide and HalfGemmOut with GdnPrepEpi.
#define MODULAR_BUILD 1
#define MODULAR_PREFILL_GDN_EPI_TU 1
#define MODULAR_SKIP_SHARED_GLOBALS 1

#include "../exl3/prefill_linear.h"
#include "kernels/prefill_gdn.h"

namespace arcane::prefill {
void LaunchPrefillGemmOutWithEpi(int rm, const ::arcane::LinJob* lin, const ::arcane::Exl3GemmJob* jobs,
                                 const ::arcane::Exl3GemmItem* items, int count, bool k6, bool front,
                                 const GdnPrepEpi& epi) {
  ::arcane::LaunchPrefillGemmOut(rm, lin, jobs, items, count, k6, front, epi);
}
void LaunchPrefillGemmOutWideWithEpi(int kw, int rm, bool front, const ::arcane::LinJob* lin,
                                     const ::arcane::Exl3GemmJob* jobs, const ::arcane::Exl3GemmItem* items,
                                     int count, const GdnPrepEpi& epi) {
  ::arcane::LaunchPrefillGemmOutWide(kw, rm, front, lin, jobs, items, count, epi);
}
void LaunchHalfGemmOutWithEpi(const ::arcane::LinJob* lin, const ::arcane::HalfGemmJob* jobs,
                              const ::arcane::Exl3GemmItem* items, int count, const GdnPrepEpi& epi) {
  ::arcane::HalfGemmOutKernel<::arcane::kHalfKC, GdnPrepEpi><<<count, 128>>>(lin, jobs, items, count, epi);
}
}  // namespace arcane::prefill
