// ARCANE_HALO_FUSE (local, Halo-Management): bitwise launch and host-sync reductions of the decode, verify and MTP
// passes. Every bit keeps every value of the pass bit for bit (each fused kernel runs the same expressions in the same
// order as the kernels it replaces); the bits only remove kernel boundaries and host waits.
//
//   unset or "on": every bit (63); "0" or "off": none; else an integer mask (decimal or 0x hex) of:
//     1  MoE route + unique map in one launch (MoeRouteUniqueKernel; R >= 2 trunk and MTP passes)
//     2  MoE combine + ablation write-back in one launch (MoeRowsCombineAblateKernel; ablated layers)
//     4  HC dots + HC mix in one launch (HcQ8FusedKernel; every int8 HC read of a decode or verify pass)
//     8  BF16 mtp.fc_hidden reads its weight once for all rows (Bf16SquareRowsKernel)
//    16  Head/Mtp: one host wait per pass (lookahead StopAsync; the greedy IDs go straight to pinned memory)
//    32  MTP passes start the lookahead helper at the MTP weights instead of trunk layer 0
//    64  the attention ablation write-back runs inside the next HC read's launch (needs bit 4)
// This header includes no engine code, so kernels may include it.
#pragma once
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "../switches.h"

namespace arcane {
enum HaloFuseBit : unsigned {
  kHaloRouteUnique = 1u,
  kHaloCombineAblate = 2u,
  kHaloHcFused = 4u,
  kHaloFcOnce = 8u,
  kHaloHostWait = 16u,
  kHaloMtpLookahead = 32u,
  kHaloAttnAblate = 64u,
};
constexpr unsigned kHaloFuseAll = 127u;

// Every bit for an unset switch. Stops the process on text that is not a mask.
inline unsigned HaloFuseParse(const char* v) {
  if (!v || !*v || std::strcmp(v, "on") == 0) return kHaloFuseAll;
  if (std::strcmp(v, "off") == 0) return 0;
  char* end = nullptr;
  const unsigned long m = std::strtoul(v, &end, 0);
  if (!end || *end || m > kHaloFuseAll) {
    std::fprintf(stderr, "ARCANE_HALO_FUSE must be on, off or a mask 0..%u, not \"%s\"\n", kHaloFuseAll, v);
    std::exit(2);
  }
  return static_cast<unsigned>(m);
}

inline unsigned HaloFuseMask() {
  static const unsigned mask = HaloFuseParse(SwitchText("ARCANE_HALO_FUSE"));
  return mask;
}

inline bool HaloFuse(unsigned bit) { return (HaloFuseMask() & bit) != 0; }
}  // namespace arcane
