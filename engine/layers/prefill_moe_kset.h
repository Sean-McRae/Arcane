#pragma once
// M1: the K sets of the pair path. Host code only, no HIP, so the CPU
// test (tests/prefill_moe_kset_test.cpp) checks the engine's own rule.
#include "../exl3/decode_support.h"
#include "../switches.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
namespace arcane {
// Only the K sets that the bench envelope byte-tested take the pair path:
// routed K3 with shared K5 (3.05) and routed K4 with shared K6 (4.05). k6 is
// the engine's flag (any K6 projection); it picks the set. Other K sets keep
// FX + Mid.
template<class Experts> inline bool PrefillMoePairKSet(bool k6, int sg, int su, int sd, const Experts& experts) {
  const int kr=k6 ? 4 : 3, ks=k6 ? 6 : 5;
  bool tested=sg==ks && su==ks && sd==ks;
  for (const auto& e : experts) tested=tested && e.K[0]==kr && e.K[1]==kr && e.K[2]==kr;
  return tested;
}
// prefill-moe: the KMAX codes (PrefillMoeKmax) that the 192-row tile kernels hold (prefill_moe_tile.h): every
// code of the RM6 MoE GEMM kernels, so every K set of kSupportedMoeWidths. 0 (no kernel set) keeps trunk's path.
constexpr bool PrefillMoeTileKmax(int kmax) {
  return kmax==5 || kmax==6 || kmax==7 || kmax==8 || kmax==kPrefillMoeK7Half || kmax==kPrefillMoeK6Low;
}
// prefill-rows: the fewest launch rows of the tile path. At 4,096 rows (about 80 rows per expert) the 192-row items
// have no decode advantage and the bench is slower (prefill-moe.md 14). That was Flash-Next: 4096 x 10 / 512 = 80
// rows per expert. Qwen4 (8 of 256 experts) has 4096 x 8 / 256 = 128 rows per expert at 4,096 rows, between
// Flash-Next's 4K (80) and 8K (160), so the Qwen4 target starts the tile path at 4,096 (local change F3, audit
// 2026-12-06). The tile and PC kernels are bitwise equal to the pair path (prefill_moe_tile.h: the same WMMA chain
// per output tile, the mid step's arithmetic, the RM6 HALF store), and merged launches, which take the tile path,
// are bitwise equal to 4,096-row grid launches, which take the pair path (prefill_launch.h), so the threshold
// changes speed only.
// Measured on Qwen4 (2026-12-06 trial, 232K cold prompt): 4,096 gave no gain (72.4-73.3 s vs 71.4 s at 8,192), so the
// upstream 8,192 stays the default on both targets; ARCANE_PF_MOE_TILE_ROWS still sweeps it.
constexpr int kPrefillMoeTileRows = 8192;
// ARCANE_PF_MOE_TILE_ROWS (a sweep knob): the fewest launch rows of the tile path; unset: kPrefillMoeTileRows;
// "off" (or 0): never. The tile path also needs the RM6 MoE shape (PrefillTiles::Moe), so a value below the RM6
// threshold acts from that threshold up.
inline int PrefillMoeTileRowsFromText(const char* text) {
  if (!text || !*text) return kPrefillMoeTileRows;
  if (std::strcmp(text, "off") == 0) return std::numeric_limits<int>::max();
  char* end = nullptr;
  const long v = std::strtol(text, &end, 10);
  if (*end || v < 0 || v > (1L << 20)) {
    std::fprintf(stderr, "ARCANE_PF_MOE_TILE_ROWS must be off or a row count in 0..1048576\n");
    std::exit(2);
  }
  return v == 0 ? std::numeric_limits<int>::max() : int(v);
}
inline int PrefillMoeTileRows() {
  static const int rows = PrefillMoeTileRowsFromText(SwitchText("ARCANE_PF_MOE_TILE_ROWS"));
  return rows;
}
constexpr bool PrefillMoeTileLaunch(int rows, int min_rows) { return rows >= min_rows; }
constexpr bool PrefillMoeTileLaunch(int rows) { return PrefillMoeTileLaunch(rows, kPrefillMoeTileRows); }
}  // namespace arcane
