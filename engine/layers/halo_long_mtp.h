// ARCANE_HALO_LONG_MTP (local, Halo-Management, 2026-12-16): long-context MTP drafting. Drafts and launch plans only:
// the verify pass commits target tokens, so the output does not depend on any bit.
//
//   unset or "on": every bit (31); "0" or "off": none; else an integer mask (decimal or 0x hex) of:
//     1  a full-window request (mtp_prefix 0) keeps merged bulk launches: the MTP warms per grid chunk of the launch
//        (upstream v0.44.6 PrefillWarmupStop). Without it the warm-up start (row 0) cuts every launch to one chunk
//     2  the bulk warm-up pass takes 128 or more pairs instead of 1,024, when the slot's MTP cache holds the whole
//        context (upstream v0.44.6 kMtpBulkMinPairs)
//     4  a full-window request keeps MTP history that does not start at row 0, across turns, saves and slot checkpoints
//        (batch_mtp_history.h), and its prompt frontiers and launch cuts stay those of a bounded window
//     8  decode and verify rows above 32K positions select QSA blocks in one register pass (upstream v0.44.5
//        QsaTopUsesReg); the selection is bit-equal. The only bit that acts with a bounded MTP window
//    16  the bulk warm-up pass projects K, V and indexer keys only, not Q (upstream v0.44.6); the MTP cache rows are the same
// This header includes no engine code, so kernels may include it.
#pragma once
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "../switches.h"

namespace arcane {
enum HaloLongMtpBit : unsigned {
  kLongMtpMerge = 1u,
  kLongMtpBulk128 = 2u,
  kLongMtpHistory = 4u,
  kLongMtpQsaReg = 8u,
  kLongMtpWarmKv = 16u,
};
constexpr unsigned kHaloLongMtpAll = 31u;

// Every bit for an unset switch. Stops the process on text that is not a mask.
inline unsigned HaloLongMtpParse(const char* v) {
  if (!v || !*v || std::strcmp(v, "on") == 0) return kHaloLongMtpAll;
  if (std::strcmp(v, "off") == 0) return 0;
  char* end = nullptr;
  const unsigned long m = std::strtoul(v, &end, 0);
  if (!end || *end || *v == '-' || m > kHaloLongMtpAll) {
    std::fprintf(stderr, "ARCANE_HALO_LONG_MTP must be on, off or a mask 0..%u, not \"%s\"\n", kHaloLongMtpAll, v);
    std::exit(2);
  }
  return static_cast<unsigned>(m);
}
inline bool HaloLongMtp(unsigned bit) {
  static const unsigned mask = HaloLongMtpParse(SwitchText("ARCANE_HALO_LONG_MTP"));
  return (mask & bit) != 0;
}
// ARCANE_HALO_STATE_MTP_ROWS=N: the MTP rows that the disk identity names (0: the slot's own rows, the default). A
// server that moves from a bounded window to --mtp-window 0 sets the old rows (window + 33024) to keep its directory:
// its states hold no MTP rows, so they fit. One way: an engine with the old, smaller MTP cache refuses states that this
// one then writes there, so copy the directory first (cp -a --reflink=always).
inline int HaloStateMtpRows(int own) {
  const char* v = SwitchText("ARCANE_HALO_STATE_MTP_ROWS");
  if (!v || !*v) return own;
  char* end = nullptr;
  const long rows = std::strtol(v, &end, 10);
  if (*end || rows < 0 || rows > own) {
    std::fprintf(stderr, "ARCANE_HALO_STATE_MTP_ROWS must be 0..%d (the slot's MTP rows), not \"%s\"\n", own, v);
    std::exit(2);
  }
  return rows ? int(rows) : own;
}
}  // namespace arcane
