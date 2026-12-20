#pragma once
#include <cstddef>

namespace arcane {
constexpr size_t kPrefillPlanBytes = size_t(1) << 30;
constexpr size_t kPrefillPlanCache = 16;

// max_entries: the plan sets kept (kPrefillPlanCache; ARCANE_PF_PLAN_POOL sets it, prefill_plan_pool.h).
inline bool PrefillPlanBudgetExceeded(size_t entries, size_t cached, size_t added,
                                      size_t max_entries = kPrefillPlanCache) {
  // Keep one oversized custom plan usable, but evict every other plan first.
  if (entries == 0) return false;
  return entries >= max_entries || added > kPrefillPlanBytes ||
         cached > kPrefillPlanBytes - added;
}
}  // namespace arcane
