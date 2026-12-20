// Pooled device storage of the prefill plan sets (local change F5, audit 2026-12-06 prefill.md).
//
// A plan set used to upload each of its ~240 arrays with its own hipMalloc and synchronous hipMemcpy, and an evicted
// set did a hipDeviceSynchronize and ~240 hipFree. Warm turns have a new row count almost every turn, so that churn
// ran on nearly every turn's TTFT path. Now every Build of a set writes its arrays into one host image
// (PrefillPlanImage, exl3/prefill_linear.h); the set takes one device slab from this pool and uploads the image with
// one hipMemcpy. An evicted set gives its slab back: the slab records an event on the null stream, and Acquire reuses
// a slab only once the device has passed that event, so a kernel queued before the eviction still reads the old
// arrays (a busy slab is skipped and a new one made). No device-wide synchronize and no hipFree on the hot path.
//
// Exactness: the arrays hold the same bytes as before (the same vectors, the same order); only their device addresses
// change, and no kernel's arithmetic depends on an address. ARCANE_PF_PLAN_POOL=0 restores the old allocations.
#pragma once
#include "../gfx1151/common.h"
#include "../switches.h"
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace arcane {
// ARCANE_PF_PLAN_POOL: 0 the per-array allocations and 16 cached plan sets (the old path); N in 1..1024 pooled
// slabs and N cached plan sets. Unset: kPrefillPlanPoolDefault.
constexpr int kPrefillPlanPoolDefault = 256;  // ~40-80 MiB of small plan sets; the 1 GiB budget still applies
constexpr int kPrefillPlanCacheOld = 16;
inline int PrefillPlanPoolSetting() {
  static const int value = [] {
    const char* text = SwitchText("ARCANE_PF_PLAN_POOL");
    if (!text || !*text) return kPrefillPlanPoolDefault;
    char* end = nullptr;
    const long v = std::strtol(text, &end, 10);
    if (*end || v < 0 || v > 1024) {
      std::fprintf(stderr, "ARCANE_PF_PLAN_POOL must be 0 (off) or 1..1024 (cached plan sets)\n");
      std::exit(2);
    }
    return int(v);
  }();
  return value;
}
inline bool PrefillPlanPoolOn() { return PrefillPlanPoolSetting() > 0; }
// Plan sets the engine keeps (the LRU entry limit of PrefillPlanBudgetExceeded).
inline size_t PrefillPlanCacheEntries() {
  return PrefillPlanPoolOn() ? size_t(PrefillPlanPoolSetting()) : size_t(kPrefillPlanCacheOld);
}

struct PlanSlab {
  char* dev = nullptr;
  size_t bytes = 0;
  hipEvent_t released{};  // recorded on the null stream when the slab went back to the pool
};

class PrefillPlanPool {
 public:
  // Free slabs kept beyond this many bytes are freed (with a device synchronize, off the usual path).
  static constexpr size_t kFreeCap = size_t(256) << 20;
  static constexpr size_t kMinSlab = size_t(64) << 10;

  // A slab of at least n bytes: a free slab of the same size class (power of two, at least 64 KiB), else a new one.
  PlanSlab Acquire(size_t n) {
    const size_t bytes = SizeClass(n);
    // A free slab of the class whose release point the device has passed (oldest release first). A slab released
    // behind still-queued work stays in the list (Release trims the list); a new slab is made instead of waiting.
    for (size_t i = 0; i < free_.size(); ++i) {
      if (free_[i].bytes != bytes) continue;
      const hipError_t q = hipEventQuery(free_[i].released);
      if (q == hipErrorNotReady) continue;
      HIP_OK(q);
      PlanSlab s = free_[i];
      free_.erase(free_.begin() + i);
      free_bytes_ -= s.bytes;
      ++reused_;
      return s;
    }
    PlanSlab s;
    s.bytes = bytes;
    HIP_OK(hipMalloc(&s.dev, bytes));
    HIP_OK(hipEventCreateWithFlags(&s.released, hipEventDisableTiming));
    ++made_;
    return s;
  }
  // Uploads a host image into the slab (one synchronous copy on the null stream).
  static void Upload(const PlanSlab& s, const std::vector<char>& image) {
    if (image.size() > s.bytes) {
      std::fprintf(stderr, "prefill plan image of %zu bytes does not fit its slab of %zu\n", image.size(), s.bytes);
      std::abort();
    }
    if (!image.empty()) HIP_OK(hipMemcpy(s.dev, image.data(), image.size(), hipMemcpyHostToDevice));
  }
  void Release(PlanSlab& s) {
    if (!s.dev) return;
    HIP_OK(hipEventRecord(s.released, 0));
    free_.push_back(s);
    free_bytes_ += s.bytes;
    s = PlanSlab{};
    if (free_bytes_ <= kFreeCap) return;
    // Rare: too many idle slabs. The oldest go; hipFree needs the device drained.
    HIP_OK(hipDeviceSynchronize());
    while (free_bytes_ > kFreeCap && !free_.empty()) {
      HIP_OK(hipFree(free_.front().dev));
      HIP_OK(hipEventDestroy(free_.front().released));
      free_bytes_ -= free_.front().bytes;
      free_.erase(free_.begin());
    }
  }
  size_t made() const { return made_; }
  size_t reused() const { return reused_; }
  static size_t SizeClass(size_t n) {
    size_t b = kMinSlab;
    while (b < n) b <<= 1;
    return b;
  }

 private:
  std::vector<PlanSlab> free_;
  size_t free_bytes_ = 0;
  size_t made_ = 0, reused_ = 0;
};
}  // namespace arcane
