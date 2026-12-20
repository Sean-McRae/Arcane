// QsaUnionBuildKernel (local Halo-Management segmented mask) against a CPU reference of the union list: for every row
// tile, the blocks any row attends, sorted by row mask 15 down to 1, then ascending block. Covers one-segment parts,
// parts just across the segment size (kUnionSegBlocks blocks, ~391K positions) and parts up to ~1M positions.
// GPU test: build with `make build/tests/halo_qsa_union_test`, run with no arguments.
#ifndef QWEN4_MODEL_TARGET
#define QWEN4_MODEL_TARGET 1
#endif
#include "../engine/model/flashnext/model.h"
#include "../engine/layers/ops.h"
#include "../engine/layers/kernels/prefill_qsa_union.h"

#include <algorithm>
#include <cstdio>
#include <random>
#include <set>
#include <vector>

using namespace arcane;
using namespace arcane::prefill;

#define CHECK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { std::printf("HIP %s at %d\n", hipGetErrorString(e_), __LINE__); return 1; } } while (0)

static int Case(int pos0, int R, bool dense, std::mt19937& rng) {
  std::vector<int> nsel(R), sel((size_t)R * kSelBlocks, 0);
  for (int r = 0; r < R; ++r) {
    const int p = pos0 + r, nb = (p + 1) / 4;
    if (dense) { nsel[r] = -1; continue; }
    const int want = std::min(kSelBlocks, std::max(1, nb));
    std::set<int> pick;
    while ((int)pick.size() < want) pick.insert(int(rng() % std::max(1, nb)));
    int k = 0;
    for (int b : pick) sel[(size_t)r * kSelBlocks + k++] = b;
    nsel[r] = k;
  }
  const int tiles = (R + kUnionRows - 1) / kUnionRows;
  int *d_sel, *d_nsel, *d_list, *d_count;
  CHECK(hipMalloc(&d_sel, sel.size() * sizeof(int)));
  CHECK(hipMalloc(&d_nsel, nsel.size() * sizeof(int)));
  CHECK(hipMalloc(&d_list, (size_t)tiles * kUnionCap * sizeof(int)));
  CHECK(hipMalloc(&d_count, tiles * sizeof(int)));
  CHECK(hipMemcpy(d_sel, sel.data(), sel.size() * sizeof(int), hipMemcpyHostToDevice));
  CHECK(hipMemcpy(d_nsel, nsel.data(), nsel.size() * sizeof(int), hipMemcpyHostToDevice));
  CHECK(hipMemset(d_list, 0xff, (size_t)tiles * kUnionCap * sizeof(int)));
  QsaArgs a{};
  a.sel = d_sel; a.nsel = d_nsel; a.pos0 = pos0; a.R = R;
  QsaUnion u{d_list, d_count};
  const int blocks = (pos0 + R - 1) / 4 + 1;
  QsaUnionBuildKernel<<<tiles, 256, QsaUnionMaskBytes(std::min(blocks, kUnionSegBlocks))>>>(a, u);
  CHECK(hipGetLastError());
  CHECK(hipDeviceSynchronize());
  std::vector<int> list((size_t)tiles * kUnionCap), count(tiles);
  CHECK(hipMemcpy(list.data(), d_list, list.size() * sizeof(int), hipMemcpyDeviceToHost));
  CHECK(hipMemcpy(count.data(), d_count, count.size() * sizeof(int), hipMemcpyDeviceToHost));
  (void)hipFree(d_sel); (void)hipFree(d_nsel); (void)hipFree(d_list); (void)hipFree(d_count);
  int bad = 0;
  for (int tile = 0; tile < tiles; ++tile) {
    const int r0 = tile * kUnionRows, rows = std::min(kUnionRows, R - r0);
    const int tb = (pos0 + r0 + rows - 1) / 4 + 1;
    std::vector<int> mask(tb, 0);
    for (int i = 0; i < rows; ++i) {
      const int r = r0 + i, p = pos0 + r;
      if (nsel[r] < 0) { for (int b = 0; b <= p / 4; ++b) mask[b] |= 1 << i; continue; }
      for (int s = 0; s < nsel[r]; ++s) mask[sel[(size_t)r * kSelBlocks + s]] |= 1 << i;
      for (int b = (p + 1) / 4; b <= p / 4; ++b) mask[b] |= 1 << i;
    }
    std::vector<int> want;
    for (int m = 15; m >= 1; --m)
      for (int b = 0; b < tb; ++b) if (mask[b] == m) want.push_back(b | m << 24);
    if ((int)want.size() > kUnionCap) { std::printf("case too large for the list cap\n"); return 1; }
    if (count[tile] != (int)want.size() ||
        !std::equal(want.begin(), want.end(), list.begin() + (size_t)tile * kUnionCap)) {
      if (bad++ < 3) std::printf("  mismatch pos0=%d tile=%d count %d want %zu\n", pos0, tile, count[tile], want.size());
    }
  }
  std::printf("pos0=%7d R=%3d %s blocks=%6d segments=%d: %s\n", pos0, R, dense ? "dense " : "sparse", blocks,
              (blocks + kUnionSegBlocks - 1) / kUnionSegBlocks, bad ? "FAIL" : "ok");
  return bad ? 1 : 0;
}

int main() {
  std::mt19937 rng(12345);
  int failed = 0;
  failed += Case(0, 64, true, rng);
  failed += Case(200, 128, true, rng);
  const int seg_pos = kUnionSegBlocks * 4;
  for (int pos0 : {1000, 150000, 262000, seg_pos - 300, seg_pos - 64, seg_pos - 3, seg_pos + 5, 400000, 524000,
                   700001, 1048000})
    failed += Case(pos0, 256, false, rng);
  std::printf("halo_qsa_union_test: %s (%d failed)\n", failed ? "FAIL" : "PASS", failed);
  return failed ? 1 : 0;
}
