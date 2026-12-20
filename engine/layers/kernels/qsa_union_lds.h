// The LDS budget of the QSA union flash. One part's block mask and its fixed tables must fit in 64 KiB;
// a part that does not fit runs the per-row flash instead. The choice depends only on the part's end (pos0 + R), so a
// Pre cut piece must end on the same side of the budget as the whole part (PrefillPreCutValid).
#pragma once

namespace arcane::prefill {
constexpr int kUnionStaticLds = (16 * 256 + 4 * 16) * (int)sizeof(int), kUnionMaxLds = 65536;
// Bytes of the packed block mask (4 bits per 4-position block, 8 blocks per 32-bit word; QsaUnionBuildKernel).
inline constexpr int QsaUnionMaskBytes(int blocks) { return (blocks + 7) / 8 * 4; }
// Blocks of one LDS mask segment (local Halo-Management: the build kernel runs a part segment by segment), a multiple
// of 8 so that a block keeps its nibble position in every segment.
constexpr int kUnionSegBlocks = (kUnionMaxLds - kUnionStaticLds) / 4 * 8;
// The longest part end that runs the union flash (the Qwen4 native context); the build is segmented below it.
constexpr int kUnionMaxPositions = 1 << 20;
// True when a part of `R` rows from `pos0` runs the union flash; false runs the per-row flash.
inline bool QsaUnionFits(int pos0, int R) { return pos0 + R <= kUnionMaxPositions; }
}  // namespace arcane::prefill
