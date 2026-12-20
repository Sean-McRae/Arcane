// The helper image of constraint_helper_image.S (constraint_helper.h).
#include "constraint_helper.h"

extern "C" const unsigned char arcane_grammar_helper_image_begin[];
extern "C" const unsigned char arcane_grammar_helper_image_end[];

namespace arcane {
std::span<const unsigned char> ConstraintHelperImage() {
  return {arcane_grammar_helper_image_begin, arcane_grammar_helper_image_end};
}
}  // namespace arcane
