// The grammar compile helper program (constraint_helper.h). The engine library holds its image and starts it; the
// program itself holds no image.
#include "constraint_helper.h"

namespace arcane {
std::span<const unsigned char> ConstraintHelperImage() { return {}; }
}  // namespace arcane

int main() { return arcane::ConstraintHelperMain(0); }
