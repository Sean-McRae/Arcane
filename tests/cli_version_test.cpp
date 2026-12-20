// arcane --version: the text, and the request check, without a GPU. The version text is in engine/cli/version.h.
#include <cassert>
#include <cstdio>
#include <cstring>
#include <string>

#include "../engine/cli/version.h"

namespace {
bool Request(std::initializer_list<const char*> args) {
  std::string storage[4];
  char* argv[4] = {};
  int argc = 0;
  for (const char* arg : args) {
    storage[argc] = arg;
    argv[argc] = storage[argc].data();
    ++argc;
  }
  return arcane::IsVersionRequest(argc, argv);
}
}  // namespace

int main() {
  assert(Request({"arcane", "--version"}));
  assert(!Request({"arcane"}));
  assert(!Request({"arcane", "gen"}));
  assert(!Request({"arcane", "--version", "x"}));
  assert(!Request({"arcane", "serve", "--version"}));
  assert(!Request({"arcane", "--versions"}));
  assert(std::strlen(arcane::BuildVersion()) > 0);
  assert(std::string(arcane::BuildVersion()).find_first_not_of("0123456789.") == std::string::npos);
  assert(arcane::VersionLine() == std::string("arcane ") + arcane::BuildVersion());
  std::puts("cli_version_test ok");
  return 0;
}
