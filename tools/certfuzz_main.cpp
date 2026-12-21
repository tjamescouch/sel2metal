// build/certfuzz FIRST_SEED N [family ...]
// One JSON line a case. "WRONG" = sel2metal said `stationary`, yet a lower
// feasible point sits next to the answer. Statuses starting "refused" are
// not failures. See tools/certfuzz.hpp.
#include <cstdlib>
#include <iostream>
#include <map>

#include "certfuzz.hpp"

int main(int argc, char** argv) {
  if (argc < 3) {
    std::cerr << "usage: certfuzz FIRST_SEED N [family ...]\n";
    return 2;
  }
  const uint32_t first = static_cast<uint32_t>(std::atoi(argv[1]));
  const uint32_t n = static_cast<uint32_t>(std::atoi(argv[2]));
  std::vector<std::string> fams(argv + 3, argv + argc);
  if (fams.empty()) fams = certfuzz::families();
  std::map<std::string, int> tally;
  for (uint32_t s = first; s < first + n; ++s) {
    for (const auto& f : fams) {
      certfuzz::Outcome o = certfuzz::run(s, f);
      std::cout << certfuzz::json(o) << std::endl;
      ++tally[o.wrong() ? "WRONG" : o.status == "ok" ? "ok" : o.status == "error" ? "error" : "refused"];
    }
  }
  for (const auto& [k, v] : tally) std::cerr << k << ": " << v << "\n";
  return 0;
}
