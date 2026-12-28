#pragma once
#include "ir.hpp"
#include <cstdint>
#include <vector>

namespace sel2metal {

// The name of a Const that holds states from rng(seed, n)
inline constexpr const char* kRngStateName = "__rng_state";

// sel's rngstep: xorshift32
inline uint32_t rng_step(uint32_t x) {
  x ^= x << 13;
  x ^= x >> 17;
  return x ^ (x << 5);
}

// sel's rng(seed, n): the n starting states (sel's GUIDE.md, section 12)
std::vector<double> rng_states(double seed, double n);

// Rewrites a graph so that every state is two numbers a float32 holds
// exactly. A graph without states is left as it is.
void split_rng_states(IRGraph& g, std::vector<ValueId*> tracked);
void split_rng_states(CompiledTarget& target);

}  // namespace sel2metal
