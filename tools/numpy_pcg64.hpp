// numpy's default generator, natively: np.random.default_rng(seed).random()
// draw for draw. sel's examples make their instances with it (the 40 cities
// of tsp are default_rng(3).random((40, 2))), so a benchmark that claims to
// run sel's case has to draw the same numbers. A different generator with
// the same seed is a different instance.
//
// SeedSequence (Melissa O'Neill's seed_seq_fe, as numpy/random/bit_generator.pyx)
// feeds PCG64 (XSL-RR 128/64, as numpy/random/src/pcg64). tests/test_main.cpp
// pins draws taken from numpy itself.
#pragma once

#include <array>
#include <cstdint>

namespace numpy_rng {

class Pcg64 {
 public:
  explicit Pcg64(uint32_t seed) {
    // SeedSequence(seed): a pool of four words mixed from the entropy
    uint32_t hash_const = 0x43b0d7e5u;
    auto hashmix = [&](uint32_t v) {
      v ^= hash_const;
      hash_const *= 0x931e8875u;
      v *= hash_const;
      v ^= v >> 16;
      return v;
    };
    auto mix = [](uint32_t x, uint32_t y) {
      uint32_t r = 0xca01f9ddu * x - 0x4973f715u * y;
      r ^= r >> 16;
      return r;
    };
    std::array<uint32_t, 4> pool{};
    for (int i = 0; i < 4; ++i) pool[static_cast<size_t>(i)] = hashmix(i == 0 ? seed : 0u);
    for (int s = 0; s < 4; ++s) {
      for (int d = 0; d < 4; ++d) {
        if (s != d) {
          pool[static_cast<size_t>(d)] =
              mix(pool[static_cast<size_t>(d)], hashmix(pool[static_cast<size_t>(s)]));
        }
      }
    }
    // generate_state(4, uint64): eight words, two to a uint64, low word first
    uint32_t hc = 0x8b51f9ddu;
    std::array<uint64_t, 4> st{};
    for (int i = 0; i < 8; ++i) {
      uint32_t v = pool[static_cast<size_t>(i % 4)];
      v ^= hc;
      hc *= 0x58f38dedu;
      v *= hc;
      v ^= v >> 16;
      st[static_cast<size_t>(i / 2)] |= static_cast<uint64_t>(v) << (32 * (i % 2));
    }
    // pcg64_set_seed: state from the first pair, stream from the second
    const u128 initstate = (static_cast<u128>(st[0]) << 64) | st[1];
    const u128 initseq = (static_cast<u128>(st[2]) << 64) | st[3];
    state_ = 0;
    inc_ = (initseq << 1) | 1;
    step();
    state_ += initstate;
    step();
  }

  uint64_t next64() {
    step();
    const uint64_t hi = static_cast<uint64_t>(state_ >> 64), lo = static_cast<uint64_t>(state_);
    const uint64_t x = hi ^ lo;
    const unsigned rot = static_cast<unsigned>(state_ >> 122);
    return (x >> rot) | (x << ((64 - rot) & 63));
  }

  // Generator.random(): 53 bits in [0, 1)
  double random() { return static_cast<double>(next64() >> 11) * (1.0 / 9007199254740992.0); }

 private:
  using u128 = unsigned __int128;
  void step() {
    const u128 mult = (static_cast<u128>(0x2360ED051FC65DA4ull) << 64) | 0x4385DF649FCCF645ull;
    state_ = state_ * mult + inc_;
  }
  u128 state_ = 0, inc_ = 0;
};

}  // namespace numpy_rng
