#include <cuda/std/random>

#include <cassert>
#include <cstdint>
#include <sstream>

#include "base.h"

template <unsigned R>
void check_round_count()
{
  using namespace cuda::std;
  using Candidate = philox_engine<uint32_t, 32, 4, R, 13, 17, 19, 23>;
  using Control   = philox_base_engine<uint32_t, 32, 4, R, 13, 17, 19, 23>;
  Candidate e;
  Control b;
  constexpr uint32_t top = ~uint32_t{0};
  for (auto ctr : {array<uint32_t, 4>{3, top, top, top - 1}, array<uint32_t, 4>{top, top, top, top}})
  {
    e.set_counter(ctr);
    b.set_counter(ctr);
    for (unsigned i = 0; i < 25; ++i)
    {
      assert(e() == b());
    }
    for (unsigned i = 0; i < 13; ++i)
    {
      e.discard(i);
      b.discard(i);
      auto copy = e;
      auto ref  = b;
      for (unsigned j = 0; j < 40; ++j)
      {
        assert(copy() == ref());
        assert(e() == b());
      }
    }
    e.seed(42);
    b.seed(42);
    for (unsigned j = 0; j < 21; ++j)
    {
      assert(e() == b());
    }
    std::stringstream ss;
    ss << b;
    e.seed(11);
    ss >> e;
    assert(!ss.fail());
    auto saved = e;
    std::istringstream bad("0 0 1 X");
    bad >> e;
    assert(bad.fail() && e == saved);
    for (unsigned j = 0; j < 17; ++j)
    {
      assert(e() == b());
    }
  }
}
int main()
{
  check_round_count<1>();
  check_round_count<2>();
  check_round_count<3>();
  check_round_count<10>();
}
