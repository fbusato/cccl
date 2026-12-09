#include <cuda/std/random>

#include <cassert>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <type_traits>

#include "base.h"

template <class E>
std::string text_state(const E& e)
{
  std::ostringstream out;
  out << e;
  return out.str();
}
template <class E>
E read_state(const std::string& state)
{
  E e;
  std::istringstream in(state);
  in >> e;
  assert(!in.fail());
  return e;
}
template <class E, class R>
void verify(E e, R r)
{
  assert(text_state(e) == text_state(r));
  auto old_as_new = read_state<E>(text_state(r));
  auto new_as_old = read_state<R>(text_state(e));
  assert(old_as_new == e && new_as_old == r);
  for (int i = 0; i < 64; ++i)
  {
    auto expected = r();
    assert(e() == expected && old_as_new() == expected && new_as_old() == expected);
  }
}
template <class E, class R>
void exercise()
{
  using U = typename E::result_type;
  static_assert(std::is_same_v<U, typename R::result_type>);
  using Counter = cuda::std::array<U, 4>;
  static_assert(std::is_same_v<decltype(&E::set_counter), void (E::*)(const Counter&) noexcept>);
  static_assert(E::word_size == R::word_size && E::max() == R::max());
  for (U seed : {U(0), U(7), ~U{0}})
  {
    E e(seed);
    R r(seed);
    for (auto counter : {Counter{}, Counter{~U{0}, ~U{0}, ~U{0}, ~U{0} - 1}, Counter{0x87654321U, 0, ~U{0} - 1, 123}})
    {
      e.set_counter(counter);
      r.set_counter(counter);
      for (auto skip : {0ull, 1ull, 2ull, 3ull, 4ull, 7ull, 0xffffffffull, ~0ull})
      {
        e.discard(skip);
        r.discard(skip);
        verify(e, r);
        assert(e() == r());
      }
    }
    std::seed_seq q1{0u, 0xffffffffu, 0x87654321u}, q2{0u, 0xffffffffu, 0x87654321u};
    e.seed(q1);
    r.seed(q2);
    verify(e, r);
    for (int i = 0; i < 10000; ++i)
    {
      assert(e() == r());
    }
  }
}
int main()
{
  using namespace cuda::std;
  exercise<philox4x32, philox_base4x32>();

  exercise<philox4x64, philox_base4x64>();
  using N  = philox_engine<unsigned, 32, 4, 10, 0xcd9e8d57, 0x9e3779b9, 0xd2511f53, 0xbb67ae85>;
  using BN = philox_base_engine<unsigned, 32, 4, 10, 0xcd9e8d57, 0x9e3779b9, 0xd2511f53, 0xbb67ae85>;
  exercise<N, BN>();
  std::cout
    << "sizeof(public result),sizeof(stock),sizeof(compact),sizeof(exact32 stock),sizeof(exact32 compact),sizeof(4x64 "
       "stock),sizeof(4x64 candidate) "
    << sizeof(philox4x32::result_type) << "," << sizeof(philox_base4x32) << "," << sizeof(philox4x32) << ","
    << sizeof(BN) << "," << sizeof(N) << "," << sizeof(philox_base4x64) << "," << sizeof(philox4x64) << "\n";
}
