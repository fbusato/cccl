#include <cuda/std/__random/philox_engine.h>

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <random>
#include <vector>

#include <cuda_runtime.h>

#include "base.h"

using Stock           = cuda::std::philox_base4x32;
using Candidate       = cuda::std::philox4x32;
constexpr int threads = 256;
enum Mode
{
  scalar,
  candidate
};
const char* names[] = {"baseline", "candidate"};
template <Mode m>
using EngineFor = std::conditional_t<m == scalar, Stock, Candidate>;
void check(cudaError_t result)
{
  if (result != cudaSuccess)
  {
    std::fprintf(stderr, "%s\n", cudaGetErrorString(result));
    std::exit(1);
  }
}

template <Mode mode, bool single, bool save_all = false>
__global__ void
generate(uint4* out, unsigned seed, unsigned long long offset, unsigned long long subsequence, int repeats)
{
  unsigned id = blockIdx.x * blockDim.x + threadIdx.x;
  auto sub    = subsequence + id;
  EngineFor<mode> engine(seed);
  engine.set_counter({unsigned(sub >> 32), unsigned(sub), unsigned(offset >> 32), unsigned(offset)});
  uint4 sum{};
  for (int i = 0; i < (single ? 1 : repeats); ++i)
  {
    uint4 values = {unsigned(engine()), unsigned(engine()), unsigned(engine()), unsigned(engine())};
    if constexpr (save_all)
    {
      out[i * gridDim.x * blockDim.x + id] = values;
    }
    else
    {
      sum.x ^= values.x;
      sum.y ^= values.y;
      sum.z ^= values.z;
      sum.w ^= values.w;
    }
  }
  if constexpr (!save_all)
  {
    out[id] = sum;
  }
}

template <bool single, bool save_all = false>
void launch(int mode,
            int grid,
            uint4* output,
            unsigned seed,
            unsigned long long offset,
            unsigned long long subsequence,
            int repeats)
{
#define CASE(m)                                                                                   \
  case m:                                                                                         \
    generate<m, single, save_all><<<grid, threads>>>(output, seed, offset, subsequence, repeats); \
    break
  switch (mode)
  {
    CASE(scalar);
    CASE(candidate);
  }
#undef CASE
  check(cudaGetLastError());
}

void verify(uint4* device)
{
  constexpr int repeats = 10;
  std::vector<uint4> ref(threads * repeats), got(ref.size());
  for (auto offset : {0ULL, 0xfffffffeULL, ~1ULL})
  {
    for (auto sub : {0ULL, 0x12345678fffffffeULL, ~0ULL})
    {
      for (auto seed : {0u, 0x89abcdefu})
      {
        for (int m = 0; m < 2; ++m)
        {
          launch<false, true>(m, 1, device, seed, offset, sub, repeats);
          check(cudaMemcpy(got.data(), device, got.size() * sizeof(uint4), cudaMemcpyDeviceToHost));
          if (m == 0)
          {
            ref = got;
          }
          if (std::memcmp(got.data(), ref.data(), got.size() * sizeof(uint4)))
          {
            std::exit(2);
          }
          uint4 zero_vector{0x6627e8d5, 0xe169c58d, 0xbc57ac4c, 0x9b00dbd8};
          if (!offset && !sub && !seed && std::memcmp(&got[0], &zero_vector, sizeof(uint4)))
          {
            std::exit(3);
          }
        }
      }
    }
  }
  std::fprintf(stderr,
               "Word comparison passed. Result %zu bytes. State sizes baseline/candidate %zu/%zu.\n",
               sizeof(Stock::result_type),
               sizeof(Stock),
               sizeof(Candidate));
}

template <class Engine>
__global__ void init_states(Engine* state)
{
  unsigned id = blockDim.x * blockIdx.x + threadIdx.x;
  new (state + id) Engine(12345);
  state[id].set_counter({0, id, 0, 7});
}

template <class Engine>
__global__ void update_states(Engine* states, uint4* out)
{
  unsigned id = blockDim.x * blockIdx.x + threadIdx.x;
  auto engine = states[id];
  out[id]     = {unsigned(engine()), unsigned(engine()), unsigned(engine()), unsigned(engine())};
  states[id]  = engine;
}

template <class Engine>
void state_launch(bool init, int grid, void* states, uint4* out)
{
  if (init)
  {
    init_states<<<grid, threads>>>(static_cast<Engine*>(states));
  }
  else
  {
    update_states<<<grid, threads>>>(static_cast<Engine*>(states), out);
  }
  check(cudaGetLastError());
}

void run_persisted(uint4* out, cudaEvent_t begin, cudaEvent_t end, std::mt19937& random)
{
  constexpr int grid = 8192, launches = 8;
  using Fn       = void (*)(bool, int, void*, uint4*);
  Fn run[]       = {state_launch<Stock>, state_launch<Candidate>};
  size_t sizes[] = {sizeof(Stock), sizeof(Candidate)};
  void* states[2];
  std::array<uint4, threads> reference[3], actual;
  for (int m = 0; m < 2; ++m)
  {
    check(cudaMalloc(&states[m], sizes[m] * grid * threads));
    run[m](true, grid, states[m], out);
    for (int i = 0; i < 3; ++i)
    {
      run[m](false, 1, states[m], out);
      check(cudaMemcpy(actual.data(), out, sizeof(actual), cudaMemcpyDeviceToHost));
      if (m == 0)
      {
        reference[i] = actual;
      }
      if (std::memcmp(actual.data(), reference[i].data(), sizeof(actual)))
      {
        std::exit(4);
      }
    }
    run[m](true, grid, states[m], out);
  }
  check(cudaDeviceSynchronize());
  for (int sample = -3; sample < 15; ++sample)
  {
    std::array<int, 2> order{0, 1};
    std::shuffle(order.begin(), order.end(), random);
    for (int m : order)
    {
      check(cudaEventRecord(begin));
      for (int j = 0; j < launches; ++j)
      {
        run[m](false, grid, states[m], out);
      }
      check(cudaEventRecord(end));
      check(cudaEventSynchronize(end));
      float ms;
      check(cudaEventElapsedTime(&ms, begin, end));
      double us = ms * 1000. / launches;
      if (sample >= 0)
      {
        std::printf("persist-1,%s,%d,%.6f,%.6f\n", names[m], sample, us, grid * double(threads) * 4 / (us * 1000));
      }
    }
  }
  for (auto state : states)
  {
    check(cudaFree(state));
  }
}

int main()
{
  int count = 0;
  check(cudaGetDeviceCount(&count));
  int device = -1;
  for (int i = 0; i < count; ++i)
  {
    cudaDeviceProp props{};
    check(cudaGetDeviceProperties(&props, i));
    if (std::strcmp(props.name, "NVIDIA RTX A6000") == 0 && props.major == 8 && props.minor == 6)
    {
      device = i;
      break;
    }
  }
  if (device < 0)
  {
    std::fprintf(stderr, "The benchmark requires an RTX A6000.\n");
    return 5;
  }
  check(cudaSetDevice(device));
  uint4* output;
  constexpr int large_grid = 8192, loop_grid = 512, repeats = 128, launches = 8;
  check(cudaMalloc(&output, large_grid * threads * sizeof(uint4)));
  verify(output);
  cudaEvent_t begin, end;
  check(cudaEventCreate(&begin));
  check(cudaEventCreate(&end));
  std::puts("blocks_per_thread,mode,sample,us,gwords_s");
  std::mt19937 random(491);
  for (int blocks : {1, repeats})
  {
    int grid = blocks == 1 ? large_grid : loop_grid;
    for (int sample = -3; sample < 15; ++sample)
    {
      std::array<int, 2> order{0, 1};
      std::shuffle(order.begin(), order.end(), random);
      for (int m : order)
      {
        check(cudaEventRecord(begin));
        for (int i = 0; i < launches; ++i)
        {
          if (blocks == 1)
          {
            launch<true>(m, grid, output, 12345, 7, 0, blocks);
          }
          else
          {
            launch<false>(m, grid, output, 12345, 7, 0, blocks);
          }
        }
        check(cudaEventRecord(end));
        check(cudaEventSynchronize(end));
        float ms;
        check(cudaEventElapsedTime(&ms, begin, end));
        if (sample >= 0)
        {
          double us = ms * 1000. / launches;
          std::printf(
            "%d,%s,%d,%.6f,%.6f\n", blocks, names[m], sample, us, grid * double(threads) * blocks * 4 / (us * 1000));
        }
      }
    }
  }
  run_persisted(output, begin, end, random);
  check(cudaFree(output));
}
