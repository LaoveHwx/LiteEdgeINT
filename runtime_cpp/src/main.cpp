#include <chrono>
#include <iostream>
#include <numeric>
#include <vector>

#include "int8_kernel.hpp"
#include "model_loader.hpp"
#include "scheduler.hpp"

int main() {
  RuntimeConfig config;
  TensorI8 input = load_dummy_input();
  input.validate();

  std::vector<int8_t> weights(input.data.size(), 1);
  int32_t output = 0;

  for (int i = 0; i < config.warmup; ++i) {
    output = int8_dot(input.data.data(), weights.data(), static_cast<int>(input.data.size()));
  }

  auto start = std::chrono::high_resolution_clock::now();
  for (int i = 0; i < config.runs; ++i) {
    output = int8_dot(input.data.data(), weights.data(), static_cast<int>(input.data.size()));
  }
  auto end = std::chrono::high_resolution_clock::now();
  double latency_ms = std::chrono::duration<double, std::milli>(end - start).count() / config.runs;

  write_runtime_report("runtime_benchmark.txt", latency_ms, output);
  std::cout << "LiteEdgeINT int8_infer latency_ms=" << latency_ms << " output=" << output << "\n";
  return 0;
}
