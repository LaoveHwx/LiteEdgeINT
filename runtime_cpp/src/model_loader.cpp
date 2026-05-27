#include "model_loader.hpp"

#include <fstream>

TensorI8 load_dummy_input() {
  TensorI8 tensor;
  tensor.shape = {1, 3, 32, 32};
  tensor.data.resize(1 * 3 * 32 * 32);
  for (int i = 0; i < static_cast<int>(tensor.data.size()); ++i) {
    tensor.data[i] = static_cast<int8_t>((i % 13) - 6);
  }
  return tensor;
}

void write_runtime_report(const std::string& path, double latency_ms, int output_value) {
  std::ofstream report(path);
  report << "latency_ms=" << latency_ms << "\n";
  report << "output=" << output_value << "\n";
}
