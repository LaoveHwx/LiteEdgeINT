#pragma once

#include <cstdint>
#include <numeric>
#include <stdexcept>
#include <vector>

struct TensorI8 {
  std::vector<int> shape;
  std::vector<int8_t> data;

  int elements() const {
    if (shape.empty()) {
      return 0;
    }
    return std::accumulate(shape.begin(), shape.end(), 1, [](int a, int b) { return a * b; });
  }

  void validate() const {
    if (elements() != static_cast<int>(data.size())) {
      throw std::runtime_error("Tensor shape does not match data size");
    }
  }
};
