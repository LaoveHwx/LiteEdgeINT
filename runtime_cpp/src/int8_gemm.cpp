#include "int8_kernel.hpp"

#include <stdexcept>

int32_t int8_dot(const int8_t* lhs, const int8_t* rhs, int size) {
  int32_t acc = 0;
  for (int i = 0; i < size; ++i) {
    acc += static_cast<int32_t>(lhs[i]) * static_cast<int32_t>(rhs[i]);
  }
  return acc;
}

std::vector<int32_t> int8_gemm(const std::vector<int8_t>& lhs, const std::vector<int8_t>& rhs, int m, int k, int n) {
  if (static_cast<int>(lhs.size()) != m * k || static_cast<int>(rhs.size()) != k * n) {
    throw std::runtime_error("Bad GEMM dimensions");
  }
  std::vector<int32_t> out(m * n, 0);
  for (int row = 0; row < m; ++row) {
    for (int col = 0; col < n; ++col) {
      int32_t acc = 0;
      for (int inner = 0; inner < k; ++inner) {
        acc += static_cast<int32_t>(lhs[row * k + inner]) * static_cast<int32_t>(rhs[inner * n + col]);
      }
      out[row * n + col] = acc;
    }
  }
  return out;
}
