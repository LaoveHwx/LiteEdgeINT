#include "int8_kernel.hpp"

int32_t int8_conv3x3_sum(const int8_t* input, const int8_t* kernel, int width) {
  int32_t acc = 0;
  for (int y = 0; y < 3; ++y) {
    for (int x = 0; x < 3; ++x) {
      acc += static_cast<int32_t>(input[y * width + x]) * static_cast<int32_t>(kernel[y * 3 + x]);
    }
  }
  return acc;
}
