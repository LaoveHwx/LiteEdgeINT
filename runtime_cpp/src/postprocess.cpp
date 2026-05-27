#include <algorithm>
#include <cstdint>

int8_t clamp_to_i8(int32_t value) {
  return static_cast<int8_t>(std::clamp(value, -128, 127));
}
