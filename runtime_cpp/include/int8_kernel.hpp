#pragma once

#include <cstdint>
#include <vector>

int32_t int8_dot(const int8_t* lhs, const int8_t* rhs, int size);
std::vector<int32_t> int8_gemm(const std::vector<int8_t>& lhs, const std::vector<int8_t>& rhs, int m, int k, int n);
int32_t int8_conv3x3_sum(const int8_t* input, const int8_t* kernel, int width);
