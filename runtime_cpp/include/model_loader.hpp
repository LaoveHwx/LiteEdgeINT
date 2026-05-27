#pragma once

#include <string>

#include "tensor.hpp"

TensorI8 load_dummy_input();
void write_runtime_report(const std::string& path, double latency_ms, int output_value);
