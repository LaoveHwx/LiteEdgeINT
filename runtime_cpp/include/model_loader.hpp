#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "tensor.hpp"

struct QuantTensorInfo {
  std::string name;
  std::string source_node;
  std::string role;
  std::string data_type;
  std::vector<int64_t> shape;
  double scale = 0.0;
  int zero_point = 0;
  std::string quantization;
  int64_t offset_bytes = 0;
  int64_t size_bytes = 0;
  std::vector<int8_t> data;

  int64_t elements() const;
};

struct QuantBiasInfo {
  std::string name;
  std::string source_node;
  std::string data_type;
  std::vector<int64_t> shape;
  double scale = 0.0;
  double input_scale = 0.0;
  double weight_scale = 0.0;
  int zero_point = 0;
  int64_t offset_bytes = 0;
  int64_t size_bytes = 0;
  std::vector<int32_t> data;
};

struct RequantInfo {
  std::string op;
  std::string op_type;
  double input_scale = 0.0;
  double weight_scale = 0.0;
  double accumulator_scale = 0.0;
  double output_scale = 0.0;
  double multiplier = 0.0;
  std::string saturate;
};

struct QuantArtifacts {
  std::string schema_version;
  std::string tool_name;
  std::string tool_version;
  std::string byte_order;
  std::string weight_file;
  std::string model;
  std::vector<int8_t> weight_buffer;
  std::vector<QuantTensorInfo> tensors;
};

TensorI8 load_dummy_input();
void write_runtime_report(const std::string& path, double latency_ms, int output_value);
QuantArtifacts load_quant_artifacts(const std::string& params_path, const std::string& weights_path);
void validate_quant_artifacts(const QuantArtifacts& artifacts, int expected_tensor_count, int64_t expected_weight_size);
void write_runtime_loader_report(const std::string& path, const QuantArtifacts& artifacts);
void write_weight_slice_smoke_report(const std::string& path, const QuantArtifacts& artifacts, int sample_count);
void write_kernel_smoke_report(const std::string& path, const QuantArtifacts& artifacts, int output_sample_count);
void write_execution_plan_report(const std::string& path, const QuantArtifacts& artifacts);
void write_shape_layout_report(const std::string& path, const QuantArtifacts& artifacts);
void write_feature_dry_run_report(const std::string& path, const QuantArtifacts& artifacts);
void write_conv1_feature_smoke_report(const std::string& path, const QuantArtifacts& artifacts, int output_sample_count);
void write_conv1_postprocess_smoke_report(const std::string& path, const QuantArtifacts& artifacts, int output_sample_count);
void write_conv2_feature_smoke_report(const std::string& path, const QuantArtifacts& artifacts, int output_sample_count);
void write_conv2_postprocess_smoke_report(const std::string& path, const QuantArtifacts& artifacts, int output_sample_count);
void write_fc1_feature_smoke_report(const std::string& path, const QuantArtifacts& artifacts, int output_sample_count);
void write_fc2_logits_smoke_report(const std::string& path, const QuantArtifacts& artifacts, int output_sample_count);
void write_int8_inference_report(
    const std::string& path,
    const QuantArtifacts& artifacts,
    const std::string& params_path,
    const std::string& input_i8_path,
    const std::string& bias_bin_path,
    int sample_count);
