#include <chrono>
#include <cstdlib>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#include "int8_kernel.hpp"
#include "model_loader.hpp"
#include "scheduler.hpp"

namespace {

struct CliArgs {
  bool loader_mode = false;
  bool dummy_benchmark = false;
  std::string params_path;
  std::string weights_path;
  std::string report_path = "runtime_loader_report.json";
  std::string slice_smoke_report_path;
  std::string kernel_smoke_report_path;
  std::string execution_plan_report_path;
  std::string shape_layout_report_path;
  std::string feature_dry_run_report_path;
  std::string conv1_feature_smoke_report_path;
  std::string conv1_postprocess_smoke_report_path;
  std::string conv2_feature_smoke_report_path;
  std::string conv2_postprocess_smoke_report_path;
  std::string fc1_feature_smoke_report_path;
  std::string fc2_logits_smoke_report_path;
  std::string int8_infer_report_path;
  std::string input_i8_path;
  std::string bias_weights_path;
  int inference_sample_count = 32;
  int slice_sample_count = 8;
  int kernel_output_sample_count = 8;
  int feature_output_sample_count = 12;
  int expected_tensor_count = -1;
  int64_t expected_weight_size = -1;
};

int parse_int_arg(const std::string& value, const std::string& name) {
  try {
    return std::stoi(value);
  } catch (const std::exception&) {
    throw std::runtime_error("Bad integer for " + name + ": " + value);
  }
}

int64_t parse_i64_arg(const std::string& value, const std::string& name) {
  try {
    return std::stoll(value);
  } catch (const std::exception&) {
    throw std::runtime_error("Bad integer for " + name + ": " + value);
  }
}

void print_usage(const char* argv0) {
  std::cout
      << "Usage:\n"
      << "  " << argv0 << " --params quant_params.json --weights int8_weight.bin "
      << "--report runtime_loader_report.json [--expected-tensor-count N] "
      << "[--expected-weight-size-bytes N] [--slice-smoke-report report.json] "
      << "[--slice-sample-count N] [--kernel-smoke-report report.json] "
      << "[--kernel-output-sample-count N] [--execution-plan-report report.json] "
      << "[--shape-layout-report report.json] [--feature-dry-run-report report.json] "
      << "[--conv1-feature-smoke-report report.json] "
      << "[--conv1-postprocess-smoke-report report.json] "
      << "[--conv2-feature-smoke-report report.json] "
      << "[--conv2-postprocess-smoke-report report.json] "
      << "[--fc1-feature-smoke-report report.json] "
      << "[--fc2-logits-smoke-report report.json] [--feature-output-sample-count N] "
      << "[--int8-infer-report report.json --input-i8 input_i8.bin --bias-weights int32_bias.bin "
      << "[--inference-sample-count N]]\n"
      << "  " << argv0 << " --dummy-benchmark\n";
}

CliArgs parse_args(int argc, char** argv) {
  CliArgs args;
  for (int i = 1; i < argc; ++i) {
    const std::string flag = argv[i];
    auto require_value = [&](const std::string& name) -> std::string {
      if (i + 1 >= argc) {
        throw std::runtime_error("Missing value for " + name);
      }
      return argv[++i];
    };

    if (flag == "--params") {
      args.params_path = require_value(flag);
      args.loader_mode = true;
    } else if (flag == "--weights") {
      args.weights_path = require_value(flag);
      args.loader_mode = true;
    } else if (flag == "--report") {
      args.report_path = require_value(flag);
    } else if (flag == "--slice-smoke-report") {
      args.slice_smoke_report_path = require_value(flag);
    } else if (flag == "--slice-sample-count") {
      args.slice_sample_count = parse_int_arg(require_value(flag), flag);
    } else if (flag == "--kernel-smoke-report") {
      args.kernel_smoke_report_path = require_value(flag);
    } else if (flag == "--kernel-output-sample-count") {
      args.kernel_output_sample_count = parse_int_arg(require_value(flag), flag);
    } else if (flag == "--execution-plan-report") {
      args.execution_plan_report_path = require_value(flag);
    } else if (flag == "--shape-layout-report") {
      args.shape_layout_report_path = require_value(flag);
    } else if (flag == "--feature-dry-run-report") {
      args.feature_dry_run_report_path = require_value(flag);
    } else if (flag == "--conv1-feature-smoke-report") {
      args.conv1_feature_smoke_report_path = require_value(flag);
    } else if (flag == "--conv1-postprocess-smoke-report") {
      args.conv1_postprocess_smoke_report_path = require_value(flag);
    } else if (flag == "--conv2-feature-smoke-report") {
      args.conv2_feature_smoke_report_path = require_value(flag);
    } else if (flag == "--conv2-postprocess-smoke-report") {
      args.conv2_postprocess_smoke_report_path = require_value(flag);
    } else if (flag == "--fc1-feature-smoke-report") {
      args.fc1_feature_smoke_report_path = require_value(flag);
    } else if (flag == "--fc2-logits-smoke-report") {
      args.fc2_logits_smoke_report_path = require_value(flag);
    } else if (flag == "--int8-infer-report") {
      args.int8_infer_report_path = require_value(flag);
    } else if (flag == "--input-i8") {
      args.input_i8_path = require_value(flag);
    } else if (flag == "--bias-weights") {
      args.bias_weights_path = require_value(flag);
    } else if (flag == "--inference-sample-count") {
      args.inference_sample_count = parse_int_arg(require_value(flag), flag);
    } else if (flag == "--feature-output-sample-count") {
      args.feature_output_sample_count = parse_int_arg(require_value(flag), flag);
    } else if (flag == "--expected-tensor-count") {
      args.expected_tensor_count = parse_int_arg(require_value(flag), flag);
    } else if (flag == "--expected-weight-size-bytes") {
      args.expected_weight_size = parse_i64_arg(require_value(flag), flag);
    } else if (flag == "--dummy-benchmark") {
      args.dummy_benchmark = true;
    } else if (flag == "--help" || flag == "-h") {
      print_usage(argv[0]);
      std::exit(0);
    } else {
      throw std::runtime_error("Unknown argument: " + flag);
    }
  }

  if (args.loader_mode && (args.params_path.empty() || args.weights_path.empty())) {
    throw std::runtime_error("Loader mode requires both --params and --weights");
  }
  return args;
}

int run_dummy_benchmark() {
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

}  // namespace

int main(int argc, char** argv) {
  try {
    const CliArgs args = parse_args(argc, argv);
    if (!args.loader_mode) {
      return run_dummy_benchmark();
    }

    QuantArtifacts artifacts = load_quant_artifacts(args.params_path, args.weights_path);
    validate_quant_artifacts(artifacts, args.expected_tensor_count, args.expected_weight_size);
    write_runtime_loader_report(args.report_path, artifacts);
    if (!args.slice_smoke_report_path.empty()) {
      write_weight_slice_smoke_report(args.slice_smoke_report_path, artifacts, args.slice_sample_count);
    }
    if (!args.kernel_smoke_report_path.empty()) {
      write_kernel_smoke_report(args.kernel_smoke_report_path, artifacts, args.kernel_output_sample_count);
    }
    if (!args.execution_plan_report_path.empty()) {
      write_execution_plan_report(args.execution_plan_report_path, artifacts);
    }
    if (!args.shape_layout_report_path.empty()) {
      write_shape_layout_report(args.shape_layout_report_path, artifacts);
    }
    if (!args.feature_dry_run_report_path.empty()) {
      write_feature_dry_run_report(args.feature_dry_run_report_path, artifacts);
    }
    if (!args.conv1_feature_smoke_report_path.empty()) {
      write_conv1_feature_smoke_report(args.conv1_feature_smoke_report_path, artifacts, args.feature_output_sample_count);
    }
    if (!args.conv1_postprocess_smoke_report_path.empty()) {
      write_conv1_postprocess_smoke_report(args.conv1_postprocess_smoke_report_path, artifacts, args.feature_output_sample_count);
    }
    if (!args.conv2_feature_smoke_report_path.empty()) {
      write_conv2_feature_smoke_report(args.conv2_feature_smoke_report_path, artifacts, args.feature_output_sample_count);
    }
    if (!args.conv2_postprocess_smoke_report_path.empty()) {
      write_conv2_postprocess_smoke_report(args.conv2_postprocess_smoke_report_path, artifacts, args.feature_output_sample_count);
    }
    if (!args.fc1_feature_smoke_report_path.empty()) {
      write_fc1_feature_smoke_report(args.fc1_feature_smoke_report_path, artifacts, args.feature_output_sample_count);
    }
    if (!args.fc2_logits_smoke_report_path.empty()) {
      write_fc2_logits_smoke_report(args.fc2_logits_smoke_report_path, artifacts, args.feature_output_sample_count);
    }
    if (!args.int8_infer_report_path.empty()) {
      if (args.input_i8_path.empty() || args.bias_weights_path.empty()) {
        throw std::runtime_error("--int8-infer-report 需要同时提供 --input-i8 和 --bias-weights");
      }
      write_int8_inference_report(
          args.int8_infer_report_path, artifacts, args.params_path,
          args.input_i8_path, args.bias_weights_path, args.inference_sample_count);
    }

    std::cout << "Runtime loader 只读验证通过\n";
    std::cout << "tensor_count=" << artifacts.tensors.size() << "\n";
    std::cout << "weight_size_bytes=" << artifacts.weight_buffer.size() << "\n";
    std::cout << "report=" << args.report_path << "\n";
    if (!args.slice_smoke_report_path.empty()) {
      std::cout << "slice_smoke_report=" << args.slice_smoke_report_path << "\n";
    }
    if (!args.kernel_smoke_report_path.empty()) {
      std::cout << "kernel_smoke_report=" << args.kernel_smoke_report_path << "\n";
    }
    if (!args.execution_plan_report_path.empty()) {
      std::cout << "execution_plan_report=" << args.execution_plan_report_path << "\n";
    }
    if (!args.shape_layout_report_path.empty()) {
      std::cout << "shape_layout_report=" << args.shape_layout_report_path << "\n";
    }
    if (!args.feature_dry_run_report_path.empty()) {
      std::cout << "feature_dry_run_report=" << args.feature_dry_run_report_path << "\n";
    }
    if (!args.conv1_feature_smoke_report_path.empty()) {
      std::cout << "conv1_feature_smoke_report=" << args.conv1_feature_smoke_report_path << "\n";
    }
    if (!args.conv1_postprocess_smoke_report_path.empty()) {
      std::cout << "conv1_postprocess_smoke_report=" << args.conv1_postprocess_smoke_report_path << "\n";
    }
    if (!args.conv2_feature_smoke_report_path.empty()) {
      std::cout << "conv2_feature_smoke_report=" << args.conv2_feature_smoke_report_path << "\n";
    }
    if (!args.conv2_postprocess_smoke_report_path.empty()) {
      std::cout << "conv2_postprocess_smoke_report=" << args.conv2_postprocess_smoke_report_path << "\n";
    }
    if (!args.fc1_feature_smoke_report_path.empty()) {
      std::cout << "fc1_feature_smoke_report=" << args.fc1_feature_smoke_report_path << "\n";
    }
    if (!args.fc2_logits_smoke_report_path.empty()) {
      std::cout << "fc2_logits_smoke_report=" << args.fc2_logits_smoke_report_path << "\n";
    }
    if (!args.int8_infer_report_path.empty()) {
      std::cout << "int8_infer_report=" << args.int8_infer_report_path << "\n";
    }
    return 0;
  } catch (const std::exception& exc) {
    std::cerr << "Runtime loader 失败: " << exc.what() << "\n";
    return 1;
  }
}
