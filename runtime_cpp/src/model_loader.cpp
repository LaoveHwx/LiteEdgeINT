#include "model_loader.hpp"

#include "int8_kernel.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <numeric>
#include <regex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

std::string read_text_file(const std::string& path) {
  std::ifstream input(path);
  if (!input) {
    throw std::runtime_error("Failed to open text file: " + path);
  }
  std::ostringstream buffer;
  buffer << input.rdbuf();
  return buffer.str();
}

std::vector<int8_t> read_binary_file(const std::string& path) {
  std::ifstream input(path, std::ios::binary);
  if (!input) {
    throw std::runtime_error("Failed to open binary file: " + path);
  }
  input.seekg(0, std::ios::end);
  const std::streamoff size = input.tellg();
  if (size < 0) {
    throw std::runtime_error("Failed to measure binary file: " + path);
  }
  input.seekg(0, std::ios::beg);

  std::vector<int8_t> data(static_cast<size_t>(size));
  if (!data.empty()) {
    input.read(reinterpret_cast<char*>(data.data()), size);
  }
  if (!input) {
    throw std::runtime_error("Failed to read binary file: " + path);
  }
  return data;
}

std::string escape_json(const std::string& value) {
  std::ostringstream escaped;
  for (char c : value) {
    switch (c) {
      case '\\':
        escaped << "\\\\";
        break;
      case '"':
        escaped << "\\\"";
        break;
      case '\n':
        escaped << "\\n";
        break;
      case '\r':
        escaped << "\\r";
        break;
      case '\t':
        escaped << "\\t";
        break;
      default:
        escaped << c;
        break;
    }
  }
  return escaped.str();
}

std::string get_string_field(const std::string& object, const std::string& key, const std::string& default_value = "") {
  const std::regex pattern("\"" + key + "\"\\s*:\\s*\"([^\"]*)\"");
  std::smatch match;
  if (std::regex_search(object, match, pattern)) {
    return match[1].str();
  }
  return default_value;
}

int64_t get_int_field(const std::string& object, const std::string& key, bool required = true, int64_t default_value = 0) {
  const std::regex pattern("\"" + key + "\"\\s*:\\s*(-?[0-9]+)");
  std::smatch match;
  if (std::regex_search(object, match, pattern)) {
    return std::stoll(match[1].str());
  }
  if (required) {
    throw std::runtime_error("Missing integer field: " + key);
  }
  return default_value;
}

double get_double_field(const std::string& object, const std::string& key, bool required = true, double default_value = 0.0) {
  const std::regex pattern("\"" + key + "\"\\s*:\\s*(-?[0-9]+(?:\\.[0-9]+)?(?:[eE][+-]?[0-9]+)?)");
  std::smatch match;
  if (std::regex_search(object, match, pattern)) {
    return std::stod(match[1].str());
  }
  if (required) {
    throw std::runtime_error("Missing numeric field: " + key);
  }
  return default_value;
}

std::vector<int64_t> get_shape_field(const std::string& object) {
  const std::regex pattern("\"shape\"\\s*:\\s*\\[([^\\]]*)\\]");
  std::smatch match;
  if (!std::regex_search(object, match, pattern)) {
    throw std::runtime_error("Missing shape field");
  }

  std::vector<int64_t> shape;
  std::stringstream stream(match[1].str());
  std::string token;
  while (std::getline(stream, token, ',')) {
    token.erase(std::remove_if(token.begin(), token.end(), [](unsigned char c) { return std::isspace(c); }), token.end());
    if (!token.empty()) {
      shape.push_back(std::stoll(token));
    }
  }
  if (shape.empty()) {
    throw std::runtime_error("Shape field is empty");
  }
  return shape;
}

size_t find_matching_bracket(const std::string& text, size_t start) {
  int depth = 0;
  bool in_string = false;
  bool escaped = false;
  for (size_t i = start; i < text.size(); ++i) {
    const char c = text[i];
    if (in_string) {
      if (escaped) {
        escaped = false;
      } else if (c == '\\') {
        escaped = true;
      } else if (c == '"') {
        in_string = false;
      }
      continue;
    }
    if (c == '"') {
      in_string = true;
    } else if (c == '[') {
      ++depth;
    } else if (c == ']') {
      --depth;
      if (depth == 0) {
        return i;
      }
    }
  }
  throw std::runtime_error("Could not find matching tensors array bracket");
}

std::vector<std::string> extract_tensor_objects(const std::string& json) {
  const size_t tensors_key = json.find("\"tensors\"");
  if (tensors_key == std::string::npos) {
    throw std::runtime_error("quant_params.json does not contain tensors list");
  }
  const size_t array_start = json.find('[', tensors_key);
  if (array_start == std::string::npos) {
    throw std::runtime_error("tensors field is not an array");
  }
  const size_t array_end = find_matching_bracket(json, array_start);

  std::vector<std::string> objects;
  bool in_string = false;
  bool escaped = false;
  int depth = 0;
  size_t object_start = std::string::npos;
  for (size_t i = array_start + 1; i < array_end; ++i) {
    const char c = json[i];
    if (in_string) {
      if (escaped) {
        escaped = false;
      } else if (c == '\\') {
        escaped = true;
      } else if (c == '"') {
        in_string = false;
      }
      continue;
    }
    if (c == '"') {
      in_string = true;
    } else if (c == '{') {
      if (depth == 0) {
        object_start = i;
      }
      ++depth;
    } else if (c == '}') {
      --depth;
      if (depth == 0 && object_start != std::string::npos) {
        objects.push_back(json.substr(object_start, i - object_start + 1));
        object_start = std::string::npos;
      }
    }
  }
  return objects;
}

int64_t shape_elements(const std::vector<int64_t>& shape) {
  return std::accumulate(shape.begin(), shape.end(), int64_t{1}, [](int64_t acc, int64_t value) { return acc * value; });
}

std::string shape_to_json(const std::vector<int64_t>& shape) {
  std::ostringstream output;
  output << "[";
  for (size_t i = 0; i < shape.size(); ++i) {
    if (i > 0) {
      output << ", ";
    }
    output << shape[i];
  }
  output << "]";
  return output.str();
}

std::string first_values_to_json(const std::vector<int8_t>& data, int sample_count) {
  const int count = std::min<int>(sample_count, static_cast<int>(data.size()));
  std::ostringstream output;
  output << "[";
  for (int i = 0; i < count; ++i) {
    if (i > 0) {
      output << ", ";
    }
    output << static_cast<int>(data[static_cast<size_t>(i)]);
  }
  output << "]";
  return output.str();
}

int64_t tensor_checksum(const std::vector<int8_t>& data) {
  int64_t checksum = 0;
  for (size_t i = 0; i < data.size(); ++i) {
    checksum += static_cast<int64_t>(i + 1) * static_cast<int>(data[i]);
  }
  return checksum;
}

int tensor_min(const std::vector<int8_t>& data) {
  if (data.empty()) {
    return 0;
  }
  return static_cast<int>(*std::min_element(data.begin(), data.end()));
}

int tensor_max(const std::vector<int8_t>& data) {
  if (data.empty()) {
    return 0;
  }
  return static_cast<int>(*std::max_element(data.begin(), data.end()));
}

int8_t synthetic_i8(int index, int salt) {
  return static_cast<int8_t>(((index * 17 + salt * 31) % 127) - 63);
}

std::vector<int8_t> make_synthetic_input(int size, int salt) {
  std::vector<int8_t> input(static_cast<size_t>(size));
  for (int i = 0; i < size; ++i) {
    input[static_cast<size_t>(i)] = synthetic_i8(i, salt);
  }
  return input;
}

const QuantTensorInfo& find_tensor(const QuantArtifacts& artifacts, const std::string& name) {
  for (const QuantTensorInfo& tensor : artifacts.tensors) {
    if (tensor.name == name) {
      return tensor;
    }
  }
  throw std::runtime_error("Missing tensor for kernel smoke: " + name);
}

const QuantTensorInfo* find_tensor_or_null(const QuantArtifacts& artifacts, const std::string& name) {
  for (const QuantTensorInfo& tensor : artifacts.tensors) {
    if (tensor.name == name) {
      return &tensor;
    }
  }
  return nullptr;
}

int64_t vector_checksum(const std::vector<int32_t>& values) {
  int64_t checksum = 0;
  for (size_t i = 0; i < values.size(); ++i) {
    checksum += static_cast<int64_t>(i + 1) * static_cast<int64_t>(values[i]);
  }
  return checksum;
}

int vector_min(const std::vector<int32_t>& values) {
  if (values.empty()) {
    return 0;
  }
  return *std::min_element(values.begin(), values.end());
}

int vector_max(const std::vector<int32_t>& values) {
  if (values.empty()) {
    return 0;
  }
  return *std::max_element(values.begin(), values.end());
}

std::string int8_values_to_json(const std::vector<int8_t>& values, int sample_count) {
  const int count = std::min<int>(sample_count, static_cast<int>(values.size()));
  std::ostringstream output;
  output << "[";
  for (int i = 0; i < count; ++i) {
    if (i > 0) {
      output << ", ";
    }
    output << static_cast<int>(values[static_cast<size_t>(i)]);
  }
  output << "]";
  return output.str();
}

std::string int32_values_to_json(const std::vector<int32_t>& values, int sample_count) {
  const int count = std::min<int>(sample_count, static_cast<int>(values.size()));
  std::ostringstream output;
  output << "[";
  for (int i = 0; i < count; ++i) {
    if (i > 0) {
      output << ", ";
    }
    output << values[static_cast<size_t>(i)];
  }
  output << "]";
  return output.str();
}

std::vector<int32_t> run_conv_single_point(const QuantTensorInfo& weight, const std::vector<int8_t>& input_patch) {
  if (weight.shape.size() != 4) {
    throw std::runtime_error("Conv weight must be 4D: " + weight.name);
  }
  const int oc = static_cast<int>(weight.shape[0]);
  const int ic = static_cast<int>(weight.shape[1]);
  const int kh = static_cast<int>(weight.shape[2]);
  const int kw = static_cast<int>(weight.shape[3]);
  const int kernel_size = ic * kh * kw;
  if (static_cast<int>(input_patch.size()) != kernel_size) {
    throw std::runtime_error("Bad conv synthetic input size for: " + weight.name);
  }

  std::vector<int32_t> outputs(static_cast<size_t>(oc), 0);
  for (int out_channel = 0; out_channel < oc; ++out_channel) {
    const int offset = out_channel * kernel_size;
    outputs[static_cast<size_t>(out_channel)] = int8_dot(
        input_patch.data(),
        weight.data.data() + offset,
        kernel_size);
  }
  return outputs;
}

std::vector<int32_t> run_gemm_single_batch(const QuantTensorInfo& weight, const std::vector<int8_t>& activation) {
  if (weight.shape.size() != 2) {
    throw std::runtime_error("Gemm weight must be 2D: " + weight.name);
  }
  const int rows = static_cast<int>(weight.shape[0]);
  const int cols = static_cast<int>(weight.shape[1]);
  if (static_cast<int>(activation.size()) != cols) {
    throw std::runtime_error("Bad GEMM synthetic activation size for: " + weight.name);
  }

  std::vector<int32_t> outputs(static_cast<size_t>(rows), 0);
  for (int row = 0; row < rows; ++row) {
    outputs[static_cast<size_t>(row)] = int8_dot(
        activation.data(),
        weight.data.data() + row * cols,
        cols);
  }
  return outputs;
}

std::vector<int32_t> run_conv2d_same_nchw(
    const QuantTensorInfo& weight,
    const std::vector<int8_t>& input,
    int batch,
    int input_channels,
    int input_height,
    int input_width) {
  if (weight.shape.size() != 4) {
    throw std::runtime_error("Conv weight must be 4D: " + weight.name);
  }
  const int output_channels = static_cast<int>(weight.shape[0]);
  const int weight_input_channels = static_cast<int>(weight.shape[1]);
  const int kernel_height = static_cast<int>(weight.shape[2]);
  const int kernel_width = static_cast<int>(weight.shape[3]);
  if (batch != 1) {
    throw std::runtime_error("Only batch=1 is supported by conv feature smoke");
  }
  if (weight_input_channels != input_channels || kernel_height != 3 || kernel_width != 3) {
    throw std::runtime_error("Unexpected conv feature smoke weight shape: " + weight.name);
  }
  if (static_cast<int>(input.size()) != batch * input_channels * input_height * input_width) {
    throw std::runtime_error("Unexpected conv feature smoke input size");
  }

  std::vector<int32_t> output(static_cast<size_t>(batch * output_channels * input_height * input_width), 0);
  const int padding = 1;
  for (int n = 0; n < batch; ++n) {
    for (int oc = 0; oc < output_channels; ++oc) {
      for (int oh = 0; oh < input_height; ++oh) {
        for (int ow = 0; ow < input_width; ++ow) {
          int32_t acc = 0;
          for (int ic = 0; ic < input_channels; ++ic) {
            for (int kh = 0; kh < kernel_height; ++kh) {
              const int ih = oh + kh - padding;
              if (ih < 0 || ih >= input_height) {
                continue;
              }
              for (int kw = 0; kw < kernel_width; ++kw) {
                const int iw = ow + kw - padding;
                if (iw < 0 || iw >= input_width) {
                  continue;
                }
                const size_t input_index = static_cast<size_t>(
                    ((n * input_channels + ic) * input_height + ih) * input_width + iw);
                const size_t weight_index = static_cast<size_t>(
                    ((oc * input_channels + ic) * kernel_height + kh) * kernel_width + kw);
                acc += static_cast<int32_t>(input[input_index]) * static_cast<int32_t>(weight.data[weight_index]);
              }
            }
          }
          const size_t output_index = static_cast<size_t>(
              ((n * output_channels + oc) * input_height + oh) * input_width + ow);
          output[output_index] = acc;
        }
      }
    }
  }
  return output;
}

std::vector<int32_t> relu_int32(const std::vector<int32_t>& input) {
  std::vector<int32_t> output(input.size(), 0);
  for (size_t i = 0; i < input.size(); ++i) {
    output[i] = std::max<int32_t>(0, input[i]);
  }
  return output;
}

std::vector<int8_t> requantize_relu_to_i8(const std::vector<int32_t>& input, int divisor) {
  if (divisor <= 0) {
    throw std::runtime_error("requant divisor must be positive");
  }

  std::vector<int8_t> output(input.size(), 0);
  for (size_t i = 0; i < input.size(); ++i) {
    int32_t value = std::max<int32_t>(0, input[i]) / divisor;
    value = std::max<int32_t>(0, std::min<int32_t>(127, value));
    output[i] = static_cast<int8_t>(value);
  }
  return output;
}

std::vector<int8_t> maxpool2d_2x2_stride2_nchw_i8(
    const std::vector<int8_t>& input,
    int batch,
    int channels,
    int input_height,
    int input_width) {
  if (batch != 1) {
    throw std::runtime_error("Only batch=1 is supported by pool smoke");
  }
  if (input_height % 2 != 0 || input_width % 2 != 0) {
    throw std::runtime_error("Pool smoke expects even spatial dimensions");
  }
  if (static_cast<int>(input.size()) != batch * channels * input_height * input_width) {
    throw std::runtime_error("Unexpected pool smoke input size");
  }

  const int output_height = input_height / 2;
  const int output_width = input_width / 2;
  std::vector<int8_t> output(static_cast<size_t>(batch * channels * output_height * output_width), 0);
  for (int n = 0; n < batch; ++n) {
    for (int c = 0; c < channels; ++c) {
      for (int oh = 0; oh < output_height; ++oh) {
        for (int ow = 0; ow < output_width; ++ow) {
          int8_t max_value = input[static_cast<size_t>(((n * channels + c) * input_height + oh * 2) * input_width + ow * 2)];
          for (int kh = 0; kh < 2; ++kh) {
            for (int kw = 0; kw < 2; ++kw) {
              const size_t input_index = static_cast<size_t>(
                  ((n * channels + c) * input_height + oh * 2 + kh) * input_width + ow * 2 + kw);
              max_value = std::max<int8_t>(max_value, input[input_index]);
            }
          }
          const size_t output_index = static_cast<size_t>(
              ((n * channels + c) * output_height + oh) * output_width + ow);
          output[output_index] = max_value;
        }
      }
    }
  }
  return output;
}

void write_operation_report(
    std::ofstream& report,
    const std::string& op_name,
    const std::string& op_type,
    const QuantTensorInfo& weight,
    const std::vector<int8_t>& synthetic_input,
    int input_salt,
    const std::vector<int32_t>& outputs,
    int output_sample_count,
    bool trailing_comma) {
  report << "    {\n";
  report << "      \"name\": \"" << escape_json(op_name) << "\",\n";
  report << "      \"op_type\": \"" << escape_json(op_type) << "\",\n";
  report << "      \"weight_tensor\": \"" << escape_json(weight.name) << "\",\n";
  report << "      \"weight_shape\": " << shape_to_json(weight.shape) << ",\n";
  report << "      \"input_salt\": " << input_salt << ",\n";
  report << "      \"input_size\": " << synthetic_input.size() << ",\n";
  report << "      \"input_first_values\": " << int8_values_to_json(synthetic_input, output_sample_count) << ",\n";
  report << "      \"output_count\": " << outputs.size() << ",\n";
  report << "      \"first_outputs\": " << int32_values_to_json(outputs, output_sample_count) << ",\n";
  report << "      \"output_min\": " << vector_min(outputs) << ",\n";
  report << "      \"output_max\": " << vector_max(outputs) << ",\n";
  report << "      \"output_checksum\": " << vector_checksum(outputs) << "\n";
  report << "    }" << (trailing_comma ? ",\n" : "\n");
}

struct ExecutionPlanStep {
  int order;
  std::string layer_id;
  std::string op_type;
  std::vector<int64_t> input_shape;
  std::vector<int64_t> output_shape;
  std::string weight_tensor;
  std::string weight_status;
  std::string kernel_status;
  std::string full_layer_status;
  std::string note;
};

struct ShapeLayoutStep {
  int order;
  std::string layer_id;
  std::string op_type;
  std::vector<int64_t> input_shape;
  std::vector<int64_t> output_shape;
  std::string input_layout;
  std::string output_layout;
  std::string weight_tensor;
  std::string shape_status;
  std::string layout_status;
  std::string runtime_status;
  std::string note;
};

struct FeatureBuffer {
  std::string id;
  std::string producer;
  std::vector<int64_t> shape;
  std::string layout;
  std::string dtype;
  std::string allocation_kind;
  int64_t bytes;
  std::string note;
};

struct FeatureDryRunStep {
  int order;
  std::string layer_id;
  std::string op_type;
  std::string input_buffer;
  std::string output_buffer;
  std::string weight_tensor;
  std::string execution_mode;
  std::string numeric_status;
  int64_t scratch_bytes;
  std::string note;
};

void require_plan_weight(const QuantArtifacts& artifacts, const std::string& name) {
  if (find_tensor_or_null(artifacts, name) == nullptr) {
    throw std::runtime_error("Execution plan requires missing tensor: " + name);
  }
}

void require_tensor_shape(const QuantArtifacts& artifacts, const std::string& name, const std::vector<int64_t>& expected_shape) {
  const QuantTensorInfo* tensor = find_tensor_or_null(artifacts, name);
  if (tensor == nullptr) {
    throw std::runtime_error("Shape layout report requires missing tensor: " + name);
  }
  if (tensor->shape != expected_shape) {
    throw std::runtime_error("Unexpected tensor shape for: " + name);
  }
}

int64_t concrete_shape_elements(const std::vector<int64_t>& shape) {
  if (shape.empty()) {
    return 0;
  }
  int64_t elements = 1;
  for (const int64_t dim : shape) {
    if (dim <= 0) {
      throw std::runtime_error("Dry-run shapes must be concrete positive dimensions");
    }
    elements *= dim;
  }
  return elements;
}

int64_t dtype_size_bytes(const std::string& dtype) {
  if (dtype.find("int8") != std::string::npos) {
    return 1;
  }
  if (dtype.find("int32") != std::string::npos) {
    return 4;
  }
  throw std::runtime_error("Unsupported dry-run dtype: " + dtype);
}

void write_feature_buffer(std::ofstream& report, const FeatureBuffer& buffer, bool trailing_comma) {
  report << "    {\n";
  report << "      \"id\": \"" << escape_json(buffer.id) << "\",\n";
  report << "      \"producer\": \"" << escape_json(buffer.producer) << "\",\n";
  report << "      \"shape\": " << shape_to_json(buffer.shape) << ",\n";
  report << "      \"layout\": \"" << escape_json(buffer.layout) << "\",\n";
  report << "      \"dtype\": \"" << escape_json(buffer.dtype) << "\",\n";
  report << "      \"allocation_kind\": \"" << escape_json(buffer.allocation_kind) << "\",\n";
  report << "      \"elements\": " << concrete_shape_elements(buffer.shape) << ",\n";
  report << "      \"bytes\": " << buffer.bytes << ",\n";
  report << "      \"note\": \"" << escape_json(buffer.note) << "\"\n";
  report << "    }" << (trailing_comma ? ",\n" : "\n");
}

void write_feature_dry_run_step(std::ofstream& report, const FeatureDryRunStep& step, bool trailing_comma) {
  report << "    {\n";
  report << "      \"order\": " << step.order << ",\n";
  report << "      \"layer_id\": \"" << escape_json(step.layer_id) << "\",\n";
  report << "      \"op_type\": \"" << escape_json(step.op_type) << "\",\n";
  if (step.input_buffer.empty()) {
    report << "      \"input_buffer\": null,\n";
  } else {
    report << "      \"input_buffer\": \"" << escape_json(step.input_buffer) << "\",\n";
  }
  report << "      \"output_buffer\": \"" << escape_json(step.output_buffer) << "\",\n";
  if (step.weight_tensor.empty()) {
    report << "      \"weight_tensor\": null,\n";
  } else {
    report << "      \"weight_tensor\": \"" << escape_json(step.weight_tensor) << "\",\n";
  }
  report << "      \"execution_mode\": \"" << escape_json(step.execution_mode) << "\",\n";
  report << "      \"numeric_status\": \"" << escape_json(step.numeric_status) << "\",\n";
  report << "      \"scratch_bytes\": " << step.scratch_bytes << ",\n";
  report << "      \"note\": \"" << escape_json(step.note) << "\"\n";
  report << "    }" << (trailing_comma ? ",\n" : "\n");
}

void write_execution_plan_step(std::ofstream& report, const QuantArtifacts& artifacts, const ExecutionPlanStep& step, bool trailing_comma) {
  const bool has_weight = !step.weight_tensor.empty();
  const QuantTensorInfo* tensor = has_weight ? find_tensor_or_null(artifacts, step.weight_tensor) : nullptr;
  if (has_weight && tensor == nullptr) {
    throw std::runtime_error("Execution plan step references missing tensor: " + step.weight_tensor);
  }

  report << "    {\n";
  report << "      \"order\": " << step.order << ",\n";
  report << "      \"layer_id\": \"" << escape_json(step.layer_id) << "\",\n";
  report << "      \"op_type\": \"" << escape_json(step.op_type) << "\",\n";
  report << "      \"input_shape\": " << shape_to_json(step.input_shape) << ",\n";
  report << "      \"output_shape\": " << shape_to_json(step.output_shape) << ",\n";
  if (has_weight) {
    report << "      \"weight_tensor\": \"" << escape_json(step.weight_tensor) << "\",\n";
    report << "      \"weight_shape\": " << shape_to_json(tensor->shape) << ",\n";
    report << "      \"weight_offset_bytes\": " << tensor->offset_bytes << ",\n";
    report << "      \"weight_size_bytes\": " << tensor->size_bytes << ",\n";
  } else {
    report << "      \"weight_tensor\": null,\n";
    report << "      \"weight_shape\": null,\n";
    report << "      \"weight_offset_bytes\": null,\n";
    report << "      \"weight_size_bytes\": null,\n";
  }
  report << "      \"weight_status\": \"" << escape_json(step.weight_status) << "\",\n";
  report << "      \"kernel_status\": \"" << escape_json(step.kernel_status) << "\",\n";
  report << "      \"full_layer_status\": \"" << escape_json(step.full_layer_status) << "\",\n";
  report << "      \"note\": \"" << escape_json(step.note) << "\"\n";
  report << "    }" << (trailing_comma ? ",\n" : "\n");
}

void write_shape_layout_step(std::ofstream& report, const QuantArtifacts& artifacts, const ShapeLayoutStep& step, bool trailing_comma) {
  const bool has_weight = !step.weight_tensor.empty();
  const QuantTensorInfo* tensor = has_weight ? find_tensor_or_null(artifacts, step.weight_tensor) : nullptr;
  if (has_weight && tensor == nullptr) {
    throw std::runtime_error("Shape layout step references missing tensor: " + step.weight_tensor);
  }

  report << "    {\n";
  report << "      \"order\": " << step.order << ",\n";
  report << "      \"layer_id\": \"" << escape_json(step.layer_id) << "\",\n";
  report << "      \"op_type\": \"" << escape_json(step.op_type) << "\",\n";
  report << "      \"input_shape\": " << shape_to_json(step.input_shape) << ",\n";
  report << "      \"output_shape\": " << shape_to_json(step.output_shape) << ",\n";
  report << "      \"input_layout\": \"" << escape_json(step.input_layout) << "\",\n";
  report << "      \"output_layout\": \"" << escape_json(step.output_layout) << "\",\n";
  if (has_weight) {
    report << "      \"weight_tensor\": \"" << escape_json(step.weight_tensor) << "\",\n";
    report << "      \"weight_shape\": " << shape_to_json(tensor->shape) << ",\n";
  } else {
    report << "      \"weight_tensor\": null,\n";
    report << "      \"weight_shape\": null,\n";
  }
  report << "      \"shape_status\": \"" << escape_json(step.shape_status) << "\",\n";
  report << "      \"layout_status\": \"" << escape_json(step.layout_status) << "\",\n";
  report << "      \"runtime_status\": \"" << escape_json(step.runtime_status) << "\",\n";
  report << "      \"note\": \"" << escape_json(step.note) << "\"\n";
  report << "    }" << (trailing_comma ? ",\n" : "\n");
}

}  // namespace

int64_t QuantTensorInfo::elements() const {
  if (shape.empty()) {
    return 0;
  }
  return shape_elements(shape);
}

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

QuantArtifacts load_quant_artifacts(const std::string& params_path, const std::string& weights_path) {
  const std::string json = read_text_file(params_path);

  QuantArtifacts artifacts;
  artifacts.schema_version = get_string_field(json, "schema_version");
  artifacts.tool_name = get_string_field(json, "tool_name");
  artifacts.tool_version = get_string_field(json, "tool_version");
  artifacts.byte_order = get_string_field(json, "byte_order");
  artifacts.weight_file = get_string_field(json, "weight_file");
  artifacts.model = get_string_field(json, "model");
  artifacts.weight_buffer = read_binary_file(weights_path);

  const std::vector<std::string> tensor_objects = extract_tensor_objects(json);
  artifacts.tensors.reserve(tensor_objects.size());
  for (const std::string& object : tensor_objects) {
    QuantTensorInfo tensor;
    tensor.name = get_string_field(object, "name");
    tensor.source_node = get_string_field(object, "source_node");
    tensor.role = get_string_field(object, "role");
    tensor.data_type = get_string_field(object, "data_type", "int8");
    tensor.shape = get_shape_field(object);
    tensor.scale = get_double_field(object, "scale", false, 0.0);
    tensor.zero_point = static_cast<int>(get_int_field(object, "zero_point", false, 0));
    tensor.quantization = get_string_field(object, "quantization");
    tensor.offset_bytes = get_int_field(object, "offset_bytes");
    tensor.size_bytes = get_int_field(object, "size_bytes");

    const int64_t end = tensor.offset_bytes + tensor.size_bytes;
    if (tensor.offset_bytes < 0 || tensor.size_bytes <= 0 || end < tensor.offset_bytes) {
      throw std::runtime_error("Bad offset/size for tensor: " + tensor.name);
    }
    if (end > static_cast<int64_t>(artifacts.weight_buffer.size())) {
      throw std::runtime_error("Tensor range exceeds int8_weight.bin: " + tensor.name);
    }
    tensor.data.assign(
        artifacts.weight_buffer.begin() + tensor.offset_bytes,
        artifacts.weight_buffer.begin() + end);
    artifacts.tensors.push_back(std::move(tensor));
  }

  return artifacts;
}

void validate_quant_artifacts(const QuantArtifacts& artifacts, int expected_tensor_count, int64_t expected_weight_size) {
  if (expected_tensor_count >= 0 && static_cast<int>(artifacts.tensors.size()) != expected_tensor_count) {
    throw std::runtime_error("Unexpected tensor count");
  }
  if (expected_weight_size >= 0 && static_cast<int64_t>(artifacts.weight_buffer.size()) != expected_weight_size) {
    throw std::runtime_error("Unexpected int8_weight.bin size");
  }

  std::vector<QuantTensorInfo> sorted = artifacts.tensors;
  std::sort(sorted.begin(), sorted.end(), [](const QuantTensorInfo& a, const QuantTensorInfo& b) {
    return a.offset_bytes < b.offset_bytes;
  });

  int64_t cursor = 0;
  for (const QuantTensorInfo& tensor : sorted) {
    if (tensor.offset_bytes < cursor) {
      throw std::runtime_error("Tensor byte ranges overlap: " + tensor.name);
    }
    if (tensor.offset_bytes != cursor) {
      throw std::runtime_error("Unexpected gap in int8_weight.bin before tensor: " + tensor.name);
    }
    if (tensor.elements() != tensor.size_bytes) {
      throw std::runtime_error("Tensor shape does not match int8 byte size: " + tensor.name);
    }
    cursor = tensor.offset_bytes + tensor.size_bytes;
  }
  if (cursor != static_cast<int64_t>(artifacts.weight_buffer.size())) {
    throw std::runtime_error("Declared tensor bytes do not match int8_weight.bin size");
  }
}

void write_runtime_loader_report(const std::string& path, const QuantArtifacts& artifacts) {
  std::ofstream report(path);
  if (!report) {
    throw std::runtime_error("Failed to write runtime loader report: " + path);
  }

  report << "{\n";
  report << "  \"report_language\": \"zh-CN\",\n";
  report << "  \"stage\": \"10-A-runtime-loader-read-only\",\n";
  report << "  \"status\": \"success\",\n";
  report << "  \"schema_version\": \"" << escape_json(artifacts.schema_version) << "\",\n";
  report << "  \"tool_name\": \"" << escape_json(artifacts.tool_name) << "\",\n";
  report << "  \"tool_version\": \"" << escape_json(artifacts.tool_version) << "\",\n";
  report << "  \"weight_file\": \"" << escape_json(artifacts.weight_file) << "\",\n";
  report << "  \"weight_size_bytes\": " << artifacts.weight_buffer.size() << ",\n";
  report << "  \"tensor_count\": " << artifacts.tensors.size() << ",\n";
  report << "  \"note\": \"本报告只证明 C++ Runtime loader 能只读加载和校验权重契约，不执行推理。\",\n";
  report << "  \"tensors\": [\n";
  for (size_t i = 0; i < artifacts.tensors.size(); ++i) {
    const QuantTensorInfo& tensor = artifacts.tensors[i];
    report << "    {\n";
    report << "      \"name\": \"" << escape_json(tensor.name) << "\",\n";
    report << "      \"source_node\": \"" << escape_json(tensor.source_node) << "\",\n";
    report << "      \"role\": \"" << escape_json(tensor.role) << "\",\n";
    report << "      \"data_type\": \"" << escape_json(tensor.data_type) << "\",\n";
    report << "      \"shape\": " << shape_to_json(tensor.shape) << ",\n";
    report << "      \"scale\": " << tensor.scale << ",\n";
    report << "      \"zero_point\": " << tensor.zero_point << ",\n";
    report << "      \"quantization\": \"" << escape_json(tensor.quantization) << "\",\n";
    report << "      \"offset_bytes\": " << tensor.offset_bytes << ",\n";
    report << "      \"size_bytes\": " << tensor.size_bytes << ",\n";
    report << "      \"elements\": " << tensor.elements() << "\n";
    report << "    }" << (i + 1 == artifacts.tensors.size() ? "\n" : ",\n");
  }
  report << "  ]\n";
  report << "}\n";
}

void write_weight_slice_smoke_report(const std::string& path, const QuantArtifacts& artifacts, int sample_count) {
  if (sample_count <= 0) {
    throw std::runtime_error("sample_count must be positive");
  }

  std::ofstream report(path);
  if (!report) {
    throw std::runtime_error("Failed to write weight slice smoke report: " + path);
  }

  int64_t combined_checksum = 0;
  for (const QuantTensorInfo& tensor : artifacts.tensors) {
    combined_checksum += tensor_checksum(tensor.data);
  }

  report << "{\n";
  report << "  \"report_language\": \"zh-CN\",\n";
  report << "  \"stage\": \"10-C-runtime-weight-slice-smoke\",\n";
  report << "  \"status\": \"success\",\n";
  report << "  \"weight_size_bytes\": " << artifacts.weight_buffer.size() << ",\n";
  report << "  \"tensor_count\": " << artifacts.tensors.size() << ",\n";
  report << "  \"sample_count\": " << sample_count << ",\n";
  report << "  \"combined_checksum\": " << combined_checksum << ",\n";
  report << "  \"note\": \"本报告只证明 C++ Runtime 能按 offset/size 切片读取 int8 权重内容，不执行推理。\",\n";
  report << "  \"tensors\": [\n";
  for (size_t i = 0; i < artifacts.tensors.size(); ++i) {
    const QuantTensorInfo& tensor = artifacts.tensors[i];
    report << "    {\n";
    report << "      \"name\": \"" << escape_json(tensor.name) << "\",\n";
    report << "      \"offset_bytes\": " << tensor.offset_bytes << ",\n";
    report << "      \"size_bytes\": " << tensor.size_bytes << ",\n";
    report << "      \"shape\": " << shape_to_json(tensor.shape) << ",\n";
    report << "      \"first_values\": " << first_values_to_json(tensor.data, sample_count) << ",\n";
    report << "      \"min\": " << tensor_min(tensor.data) << ",\n";
    report << "      \"max\": " << tensor_max(tensor.data) << ",\n";
    report << "      \"checksum\": " << tensor_checksum(tensor.data) << "\n";
    report << "    }" << (i + 1 == artifacts.tensors.size() ? "\n" : ",\n");
  }
  report << "  ]\n";
  report << "}\n";
}

void write_kernel_smoke_report(const std::string& path, const QuantArtifacts& artifacts, int output_sample_count) {
  if (output_sample_count <= 0) {
    throw std::runtime_error("output_sample_count must be positive");
  }

  const QuantTensorInfo& conv1 = find_tensor(artifacts, "onnx::Conv_30");
  const QuantTensorInfo& conv2 = find_tensor(artifacts, "onnx::Conv_33");
  const QuantTensorInfo& fc1 = find_tensor(artifacts, "classifier.1.weight");
  const QuantTensorInfo& fc2 = find_tensor(artifacts, "classifier.3.weight");

  const std::vector<int8_t> conv1_input = make_synthetic_input(static_cast<int>(conv1.shape[1] * conv1.shape[2] * conv1.shape[3]), 11);
  const std::vector<int8_t> conv2_input = make_synthetic_input(static_cast<int>(conv2.shape[1] * conv2.shape[2] * conv2.shape[3]), 13);
  const std::vector<int8_t> fc1_input = make_synthetic_input(static_cast<int>(fc1.shape[1]), 17);
  const std::vector<int8_t> fc2_input = make_synthetic_input(static_cast<int>(fc2.shape[1]), 19);

  const std::vector<int32_t> conv1_outputs = run_conv_single_point(conv1, conv1_input);
  const std::vector<int32_t> conv2_outputs = run_conv_single_point(conv2, conv2_input);
  const std::vector<int32_t> fc1_outputs = run_gemm_single_batch(fc1, fc1_input);
  const std::vector<int32_t> fc2_outputs = run_gemm_single_batch(fc2, fc2_input);

  std::ofstream report(path);
  if (!report) {
    throw std::runtime_error("Failed to write kernel smoke report: " + path);
  }

  const int64_t combined_checksum =
      vector_checksum(conv1_outputs) +
      vector_checksum(conv2_outputs) +
      vector_checksum(fc1_outputs) +
      vector_checksum(fc2_outputs);

  report << "{\n";
  report << "  \"report_language\": \"zh-CN\",\n";
  report << "  \"stage\": \"10-EF-runtime-kernel-and-layer-smoke\",\n";
  report << "  \"status\": \"success\",\n";
  report << "  \"input_generation\": \"value=((index*17 + salt*31) % 127) - 63\",\n";
  report << "  \"operation_count\": 4,\n";
  report << "  \"combined_output_checksum\": " << combined_checksum << ",\n";
  report << "  \"note\": \"本报告使用真实 int8 权重切片和合成输入运行 Conv/Gemm 单点或单 batch smoke，不代表完整模型推理。\",\n";
  report << "  \"operations\": [\n";
  write_operation_report(report, "conv1_single_point_all_output_channels", "conv2d_single_point", conv1, conv1_input, 11, conv1_outputs, output_sample_count, true);
  write_operation_report(report, "conv2_single_point_all_output_channels", "conv2d_single_point", conv2, conv2_input, 13, conv2_outputs, output_sample_count, true);
  write_operation_report(report, "fc1_single_batch_all_rows", "gemm_single_batch", fc1, fc1_input, 17, fc1_outputs, output_sample_count, true);
  write_operation_report(report, "fc2_single_batch_all_rows", "gemm_single_batch", fc2, fc2_input, 19, fc2_outputs, output_sample_count, false);
  report << "  ]\n";
  report << "}\n";
}

void write_execution_plan_report(const std::string& path, const QuantArtifacts& artifacts) {
  require_plan_weight(artifacts, "onnx::Conv_30");
  require_plan_weight(artifacts, "onnx::Conv_33");
  require_plan_weight(artifacts, "classifier.1.weight");
  require_plan_weight(artifacts, "classifier.3.weight");

  const std::vector<ExecutionPlanStep> steps = {
      {1, "input", "input", {-1, 3, 32, 32}, {-1, 3, 32, 32}, "", "not_required", "not_required", "ready_shape_only", "输入 shape 已知，但当前 10-G 不读取真实样本、不执行推理。"},
      {2, "features.0", "conv2d", {-1, 3, 32, 32}, {-1, 16, 32, 32}, "onnx::Conv_30", "int8_weight_ready", "single_point_kernel_smoke_ready", "pending_full_feature_map_and_activation_scale", "已有真实 INT8 权重和单点 kernel smoke；完整层执行仍缺输入/输出 activation scale 和完整 feature map 校验。"},
      {3, "features.1", "batchnorm2d", {-1, 16, 32, 32}, {-1, 16, 32, 32}, "", "bn_params_not_in_m2a_contract", "pending", "pending_bn_fusion_or_runtime_bn", "TinyCNN 训练结构包含 BN；当前 M2-A 只导出 4 个权重 tensor，完整推理前需要确认 BN 已融合或补齐 BN Runtime。"},
      {4, "features.2", "relu", {-1, 16, 32, 32}, {-1, 16, 32, 32}, "", "not_required", "pending", "pending_activation_quantization", "ReLU 本身无权重，但完整 INT8 执行需要 activation scale 边界。"},
      {5, "features.3", "maxpool2d", {-1, 16, 32, 32}, {-1, 16, 16, 16}, "", "not_required", "pending", "pending_feature_map_runtime", "MaxPool 无权重，后续需要接真实/合成 feature map 的整层执行。"},
      {6, "features.4", "conv2d", {-1, 16, 16, 16}, {-1, 32, 16, 16}, "onnx::Conv_33", "int8_weight_ready", "single_point_kernel_smoke_ready", "pending_full_feature_map_and_activation_scale", "已有真实 INT8 权重和单点 kernel smoke；完整层执行仍缺 activation scale 和整层卷积路径。"},
      {7, "features.5", "batchnorm2d", {-1, 32, 16, 16}, {-1, 32, 16, 16}, "", "bn_params_not_in_m2a_contract", "pending", "pending_bn_fusion_or_runtime_bn", "第二个 BN 也需要通过 BN fusion 或 Runtime BN 路径明确处理。"},
      {8, "features.6", "relu", {-1, 32, 16, 16}, {-1, 32, 16, 16}, "", "not_required", "pending", "pending_activation_quantization", "ReLU 无权重，仍等待 activation scale 与 feature map 契约。"},
      {9, "features.7", "maxpool2d", {-1, 32, 16, 16}, {-1, 32, 8, 8}, "", "not_required", "pending", "pending_feature_map_runtime", "第二个 MaxPool 需要在整网执行前接入。"},
      {10, "classifier.0", "flatten", {-1, 32, 8, 8}, {-1, 2048}, "", "not_required", "pending", "pending_tensor_view_contract", "Flatten 无权重，后续需要确认 Runtime 内存 layout 与 ONNX/PyTorch 一致。"},
      {11, "classifier.1", "gemm", {-1, 2048}, {-1, 64}, "classifier.1.weight", "int8_weight_ready", "single_batch_kernel_smoke_ready", "pending_activation_scale_and_bias", "已有真实 INT8 权重和单 batch GEMM smoke；完整层执行仍缺 activation scale 与 bias 量化。"},
      {12, "classifier.2", "relu", {-1, 64}, {-1, 64}, "", "not_required", "pending", "pending_activation_quantization", "分类器 ReLU 等待 activation scale 边界。"},
      {13, "classifier.3", "gemm", {-1, 64}, {-1, 10}, "classifier.3.weight", "int8_weight_ready", "single_batch_kernel_smoke_ready", "pending_activation_scale_and_bias", "已有真实 INT8 权重和单 batch GEMM smoke；完整输出仍缺 activation scale 与 bias 量化。"},
      {14, "logits", "output", {-1, 10}, {-1, 10}, "", "not_required", "not_required", "pending_dequant_or_postprocess_contract", "输出 logits 的 dequant、精度对齐和后处理尚未验证。"},
  };

  std::ofstream report(path);
  if (!report) {
    throw std::runtime_error("Failed to write execution plan report: " + path);
  }

  report << "{\n";
  report << "  \"report_language\": \"zh-CN\",\n";
  report << "  \"stage\": \"10-G-runtime-execution-plan-skeleton\",\n";
  report << "  \"status\": \"success\",\n";
  report << "  \"model_name\": \"TinyCNN\",\n";
  report << "  \"plan_name\": \"tinycnn_m2a_runtime_plan_skeleton\",\n";
  report << "  \"full_inference_ready\": false,\n";
  report << "  \"execution_step_count\": " << steps.size() << ",\n";
  report << "  \"required_int8_weight_count\": 4,\n";
  report << "  \"available_int8_weight_count\": " << artifacts.tensors.size() << ",\n";
  report << "  \"weight_size_bytes\": " << artifacts.weight_buffer.size() << ",\n";
  report << "  \"checks\": {\n";
  report << "    \"all_required_int8_weights_present\": true,\n";
  report << "    \"kernel_smoke_ready_for_weighted_layers\": true,\n";
  report << "    \"activation_quantization_ready\": false,\n";
  report << "    \"bias_quantization_ready\": false,\n";
  report << "    \"bn_handling_ready\": false,\n";
  report << "    \"full_feature_map_execution_ready\": false,\n";
  report << "    \"full_inference_ready\": false\n";
  report << "  },\n";
  report << "  \"required_int8_weights\": [\n";
  report << "    \"onnx::Conv_30\",\n";
  report << "    \"onnx::Conv_33\",\n";
  report << "    \"classifier.1.weight\",\n";
  report << "    \"classifier.3.weight\"\n";
  report << "  ],\n";
  report << "  \"blocking_items\": [\n";
  report << "    \"缺少 activation calibration 与输入/输出 scale 契约。\",\n";
  report << "    \"缺少 bias 量化或 bias 处理契约。\",\n";
  report << "    \"TinyCNN 的 BN 需要确认已融合，或补齐 Runtime BN 处理。\",\n";
  report << "    \"尚未执行完整 feature map Conv/Pool/Flatten/Gemm 流水。\",\n";
  report << "    \"尚未做 FP32/ONNX Runtime 与 INT8 Runtime 的输出正确性对齐。\"\n";
  report << "  ],\n";
  report << "  \"note\": \"本报告只建立 Runtime 执行计划 skeleton：层顺序、权重映射和当前阻塞项。它不执行完整模型推理，也不代表性能结论。\",\n";
  report << "  \"steps\": [\n";
  for (size_t i = 0; i < steps.size(); ++i) {
    write_execution_plan_step(report, artifacts, steps[i], i + 1 != steps.size());
  }
  report << "  ]\n";
  report << "}\n";
}

void write_shape_layout_report(const std::string& path, const QuantArtifacts& artifacts) {
  require_tensor_shape(artifacts, "onnx::Conv_30", {16, 3, 3, 3});
  require_tensor_shape(artifacts, "onnx::Conv_33", {32, 16, 3, 3});
  require_tensor_shape(artifacts, "classifier.1.weight", {64, 2048});
  require_tensor_shape(artifacts, "classifier.3.weight", {10, 64});

  const std::vector<ShapeLayoutStep> steps = {
      {1, "input", "input", {-1, 3, 32, 32}, {-1, 3, 32, 32}, "NCHW", "NCHW", "", "ready", "ready", "shape_only", "输入张量约定为 NCHW contiguous，当前不读取真实样本。"},
      {2, "features.0", "conv2d", {-1, 3, 32, 32}, {-1, 16, 32, 32}, "NCHW", "NCHW", "onnx::Conv_30", "ready", "ready", "pending_full_feature_map", "Conv1 使用 3x3 stride=1 padding=1，输出空间尺寸保持 32x32。"},
      {3, "features.1", "batchnorm2d", {-1, 16, 32, 32}, {-1, 16, 32, 32}, "NCHW", "NCHW", "", "ready", "ready", "pending_bn_contract", "BN 不改变 shape/layout，但需要后续确认融合或 Runtime BN 处理。"},
      {4, "features.2", "relu", {-1, 16, 32, 32}, {-1, 16, 32, 32}, "NCHW", "NCHW", "", "ready", "ready", "pending_activation_contract", "ReLU 不改变 shape/layout，仍等待 activation scale 契约。"},
      {5, "features.3", "maxpool2d", {-1, 16, 32, 32}, {-1, 16, 16, 16}, "NCHW", "NCHW", "", "ready", "ready", "pending_pool_runtime", "MaxPool kernel=2 stride=2，将空间尺寸从 32x32 降到 16x16。"},
      {6, "features.4", "conv2d", {-1, 16, 16, 16}, {-1, 32, 16, 16}, "NCHW", "NCHW", "onnx::Conv_33", "ready", "ready", "pending_full_feature_map", "Conv2 使用 3x3 stride=1 padding=1，输出通道为 32，空间尺寸保持 16x16。"},
      {7, "features.5", "batchnorm2d", {-1, 32, 16, 16}, {-1, 32, 16, 16}, "NCHW", "NCHW", "", "ready", "ready", "pending_bn_contract", "第二个 BN 不改变 shape/layout，但仍需确认融合或 Runtime BN 处理。"},
      {8, "features.6", "relu", {-1, 32, 16, 16}, {-1, 32, 16, 16}, "NCHW", "NCHW", "", "ready", "ready", "pending_activation_contract", "第二个 ReLU 不改变 shape/layout。"},
      {9, "features.7", "maxpool2d", {-1, 32, 16, 16}, {-1, 32, 8, 8}, "NCHW", "NCHW", "", "ready", "ready", "pending_pool_runtime", "第二个 MaxPool 将空间尺寸从 16x16 降到 8x8。"},
      {10, "classifier.0", "flatten", {-1, 32, 8, 8}, {-1, 2048}, "NCHW", "NC", "", "ready", "ready_contiguous_flatten", "pending_tensor_view_contract", "Flatten 契约为 32*8*8=2048，要求输入 feature map 是 NCHW contiguous。"},
      {11, "classifier.1", "gemm", {-1, 2048}, {-1, 64}, "NC", "NC", "classifier.1.weight", "ready", "ready", "pending_activation_scale_and_bias", "FC1 权重 shape 为 [64,2048]，输入维度与 flatten 输出一致。"},
      {12, "classifier.2", "relu", {-1, 64}, {-1, 64}, "NC", "NC", "", "ready", "ready", "pending_activation_contract", "分类器 ReLU 不改变 shape/layout。"},
      {13, "classifier.3", "gemm", {-1, 64}, {-1, 10}, "NC", "NC", "classifier.3.weight", "ready", "ready", "pending_activation_scale_and_bias", "FC2 权重 shape 为 [10,64]，输出 logits 维度为 10。"},
      {14, "logits", "output", {-1, 10}, {-1, 10}, "NC", "NC", "", "ready", "ready", "pending_output_contract", "输出 shape 已明确，后续需要做 dequant 和 FP32/ORT 对齐。"},
  };

  std::ofstream report(path);
  if (!report) {
    throw std::runtime_error("Failed to write shape layout report: " + path);
  }

  report << "{\n";
  report << "  \"report_language\": \"zh-CN\",\n";
  report << "  \"stage\": \"10-H-runtime-shape-layout-skeleton\",\n";
  report << "  \"status\": \"success\",\n";
  report << "  \"model_name\": \"TinyCNN\",\n";
  report << "  \"shape_layout_name\": \"tinycnn_nchw_shape_layout_skeleton\",\n";
  report << "  \"full_inference_ready\": false,\n";
  report << "  \"feature_map_execution_ready\": false,\n";
  report << "  \"step_count\": " << steps.size() << ",\n";
  report << "  \"weighted_step_count\": 4,\n";
  report << "  \"flatten_elements\": 2048,\n";
  report << "  \"checks\": {\n";
  report << "    \"all_required_weight_shapes_match\": true,\n";
  report << "    \"nchw_feature_map_layout_declared\": true,\n";
  report << "    \"flatten_contract_declared\": true,\n";
  report << "    \"fc_shapes_match_flatten_contract\": true,\n";
  report << "    \"feature_map_execution_ready\": false,\n";
  report << "    \"full_inference_ready\": false\n";
  report << "  },\n";
  report << "  \"blocking_items\": [\n";
  report << "    \"尚未执行完整 feature map Conv/Pool/Gemm 流水。\",\n";
  report << "    \"尚未提供 activation scale 与中间张量量化契约。\",\n";
  report << "    \"尚未处理 bias 量化或 bias 融合。\",\n";
  report << "    \"BN 仍需确认已融合或补齐 Runtime BN。\",\n";
  report << "    \"尚未做 INT8 Runtime 输出与 FP32/ONNX Runtime 输出对齐。\"\n";
  report << "  ],\n";
  report << "  \"note\": \"本报告只证明 Runtime 层间 shape/layout skeleton 已明确，不执行完整 feature map 推理，也不代表性能结论。\",\n";
  report << "  \"steps\": [\n";
  for (size_t i = 0; i < steps.size(); ++i) {
    write_shape_layout_step(report, artifacts, steps[i], i + 1 != steps.size());
  }
  report << "  ]\n";
  report << "}\n";
}

void write_feature_dry_run_report(const std::string& path, const QuantArtifacts& artifacts) {
  require_tensor_shape(artifacts, "onnx::Conv_30", {16, 3, 3, 3});
  require_tensor_shape(artifacts, "onnx::Conv_33", {32, 16, 3, 3});
  require_tensor_shape(artifacts, "classifier.1.weight", {64, 2048});
  require_tensor_shape(artifacts, "classifier.3.weight", {10, 64});

  auto activation_bytes = [](const std::vector<int64_t>& shape, const std::string& dtype) {
    return concrete_shape_elements(shape) * dtype_size_bytes(dtype);
  };

  const std::vector<FeatureBuffer> buffers = {
      {"input_i8", "input", {1, 3, 32, 32}, "NCHW", "int8_activation_placeholder", "allocated", activation_bytes({1, 3, 32, 32}, "int8"), "输入占位 buffer，使用 batch=1 的具体 shape。"},
      {"conv1_i8", "features.0/features.1/features.2", {1, 16, 32, 32}, "NCHW", "int8_activation_placeholder", "allocated", activation_bytes({1, 16, 32, 32}, "int8"), "Conv1/BN/ReLU 后的占位 activation。"},
      {"pool1_i8", "features.3", {1, 16, 16, 16}, "NCHW", "int8_activation_placeholder", "allocated", activation_bytes({1, 16, 16, 16}, "int8"), "第一次 MaxPool 后的占位 activation。"},
      {"conv2_i8", "features.4/features.5/features.6", {1, 32, 16, 16}, "NCHW", "int8_activation_placeholder", "allocated", activation_bytes({1, 32, 16, 16}, "int8"), "Conv2/BN/ReLU 后的占位 activation。"},
      {"pool2_i8", "features.7", {1, 32, 8, 8}, "NCHW", "int8_activation_placeholder", "allocated", activation_bytes({1, 32, 8, 8}, "int8"), "第二次 MaxPool 后的占位 activation。"},
      {"flatten_i8", "classifier.0", {1, 2048}, "NC", "int8_activation_view", "view_alias", 0, "Flatten 是 pool2_i8 的逻辑 view，不新增数据分配。"},
      {"fc1_i8", "classifier.1/classifier.2", {1, 64}, "NC", "int8_activation_placeholder", "allocated", activation_bytes({1, 64}, "int8"), "FC1/ReLU 后的占位 activation。"},
      {"logits_i32", "classifier.3/logits", {1, 10}, "NC", "int32_accumulator_placeholder", "allocated", activation_bytes({1, 10}, "int32"), "最终 logits 使用 int32 accumulator 占位，尚未 dequant。"},
  };

  const std::vector<FeatureDryRunStep> steps = {
      {1, "input", "input", "", "input_i8", "", "allocate_placeholder", "no_numeric_execution", 0, "分配输入占位 buffer。"},
      {2, "features.0", "conv2d", "input_i8", "conv1_i8", "onnx::Conv_30", "shape_and_buffer_dry_run", "no_numeric_execution", activation_bytes({1, 16, 32, 32}, "int32"), "只记录 Conv1 输出 buffer 与 int32 accumulator scratch 估算，不计算卷积。"},
      {3, "features.1", "batchnorm2d", "conv1_i8", "conv1_i8", "", "in_place_placeholder", "no_numeric_execution", 0, "BN 暂按原地占位处理，等待 BN fusion 或 Runtime BN。"},
      {4, "features.2", "relu", "conv1_i8", "conv1_i8", "", "in_place_placeholder", "no_numeric_execution", 0, "ReLU 暂按原地占位处理。"},
      {5, "features.3", "maxpool2d", "conv1_i8", "pool1_i8", "", "shape_and_buffer_dry_run", "no_numeric_execution", 0, "只记录 pool1 输出 buffer，不计算池化。"},
      {6, "features.4", "conv2d", "pool1_i8", "conv2_i8", "onnx::Conv_33", "shape_and_buffer_dry_run", "no_numeric_execution", activation_bytes({1, 32, 16, 16}, "int32"), "只记录 Conv2 输出 buffer 与 int32 accumulator scratch 估算，不计算卷积。"},
      {7, "features.5", "batchnorm2d", "conv2_i8", "conv2_i8", "", "in_place_placeholder", "no_numeric_execution", 0, "第二个 BN 暂按原地占位处理。"},
      {8, "features.6", "relu", "conv2_i8", "conv2_i8", "", "in_place_placeholder", "no_numeric_execution", 0, "第二个 ReLU 暂按原地占位处理。"},
      {9, "features.7", "maxpool2d", "conv2_i8", "pool2_i8", "", "shape_and_buffer_dry_run", "no_numeric_execution", 0, "只记录 pool2 输出 buffer，不计算池化。"},
      {10, "classifier.0", "flatten", "pool2_i8", "flatten_i8", "", "view_alias", "no_numeric_execution", 0, "Flatten 只建立 view，不分配新数据。"},
      {11, "classifier.1", "gemm", "flatten_i8", "fc1_i8", "classifier.1.weight", "shape_and_buffer_dry_run", "no_numeric_execution", activation_bytes({1, 64}, "int32"), "只记录 FC1 输出 buffer 与 int32 accumulator scratch 估算，不计算 GEMM。"},
      {12, "classifier.2", "relu", "fc1_i8", "fc1_i8", "", "in_place_placeholder", "no_numeric_execution", 0, "分类器 ReLU 暂按原地占位处理。"},
      {13, "classifier.3", "gemm", "fc1_i8", "logits_i32", "classifier.3.weight", "shape_and_buffer_dry_run", "no_numeric_execution", activation_bytes({1, 10}, "int32"), "只记录 FC2/logits 输出 buffer，不计算 GEMM。"},
      {14, "logits", "output", "logits_i32", "logits_i32", "", "output_placeholder", "no_dequant_or_postprocess", 0, "输出占位，尚未 dequant 或与 ORT 对齐。"},
  };

  int64_t allocated_activation_bytes = 0;
  for (const FeatureBuffer& buffer : buffers) {
    allocated_activation_bytes += buffer.bytes;
  }
  int64_t total_scratch_bytes = 0;
  for (const FeatureDryRunStep& step : steps) {
    total_scratch_bytes += step.scratch_bytes;
  }

  std::ofstream report(path);
  if (!report) {
    throw std::runtime_error("Failed to write feature dry-run report: " + path);
  }

  report << "{\n";
  report << "  \"report_language\": \"zh-CN\",\n";
  report << "  \"stage\": \"10-I-runtime-feature-map-dry-run-skeleton\",\n";
  report << "  \"status\": \"success\",\n";
  report << "  \"model_name\": \"TinyCNN\",\n";
  report << "  \"batch_size\": 1,\n";
  report << "  \"numeric_execution_performed\": false,\n";
  report << "  \"feature_map_execution_ready\": false,\n";
  report << "  \"full_inference_ready\": false,\n";
  report << "  \"step_count\": " << steps.size() << ",\n";
  report << "  \"buffer_count\": " << buffers.size() << ",\n";
  report << "  \"weighted_step_count\": 4,\n";
  report << "  \"allocated_activation_bytes\": " << allocated_activation_bytes << ",\n";
  report << "  \"estimated_accumulator_scratch_bytes\": " << total_scratch_bytes << ",\n";
  report << "  \"estimated_conservative_total_bytes\": " << allocated_activation_bytes + total_scratch_bytes << ",\n";
  report << "  \"checks\": {\n";
  report << "    \"buffers_declared\": true,\n";
  report << "    \"step_buffer_links_declared\": true,\n";
  report << "    \"flatten_view_alias_declared\": true,\n";
  report << "    \"weighted_steps_reference_real_weights\": true,\n";
  report << "    \"numeric_execution_performed\": false,\n";
  report << "    \"full_inference_ready\": false\n";
  report << "  },\n";
  report << "  \"blocking_items\": [\n";
  report << "    \"尚未执行真实 Conv/Pool/Gemm feature map 数值计算。\",\n";
  report << "    \"尚未提供 activation scale 与 requantize 契约。\",\n";
  report << "    \"尚未处理 bias 量化或 bias 融合。\",\n";
  report << "    \"BN 仍需确认已融合或补齐 Runtime BN。\",\n";
  report << "    \"尚未做 INT8 Runtime 输出与 FP32/ONNX Runtime 输出对齐。\"\n";
  report << "  ],\n";
  report << "  \"note\": \"本报告只进行 feature map buffer dry-run：声明 shape/layout、buffer 分配和读写关系，不执行真实数值推理，也不代表性能结论。\",\n";
  report << "  \"buffers\": [\n";
  for (size_t i = 0; i < buffers.size(); ++i) {
    write_feature_buffer(report, buffers[i], i + 1 != buffers.size());
  }
  report << "  ],\n";
  report << "  \"steps\": [\n";
  for (size_t i = 0; i < steps.size(); ++i) {
    write_feature_dry_run_step(report, steps[i], i + 1 != steps.size());
  }
  report << "  ]\n";
  report << "}\n";
}

void write_conv1_feature_smoke_report(const std::string& path, const QuantArtifacts& artifacts, int output_sample_count) {
  if (output_sample_count <= 0) {
    throw std::runtime_error("output_sample_count must be positive");
  }

  const QuantTensorInfo& conv1 = find_tensor(artifacts, "onnx::Conv_30");
  if (conv1.shape != std::vector<int64_t>{16, 3, 3, 3}) {
    throw std::runtime_error("Unexpected Conv1 weight shape for feature smoke");
  }

  const int batch = 1;
  const int input_channels = 3;
  const int input_height = 32;
  const int input_width = 32;
  const int input_salt = 23;
  const std::vector<int8_t> input = make_synthetic_input(batch * input_channels * input_height * input_width, input_salt);
  const std::vector<int32_t> output = run_conv2d_same_nchw(conv1, input, batch, input_channels, input_height, input_width);

  std::ofstream report(path);
  if (!report) {
    throw std::runtime_error("Failed to write Conv1 feature smoke report: " + path);
  }

  report << "{\n";
  report << "  \"report_language\": \"zh-CN\",\n";
  report << "  \"stage\": \"10-J-runtime-conv1-feature-map-smoke\",\n";
  report << "  \"status\": \"success\",\n";
  report << "  \"model_name\": \"TinyCNN\",\n";
  report << "  \"numeric_execution_performed\": true,\n";
  report << "  \"full_inference_ready\": false,\n";
  report << "  \"op_name\": \"conv1_full_feature_map\",\n";
  report << "  \"op_type\": \"conv2d_same_nchw_int8_to_int32\",\n";
  report << "  \"weight_tensor\": \"onnx::Conv_30\",\n";
  report << "  \"weight_shape\": " << shape_to_json(conv1.shape) << ",\n";
  report << "  \"input_shape\": [1, 3, 32, 32],\n";
  report << "  \"input_layout\": \"NCHW\",\n";
  report << "  \"input_dtype\": \"int8\",\n";
  report << "  \"input_generation\": \"value=((index*17 + salt*31) % 127) - 63\",\n";
  report << "  \"input_salt\": " << input_salt << ",\n";
  report << "  \"input_first_values\": " << int8_values_to_json(input, output_sample_count) << ",\n";
  report << "  \"output_shape\": [1, 16, 32, 32],\n";
  report << "  \"output_layout\": \"NCHW\",\n";
  report << "  \"output_dtype\": \"int32_accumulator\",\n";
  report << "  \"output_count\": " << output.size() << ",\n";
  report << "  \"sample_count\": " << output_sample_count << ",\n";
  report << "  \"first_outputs\": " << int32_values_to_json(output, output_sample_count) << ",\n";
  report << "  \"output_min\": " << vector_min(output) << ",\n";
  report << "  \"output_max\": " << vector_max(output) << ",\n";
  report << "  \"output_checksum\": " << vector_checksum(output) << ",\n";
  report << "  \"checks\": {\n";
  report << "    \"weight_shape_match\": true,\n";
  report << "    \"input_shape_match\": true,\n";
  report << "    \"output_shape_match\": true,\n";
  report << "    \"numeric_execution_performed\": true,\n";
  report << "    \"full_inference_ready\": false\n";
  report << "  },\n";
  report << "  \"blocking_items\": [\n";
  report << "    \"只执行 Conv1 full feature map，尚未执行 BN/ReLU/Pool/后续层。\",\n";
  report << "    \"尚未提供 activation scale 与 requantize 契约。\",\n";
  report << "    \"尚未处理 bias 或 BN fusion。\",\n";
  report << "    \"尚未做完整模型输出与 FP32/ONNX Runtime 对齐。\"\n";
  report << "  ],\n";
  report << "  \"note\": \"本报告只证明 C++ Runtime 能用真实 Conv1 int8 权重和合成 int8 输入执行完整 feature map 卷积，并输出 int32 accumulator；不代表完整模型推理或性能结论。\"\n";
  report << "}\n";
}

void write_conv1_postprocess_smoke_report(const std::string& path, const QuantArtifacts& artifacts, int output_sample_count) {
  if (output_sample_count <= 0) {
    throw std::runtime_error("output_sample_count must be positive");
  }

  const QuantTensorInfo& conv1 = find_tensor(artifacts, "onnx::Conv_30");
  if (conv1.shape != std::vector<int64_t>{16, 3, 3, 3}) {
    throw std::runtime_error("Unexpected Conv1 weight shape for postprocess smoke");
  }

  const int batch = 1;
  const int input_channels = 3;
  const int input_height = 32;
  const int input_width = 32;
  const int input_salt = 23;
  const int requant_divisor = 512;
  const std::vector<int8_t> input = make_synthetic_input(batch * input_channels * input_height * input_width, input_salt);
  const std::vector<int32_t> conv1_output = run_conv2d_same_nchw(conv1, input, batch, input_channels, input_height, input_width);
  const std::vector<int32_t> relu_output = relu_int32(conv1_output);
  const std::vector<int8_t> requant_output = requantize_relu_to_i8(relu_output, requant_divisor);
  const std::vector<int8_t> pool1_output = maxpool2d_2x2_stride2_nchw_i8(requant_output, batch, 16, 32, 32);

  std::ofstream report(path);
  if (!report) {
    throw std::runtime_error("Failed to write Conv1 postprocess smoke report: " + path);
  }

  report << "{\n";
  report << "  \"report_language\": \"zh-CN\",\n";
  report << "  \"stage\": \"10-K-runtime-conv1-postprocess-pool-smoke\",\n";
  report << "  \"status\": \"success\",\n";
  report << "  \"model_name\": \"TinyCNN\",\n";
  report << "  \"numeric_execution_performed\": true,\n";
  report << "  \"full_inference_ready\": false,\n";
  report << "  \"activation_calibration_ready\": false,\n";
  report << "  \"temporary_activation_contract\": true,\n";
  report << "  \"op_name\": \"conv1_relu_requant_pool1_smoke\",\n";
  report << "  \"weight_tensor\": \"onnx::Conv_30\",\n";
  report << "  \"weight_shape\": " << shape_to_json(conv1.shape) << ",\n";
  report << "  \"input_shape\": [1, 3, 32, 32],\n";
  report << "  \"input_layout\": \"NCHW\",\n";
  report << "  \"input_dtype\": \"int8\",\n";
  report << "  \"input_generation\": \"value=((index*17 + salt*31) % 127) - 63\",\n";
  report << "  \"input_salt\": " << input_salt << ",\n";
  report << "  \"input_first_values\": " << int8_values_to_json(input, output_sample_count) << ",\n";
  report << "  \"requantization\": {\n";
  report << "    \"method\": \"temporary_relu_divide_clamp\",\n";
  report << "    \"divisor\": " << requant_divisor << ",\n";
  report << "    \"zero_point\": 0,\n";
  report << "    \"clamp_min\": 0,\n";
  report << "    \"clamp_max\": 127,\n";
  report << "    \"rounding\": \"floor_integer_division\",\n";
  report << "    \"note\": \"这是阶段 10 内部 smoke 使用的临时后处理规则；真实部署需要 quant-tool 提供 activation calibration 和 scale。\"\n";
  report << "  },\n";
  report << "  \"conv1_output\": {\n";
  report << "    \"shape\": [1, 16, 32, 32],\n";
  report << "    \"dtype\": \"int32_accumulator\",\n";
  report << "    \"count\": " << conv1_output.size() << ",\n";
  report << "    \"first_values\": " << int32_values_to_json(conv1_output, output_sample_count) << ",\n";
  report << "    \"min\": " << vector_min(conv1_output) << ",\n";
  report << "    \"max\": " << vector_max(conv1_output) << ",\n";
  report << "    \"checksum\": " << vector_checksum(conv1_output) << "\n";
  report << "  },\n";
  report << "  \"relu_output\": {\n";
  report << "    \"shape\": [1, 16, 32, 32],\n";
  report << "    \"dtype\": \"int32_relu\",\n";
  report << "    \"count\": " << relu_output.size() << ",\n";
  report << "    \"first_values\": " << int32_values_to_json(relu_output, output_sample_count) << ",\n";
  report << "    \"min\": " << vector_min(relu_output) << ",\n";
  report << "    \"max\": " << vector_max(relu_output) << ",\n";
  report << "    \"checksum\": " << vector_checksum(relu_output) << "\n";
  report << "  },\n";
  report << "  \"requant_output\": {\n";
  report << "    \"shape\": [1, 16, 32, 32],\n";
  report << "    \"dtype\": \"int8_activation_temporary\",\n";
  report << "    \"count\": " << requant_output.size() << ",\n";
  report << "    \"first_values\": " << int8_values_to_json(requant_output, output_sample_count) << ",\n";
  report << "    \"min\": " << tensor_min(requant_output) << ",\n";
  report << "    \"max\": " << tensor_max(requant_output) << ",\n";
  report << "    \"checksum\": " << tensor_checksum(requant_output) << "\n";
  report << "  },\n";
  report << "  \"pool1_output\": {\n";
  report << "    \"shape\": [1, 16, 16, 16],\n";
  report << "    \"dtype\": \"int8_activation_temporary\",\n";
  report << "    \"count\": " << pool1_output.size() << ",\n";
  report << "    \"first_values\": " << int8_values_to_json(pool1_output, output_sample_count) << ",\n";
  report << "    \"min\": " << tensor_min(pool1_output) << ",\n";
  report << "    \"max\": " << tensor_max(pool1_output) << ",\n";
  report << "    \"checksum\": " << tensor_checksum(pool1_output) << "\n";
  report << "  },\n";
  report << "  \"checks\": {\n";
  report << "    \"conv1_numeric_executed\": true,\n";
  report << "    \"relu_numeric_executed\": true,\n";
  report << "    \"requant_temporary_contract_declared\": true,\n";
  report << "    \"pool1_numeric_executed\": true,\n";
  report << "    \"activation_calibration_ready\": false,\n";
  report << "    \"full_inference_ready\": false\n";
  report << "  },\n";
  report << "  \"blocking_items\": [\n";
  report << "    \"当前 requantization 只是临时工程 smoke 规则，不是 quant-tool 真实 activation calibration 结果。\",\n";
  report << "    \"尚未处理 BN fusion 或 Runtime BN。\",\n";
  report << "    \"尚未处理 bias 量化。\",\n";
  report << "    \"尚未执行 Conv2/Flatten/Gemm 完整链路。\",\n";
  report << "    \"尚未做 INT8 Runtime 输出与 FP32/ONNX Runtime 输出对齐。\"\n";
  report << "  ],\n";
  report << "  \"note\": \"本报告证明 C++ Runtime 能把 Conv1 int32 accumulator 经过 ReLU、临时 requant 和 Pool1 形成后续层可消费的 int8 activation；它是阶段 10 内部工程契约 smoke，不代表真实量化精度或完整推理。\"\n";
  report << "}\n";
}

void write_conv2_feature_smoke_report(const std::string& path, const QuantArtifacts& artifacts, int output_sample_count) {
  if (output_sample_count <= 0) {
    throw std::runtime_error("output_sample_count must be positive");
  }

  const QuantTensorInfo& conv1 = find_tensor(artifacts, "onnx::Conv_30");
  const QuantTensorInfo& conv2 = find_tensor(artifacts, "onnx::Conv_33");
  if (conv1.shape != std::vector<int64_t>{16, 3, 3, 3}) {
    throw std::runtime_error("Unexpected Conv1 weight shape for Conv2 feature smoke");
  }
  if (conv2.shape != std::vector<int64_t>{32, 16, 3, 3}) {
    throw std::runtime_error("Unexpected Conv2 weight shape for feature smoke");
  }

  const int batch = 1;
  const int input_channels = 3;
  const int input_height = 32;
  const int input_width = 32;
  const int input_salt = 23;
  const int requant_divisor = 512;
  const std::vector<int8_t> input = make_synthetic_input(batch * input_channels * input_height * input_width, input_salt);
  const std::vector<int32_t> conv1_output = run_conv2d_same_nchw(conv1, input, batch, input_channels, input_height, input_width);
  const std::vector<int32_t> conv1_relu_output = relu_int32(conv1_output);
  const std::vector<int8_t> conv1_requant_output = requantize_relu_to_i8(conv1_relu_output, requant_divisor);
  const std::vector<int8_t> pool1_output = maxpool2d_2x2_stride2_nchw_i8(conv1_requant_output, batch, 16, 32, 32);
  const std::vector<int32_t> conv2_output = run_conv2d_same_nchw(conv2, pool1_output, batch, 16, 16, 16);

  std::ofstream report(path);
  if (!report) {
    throw std::runtime_error("Failed to write Conv2 feature smoke report: " + path);
  }

  report << "{\n";
  report << "  \"report_language\": \"zh-CN\",\n";
  report << "  \"stage\": \"10-L-runtime-conv2-feature-map-smoke\",\n";
  report << "  \"status\": \"success\",\n";
  report << "  \"model_name\": \"TinyCNN\",\n";
  report << "  \"numeric_execution_performed\": true,\n";
  report << "  \"full_inference_ready\": false,\n";
  report << "  \"activation_calibration_ready\": false,\n";
  report << "  \"temporary_activation_contract\": true,\n";
  report << "  \"op_name\": \"pool1_to_conv2_full_feature_map\",\n";
  report << "  \"input_generation\": \"value=((index*17 + salt*31) % 127) - 63\",\n";
  report << "  \"input_salt\": " << input_salt << ",\n";
  report << "  \"input_first_values\": " << int8_values_to_json(input, output_sample_count) << ",\n";
  report << "  \"requantization\": {\n";
  report << "    \"method\": \"temporary_relu_divide_clamp\",\n";
  report << "    \"divisor\": " << requant_divisor << ",\n";
  report << "    \"zero_point\": 0,\n";
  report << "    \"clamp_min\": 0,\n";
  report << "    \"clamp_max\": 127,\n";
  report << "    \"rounding\": \"floor_integer_division\",\n";
  report << "    \"note\": \"沿用 10-K 的临时后处理规则；真实部署需要 quant-tool 提供 activation calibration 和 scale。\"\n";
  report << "  },\n";
  report << "  \"conv1_weight_tensor\": \"onnx::Conv_30\",\n";
  report << "  \"conv1_weight_shape\": " << shape_to_json(conv1.shape) << ",\n";
  report << "  \"conv2_weight_tensor\": \"onnx::Conv_33\",\n";
  report << "  \"conv2_weight_shape\": " << shape_to_json(conv2.shape) << ",\n";
  report << "  \"pool1_input\": {\n";
  report << "    \"shape\": [1, 16, 16, 16],\n";
  report << "    \"dtype\": \"int8_activation_temporary\",\n";
  report << "    \"count\": " << pool1_output.size() << ",\n";
  report << "    \"first_values\": " << int8_values_to_json(pool1_output, output_sample_count) << ",\n";
  report << "    \"min\": " << tensor_min(pool1_output) << ",\n";
  report << "    \"max\": " << tensor_max(pool1_output) << ",\n";
  report << "    \"checksum\": " << tensor_checksum(pool1_output) << "\n";
  report << "  },\n";
  report << "  \"conv2_output\": {\n";
  report << "    \"shape\": [1, 32, 16, 16],\n";
  report << "    \"dtype\": \"int32_accumulator\",\n";
  report << "    \"count\": " << conv2_output.size() << ",\n";
  report << "    \"first_values\": " << int32_values_to_json(conv2_output, output_sample_count) << ",\n";
  report << "    \"min\": " << vector_min(conv2_output) << ",\n";
  report << "    \"max\": " << vector_max(conv2_output) << ",\n";
  report << "    \"checksum\": " << vector_checksum(conv2_output) << "\n";
  report << "  },\n";
  report << "  \"checks\": {\n";
  report << "    \"pool1_input_ready\": true,\n";
  report << "    \"conv2_numeric_executed\": true,\n";
  report << "    \"requant_temporary_contract_declared\": true,\n";
  report << "    \"activation_calibration_ready\": false,\n";
  report << "    \"full_inference_ready\": false\n";
  report << "  },\n";
  report << "  \"blocking_items\": [\n";
  report << "    \"当前 Pool1 activation 仍来自临时 requantization，不是 quant-tool 真实 activation calibration 结果。\",\n";
  report << "    \"尚未处理 BN fusion 或 Runtime BN。\",\n";
  report << "    \"尚未处理 bias 量化。\",\n";
  report << "    \"尚未执行 Conv2 后的 ReLU/Pool2/Flatten/Gemm 完整链路。\",\n";
  report << "    \"尚未做 INT8 Runtime 输出与 FP32/ONNX Runtime 输出对齐。\"\n";
  report << "  ],\n";
  report << "  \"note\": \"本报告证明 C++ Runtime 能将 10-K 的 Pool1 int8 activation 接入真实 Conv2 int8 权重并执行完整 Conv2 feature map；它是阶段 10 内部工程契约 smoke，不代表真实量化精度或完整推理。\"\n";
  report << "}\n";
}

void write_conv2_postprocess_smoke_report(const std::string& path, const QuantArtifacts& artifacts, int output_sample_count) {
  if (output_sample_count <= 0) {
    throw std::runtime_error("output_sample_count must be positive");
  }

  const QuantTensorInfo& conv1 = find_tensor(artifacts, "onnx::Conv_30");
  const QuantTensorInfo& conv2 = find_tensor(artifacts, "onnx::Conv_33");
  if (conv1.shape != std::vector<int64_t>{16, 3, 3, 3}) {
    throw std::runtime_error("Unexpected Conv1 weight shape for Conv2 postprocess smoke");
  }
  if (conv2.shape != std::vector<int64_t>{32, 16, 3, 3}) {
    throw std::runtime_error("Unexpected Conv2 weight shape for postprocess smoke");
  }

  const int batch = 1;
  const int input_channels = 3;
  const int input_height = 32;
  const int input_width = 32;
  const int input_salt = 23;
  const int requant_divisor = 512;
  const std::vector<int8_t> input = make_synthetic_input(batch * input_channels * input_height * input_width, input_salt);
  const std::vector<int32_t> conv1_output = run_conv2d_same_nchw(conv1, input, batch, input_channels, input_height, input_width);
  const std::vector<int32_t> conv1_relu_output = relu_int32(conv1_output);
  const std::vector<int8_t> conv1_requant_output = requantize_relu_to_i8(conv1_relu_output, requant_divisor);
  const std::vector<int8_t> pool1_output = maxpool2d_2x2_stride2_nchw_i8(conv1_requant_output, batch, 16, 32, 32);
  const std::vector<int32_t> conv2_output = run_conv2d_same_nchw(conv2, pool1_output, batch, 16, 16, 16);
  const std::vector<int32_t> conv2_relu_output = relu_int32(conv2_output);
  const std::vector<int8_t> conv2_requant_output = requantize_relu_to_i8(conv2_relu_output, requant_divisor);
  const std::vector<int8_t> pool2_output = maxpool2d_2x2_stride2_nchw_i8(conv2_requant_output, batch, 32, 16, 16);

  std::ofstream report(path);
  if (!report) {
    throw std::runtime_error("Failed to write Conv2 postprocess smoke report: " + path);
  }

  report << "{\n";
  report << "  \"report_language\": \"zh-CN\",\n";
  report << "  \"stage\": \"10-M-runtime-conv2-postprocess-pool-flatten-smoke\",\n";
  report << "  \"status\": \"success\",\n";
  report << "  \"model_name\": \"TinyCNN\",\n";
  report << "  \"numeric_execution_performed\": true,\n";
  report << "  \"full_inference_ready\": false,\n";
  report << "  \"activation_calibration_ready\": false,\n";
  report << "  \"temporary_activation_contract\": true,\n";
  report << "  \"op_name\": \"conv2_relu_requant_pool2_flatten_smoke\",\n";
  report << "  \"input_generation\": \"value=((index*17 + salt*31) % 127) - 63\",\n";
  report << "  \"input_salt\": " << input_salt << ",\n";
  report << "  \"input_first_values\": " << int8_values_to_json(input, output_sample_count) << ",\n";
  report << "  \"requantization\": {\n";
  report << "    \"method\": \"temporary_relu_divide_clamp\",\n";
  report << "    \"divisor\": " << requant_divisor << ",\n";
  report << "    \"zero_point\": 0,\n";
  report << "    \"clamp_min\": 0,\n";
  report << "    \"clamp_max\": 127,\n";
  report << "    \"rounding\": \"floor_integer_division\",\n";
  report << "    \"note\": \"沿用 10-K/10-L 的临时后处理规则；真实部署需要 quant-tool 提供 activation calibration 和 scale。\"\n";
  report << "  },\n";
  report << "  \"conv2_output\": {\n";
  report << "    \"shape\": [1, 32, 16, 16],\n";
  report << "    \"dtype\": \"int32_accumulator\",\n";
  report << "    \"count\": " << conv2_output.size() << ",\n";
  report << "    \"first_values\": " << int32_values_to_json(conv2_output, output_sample_count) << ",\n";
  report << "    \"min\": " << vector_min(conv2_output) << ",\n";
  report << "    \"max\": " << vector_max(conv2_output) << ",\n";
  report << "    \"checksum\": " << vector_checksum(conv2_output) << "\n";
  report << "  },\n";
  report << "  \"conv2_relu_output\": {\n";
  report << "    \"shape\": [1, 32, 16, 16],\n";
  report << "    \"dtype\": \"int32_relu\",\n";
  report << "    \"count\": " << conv2_relu_output.size() << ",\n";
  report << "    \"first_values\": " << int32_values_to_json(conv2_relu_output, output_sample_count) << ",\n";
  report << "    \"min\": " << vector_min(conv2_relu_output) << ",\n";
  report << "    \"max\": " << vector_max(conv2_relu_output) << ",\n";
  report << "    \"checksum\": " << vector_checksum(conv2_relu_output) << "\n";
  report << "  },\n";
  report << "  \"conv2_requant_output\": {\n";
  report << "    \"shape\": [1, 32, 16, 16],\n";
  report << "    \"dtype\": \"int8_activation_temporary\",\n";
  report << "    \"count\": " << conv2_requant_output.size() << ",\n";
  report << "    \"first_values\": " << int8_values_to_json(conv2_requant_output, output_sample_count) << ",\n";
  report << "    \"min\": " << tensor_min(conv2_requant_output) << ",\n";
  report << "    \"max\": " << tensor_max(conv2_requant_output) << ",\n";
  report << "    \"checksum\": " << tensor_checksum(conv2_requant_output) << "\n";
  report << "  },\n";
  report << "  \"pool2_output\": {\n";
  report << "    \"shape\": [1, 32, 8, 8],\n";
  report << "    \"dtype\": \"int8_activation_temporary\",\n";
  report << "    \"count\": " << pool2_output.size() << ",\n";
  report << "    \"first_values\": " << int8_values_to_json(pool2_output, output_sample_count) << ",\n";
  report << "    \"min\": " << tensor_min(pool2_output) << ",\n";
  report << "    \"max\": " << tensor_max(pool2_output) << ",\n";
  report << "    \"checksum\": " << tensor_checksum(pool2_output) << "\n";
  report << "  },\n";
  report << "  \"flatten_output\": {\n";
  report << "    \"shape\": [1, 2048],\n";
  report << "    \"dtype\": \"int8_activation_view\",\n";
  report << "    \"count\": " << pool2_output.size() << ",\n";
  report << "    \"first_values\": " << int8_values_to_json(pool2_output, output_sample_count) << ",\n";
  report << "    \"min\": " << tensor_min(pool2_output) << ",\n";
  report << "    \"max\": " << tensor_max(pool2_output) << ",\n";
  report << "    \"checksum\": " << tensor_checksum(pool2_output) << ",\n";
  report << "    \"view_alias_of\": \"pool2_output\"\n";
  report << "  },\n";
  report << "  \"checks\": {\n";
  report << "    \"conv2_numeric_executed\": true,\n";
  report << "    \"relu_numeric_executed\": true,\n";
  report << "    \"requant_temporary_contract_declared\": true,\n";
  report << "    \"pool2_numeric_executed\": true,\n";
  report << "    \"flatten_view_declared\": true,\n";
  report << "    \"activation_calibration_ready\": false,\n";
  report << "    \"full_inference_ready\": false\n";
  report << "  },\n";
  report << "  \"blocking_items\": [\n";
  report << "    \"当前 activation 仍来自临时 requantization，不是 quant-tool 真实 activation calibration 结果。\",\n";
  report << "    \"尚未处理 BN fusion 或 Runtime BN。\",\n";
  report << "    \"尚未处理 bias 量化。\",\n";
  report << "    \"尚未执行 FC1/FC2 完整链路。\",\n";
  report << "    \"尚未做 INT8 Runtime 输出与 FP32/ONNX Runtime 输出对齐。\"\n";
  report << "  ],\n";
  report << "  \"note\": \"本报告证明 C++ Runtime 能将 Conv2 int32 accumulator 经过 ReLU、临时 requant、Pool2 和 Flatten view 形成 FC1 可消费的 2048 维 int8 activation；它是阶段 10 内部工程契约 smoke，不代表真实量化精度或完整推理。\"\n";
  report << "}\n";
}

void write_fc1_feature_smoke_report(const std::string& path, const QuantArtifacts& artifacts, int output_sample_count) {
  if (output_sample_count <= 0) {
    throw std::runtime_error("output_sample_count must be positive");
  }

  const QuantTensorInfo& conv1 = find_tensor(artifacts, "onnx::Conv_30");
  const QuantTensorInfo& conv2 = find_tensor(artifacts, "onnx::Conv_33");
  const QuantTensorInfo& fc1 = find_tensor(artifacts, "classifier.1.weight");
  if (conv1.shape != std::vector<int64_t>{16, 3, 3, 3}) {
    throw std::runtime_error("Unexpected Conv1 weight shape for FC1 feature smoke");
  }
  if (conv2.shape != std::vector<int64_t>{32, 16, 3, 3}) {
    throw std::runtime_error("Unexpected Conv2 weight shape for FC1 feature smoke");
  }
  if (fc1.shape != std::vector<int64_t>{64, 2048}) {
    throw std::runtime_error("Unexpected FC1 weight shape for feature smoke");
  }

  const int batch = 1;
  const int input_channels = 3;
  const int input_height = 32;
  const int input_width = 32;
  const int input_salt = 23;
  const int requant_divisor = 512;
  const std::vector<int8_t> input = make_synthetic_input(batch * input_channels * input_height * input_width, input_salt);
  const std::vector<int32_t> conv1_output = run_conv2d_same_nchw(conv1, input, batch, input_channels, input_height, input_width);
  const std::vector<int32_t> conv1_relu_output = relu_int32(conv1_output);
  const std::vector<int8_t> conv1_requant_output = requantize_relu_to_i8(conv1_relu_output, requant_divisor);
  const std::vector<int8_t> pool1_output = maxpool2d_2x2_stride2_nchw_i8(conv1_requant_output, batch, 16, 32, 32);
  const std::vector<int32_t> conv2_output = run_conv2d_same_nchw(conv2, pool1_output, batch, 16, 16, 16);
  const std::vector<int32_t> conv2_relu_output = relu_int32(conv2_output);
  const std::vector<int8_t> conv2_requant_output = requantize_relu_to_i8(conv2_relu_output, requant_divisor);
  const std::vector<int8_t> pool2_output = maxpool2d_2x2_stride2_nchw_i8(conv2_requant_output, batch, 32, 16, 16);
  const std::vector<int32_t> fc1_output = run_gemm_single_batch(fc1, pool2_output);

  std::ofstream report(path);
  if (!report) {
    throw std::runtime_error("Failed to write FC1 feature smoke report: " + path);
  }

  report << "{\n";
  report << "  \"report_language\": \"zh-CN\",\n";
  report << "  \"stage\": \"10-N-runtime-fc1-feature-smoke\",\n";
  report << "  \"status\": \"success\",\n";
  report << "  \"model_name\": \"TinyCNN\",\n";
  report << "  \"numeric_execution_performed\": true,\n";
  report << "  \"full_inference_ready\": false,\n";
  report << "  \"activation_calibration_ready\": false,\n";
  report << "  \"bias_ready\": false,\n";
  report << "  \"temporary_activation_contract\": true,\n";
  report << "  \"op_name\": \"flatten_to_fc1_gemm_smoke\",\n";
  report << "  \"input_generation\": \"value=((index*17 + salt*31) % 127) - 63\",\n";
  report << "  \"input_salt\": " << input_salt << ",\n";
  report << "  \"requantization\": {\n";
  report << "    \"method\": \"temporary_relu_divide_clamp\",\n";
  report << "    \"divisor\": " << requant_divisor << ",\n";
  report << "    \"zero_point\": 0,\n";
  report << "    \"clamp_min\": 0,\n";
  report << "    \"clamp_max\": 127,\n";
  report << "    \"rounding\": \"floor_integer_division\",\n";
  report << "    \"note\": \"沿用 10-K/10-L/10-M 的临时后处理规则；真实部署需要 quant-tool 提供 activation calibration 和 scale。\"\n";
  report << "  },\n";
  report << "  \"fc1_weight_tensor\": \"classifier.1.weight\",\n";
  report << "  \"fc1_weight_shape\": " << shape_to_json(fc1.shape) << ",\n";
  report << "  \"flatten_input\": {\n";
  report << "    \"shape\": [1, 2048],\n";
  report << "    \"dtype\": \"int8_activation_view\",\n";
  report << "    \"count\": " << pool2_output.size() << ",\n";
  report << "    \"first_values\": " << int8_values_to_json(pool2_output, output_sample_count) << ",\n";
  report << "    \"min\": " << tensor_min(pool2_output) << ",\n";
  report << "    \"max\": " << tensor_max(pool2_output) << ",\n";
  report << "    \"checksum\": " << tensor_checksum(pool2_output) << ",\n";
  report << "    \"view_alias_of\": \"pool2_output\"\n";
  report << "  },\n";
  report << "  \"fc1_output\": {\n";
  report << "    \"shape\": [1, 64],\n";
  report << "    \"dtype\": \"int32_accumulator\",\n";
  report << "    \"count\": " << fc1_output.size() << ",\n";
  report << "    \"first_values\": " << int32_values_to_json(fc1_output, output_sample_count) << ",\n";
  report << "    \"min\": " << vector_min(fc1_output) << ",\n";
  report << "    \"max\": " << vector_max(fc1_output) << ",\n";
  report << "    \"checksum\": " << vector_checksum(fc1_output) << "\n";
  report << "  },\n";
  report << "  \"checks\": {\n";
  report << "    \"flatten_input_ready\": true,\n";
  report << "    \"fc1_numeric_executed\": true,\n";
  report << "    \"requant_temporary_contract_declared\": true,\n";
  report << "    \"activation_calibration_ready\": false,\n";
  report << "    \"bias_ready\": false,\n";
  report << "    \"full_inference_ready\": false\n";
  report << "  },\n";
  report << "  \"blocking_items\": [\n";
  report << "    \"当前 flatten activation 仍来自临时 requantization，不是 quant-tool 真实 activation calibration 结果。\",\n";
  report << "    \"尚未处理 FC1 bias。\",\n";
  report << "    \"尚未执行 FC1 后 ReLU/requant 和 FC2 完整链路。\",\n";
  report << "    \"尚未做 INT8 Runtime 输出与 FP32/ONNX Runtime 输出对齐。\"\n";
  report << "  ],\n";
  report << "  \"note\": \"本报告证明 C++ Runtime 能将 Flatten 2048 维 int8 activation 接入真实 FC1 int8 权重并执行完整 GEMM；它是阶段 10 内部工程契约 smoke，不代表真实量化精度或完整推理。\"\n";
  report << "}\n";
}

void write_fc2_logits_smoke_report(const std::string& path, const QuantArtifacts& artifacts, int output_sample_count) {
  if (output_sample_count <= 0) {
    throw std::runtime_error("output_sample_count must be positive");
  }

  const QuantTensorInfo& conv1 = find_tensor(artifacts, "onnx::Conv_30");
  const QuantTensorInfo& conv2 = find_tensor(artifacts, "onnx::Conv_33");
  const QuantTensorInfo& fc1 = find_tensor(artifacts, "classifier.1.weight");
  const QuantTensorInfo& fc2 = find_tensor(artifacts, "classifier.3.weight");
  if (conv1.shape != std::vector<int64_t>{16, 3, 3, 3}) {
    throw std::runtime_error("Unexpected Conv1 weight shape for FC2 logits smoke");
  }
  if (conv2.shape != std::vector<int64_t>{32, 16, 3, 3}) {
    throw std::runtime_error("Unexpected Conv2 weight shape for FC2 logits smoke");
  }
  if (fc1.shape != std::vector<int64_t>{64, 2048}) {
    throw std::runtime_error("Unexpected FC1 weight shape for FC2 logits smoke");
  }
  if (fc2.shape != std::vector<int64_t>{10, 64}) {
    throw std::runtime_error("Unexpected FC2 weight shape for logits smoke");
  }

  const int batch = 1;
  const int input_channels = 3;
  const int input_height = 32;
  const int input_width = 32;
  const int input_salt = 23;
  const int requant_divisor = 512;
  const std::vector<int8_t> input = make_synthetic_input(batch * input_channels * input_height * input_width, input_salt);
  const std::vector<int32_t> conv1_output = run_conv2d_same_nchw(conv1, input, batch, input_channels, input_height, input_width);
  const std::vector<int32_t> conv1_relu_output = relu_int32(conv1_output);
  const std::vector<int8_t> conv1_requant_output = requantize_relu_to_i8(conv1_relu_output, requant_divisor);
  const std::vector<int8_t> pool1_output = maxpool2d_2x2_stride2_nchw_i8(conv1_requant_output, batch, 16, 32, 32);
  const std::vector<int32_t> conv2_output = run_conv2d_same_nchw(conv2, pool1_output, batch, 16, 16, 16);
  const std::vector<int32_t> conv2_relu_output = relu_int32(conv2_output);
  const std::vector<int8_t> conv2_requant_output = requantize_relu_to_i8(conv2_relu_output, requant_divisor);
  const std::vector<int8_t> pool2_output = maxpool2d_2x2_stride2_nchw_i8(conv2_requant_output, batch, 32, 16, 16);
  const std::vector<int32_t> fc1_output = run_gemm_single_batch(fc1, pool2_output);
  const std::vector<int32_t> fc1_relu_output = relu_int32(fc1_output);
  const std::vector<int8_t> fc1_requant_output = requantize_relu_to_i8(fc1_relu_output, requant_divisor);
  const std::vector<int32_t> logits_output = run_gemm_single_batch(fc2, fc1_requant_output);

  std::ofstream report(path);
  if (!report) {
    throw std::runtime_error("Failed to write FC2 logits smoke report: " + path);
  }

  report << "{\n";
  report << "  \"report_language\": \"zh-CN\",\n";
  report << "  \"stage\": \"10-O-runtime-fc2-logits-smoke\",\n";
  report << "  \"status\": \"success\",\n";
  report << "  \"model_name\": \"TinyCNN\",\n";
  report << "  \"numeric_execution_performed\": true,\n";
  report << "  \"full_inference_ready\": false,\n";
  report << "  \"activation_calibration_ready\": false,\n";
  report << "  \"bias_ready\": false,\n";
  report << "  \"temporary_activation_contract\": true,\n";
  report << "  \"op_name\": \"fc1_relu_requant_to_fc2_logits_smoke\",\n";
  report << "  \"input_generation\": \"value=((index*17 + salt*31) % 127) - 63\",\n";
  report << "  \"input_salt\": " << input_salt << ",\n";
  report << "  \"requantization\": {\n";
  report << "    \"method\": \"temporary_relu_divide_clamp\",\n";
  report << "    \"divisor\": " << requant_divisor << ",\n";
  report << "    \"zero_point\": 0,\n";
  report << "    \"clamp_min\": 0,\n";
  report << "    \"clamp_max\": 127,\n";
  report << "    \"rounding\": \"floor_integer_division\",\n";
  report << "    \"note\": \"沿用阶段 10 内部临时后处理规则；真实部署需要 quant-tool 提供 activation calibration 和 scale。\"\n";
  report << "  },\n";
  report << "  \"fc1_weight_tensor\": \"classifier.1.weight\",\n";
  report << "  \"fc1_weight_shape\": " << shape_to_json(fc1.shape) << ",\n";
  report << "  \"fc2_weight_tensor\": \"classifier.3.weight\",\n";
  report << "  \"fc2_weight_shape\": " << shape_to_json(fc2.shape) << ",\n";
  report << "  \"fc1_output\": {\n";
  report << "    \"shape\": [1, 64],\n";
  report << "    \"dtype\": \"int32_accumulator\",\n";
  report << "    \"count\": " << fc1_output.size() << ",\n";
  report << "    \"first_values\": " << int32_values_to_json(fc1_output, output_sample_count) << ",\n";
  report << "    \"min\": " << vector_min(fc1_output) << ",\n";
  report << "    \"max\": " << vector_max(fc1_output) << ",\n";
  report << "    \"checksum\": " << vector_checksum(fc1_output) << "\n";
  report << "  },\n";
  report << "  \"fc1_requant_output\": {\n";
  report << "    \"shape\": [1, 64],\n";
  report << "    \"dtype\": \"int8_activation_temporary\",\n";
  report << "    \"count\": " << fc1_requant_output.size() << ",\n";
  report << "    \"first_values\": " << int8_values_to_json(fc1_requant_output, output_sample_count) << ",\n";
  report << "    \"min\": " << tensor_min(fc1_requant_output) << ",\n";
  report << "    \"max\": " << tensor_max(fc1_requant_output) << ",\n";
  report << "    \"checksum\": " << tensor_checksum(fc1_requant_output) << "\n";
  report << "  },\n";
  report << "  \"logits_output\": {\n";
  report << "    \"shape\": [1, 10],\n";
  report << "    \"dtype\": \"int32_accumulator\",\n";
  report << "    \"count\": " << logits_output.size() << ",\n";
  report << "    \"first_values\": " << int32_values_to_json(logits_output, output_sample_count) << ",\n";
  report << "    \"min\": " << vector_min(logits_output) << ",\n";
  report << "    \"max\": " << vector_max(logits_output) << ",\n";
  report << "    \"checksum\": " << vector_checksum(logits_output) << "\n";
  report << "  },\n";
  report << "  \"checks\": {\n";
  report << "    \"fc1_output_ready\": true,\n";
  report << "    \"fc1_requant_temporary_contract_declared\": true,\n";
  report << "    \"fc2_numeric_executed\": true,\n";
  report << "    \"logits_shape_ready\": true,\n";
  report << "    \"activation_calibration_ready\": false,\n";
  report << "    \"bias_ready\": false,\n";
  report << "    \"full_inference_ready\": false\n";
  report << "  },\n";
  report << "  \"blocking_items\": [\n";
  report << "    \"当前 activation 仍来自临时 requantization，不是 quant-tool 真实 activation calibration 结果。\",\n";
  report << "    \"尚未处理 Conv/Gemm bias。\",\n";
  report << "    \"尚未处理 BN fusion 或 Runtime BN。\",\n";
  report << "    \"尚未做 INT8 Runtime 输出与 FP32/ONNX Runtime 输出对齐。\"\n";
  report << "  ],\n";
  report << "  \"note\": \"本报告证明 C++ Runtime 能将 FC1 输出经 ReLU/临时 requant 后接入真实 FC2 int8 权重并生成 logits；它是阶段 10 内部工程契约 smoke，不代表真实量化精度或完整推理。\"\n";
  report << "}\n";
}

// ===== 阶段 13-B：真实 INT8 完整前向 =====
namespace {

std::vector<int32_t> read_int32_le_file(const std::string& path) {
  std::ifstream input(path, std::ios::binary);
  if (!input) {
    throw std::runtime_error("Failed to open int32 bin: " + path);
  }
  input.seekg(0, std::ios::end);
  const std::streamoff size = input.tellg();
  if (size < 0 || size % 4 != 0) {
    throw std::runtime_error("Bad int32 bin size: " + path);
  }
  input.seekg(0, std::ios::beg);
  std::vector<int32_t> data(static_cast<size_t>(size / 4));
  if (!data.empty()) {
    input.read(reinterpret_cast<char*>(data.data()), size);
  }
  if (!input) {
    throw std::runtime_error("Failed to read int32 bin: " + path);
  }
  return data;
}

// 从 JSON 中按 key 抽取数组里的对象字符串（generalize 自 extract_tensor_objects）。
std::vector<std::string> extract_array_objects(const std::string& json, const std::string& key) {
  const std::string needle = "\"" + key + "\"";
  const size_t key_pos = json.find(needle);
  if (key_pos == std::string::npos) {
    return {};
  }
  const size_t array_start = json.find('[', key_pos);
  if (array_start == std::string::npos) {
    return {};
  }
  const size_t array_end = find_matching_bracket(json, array_start);

  std::vector<std::string> objects;
  bool in_string = false;
  bool escaped = false;
  int depth = 0;
  size_t object_start = std::string::npos;
  for (size_t i = array_start + 1; i < array_end; ++i) {
    const char c = json[i];
    if (in_string) {
      if (escaped) {
        escaped = false;
      } else if (c == '\\') {
        escaped = true;
      } else if (c == '"') {
        in_string = false;
      }
      continue;
    }
    if (c == '"') {
      in_string = true;
    } else if (c == '{') {
      if (depth == 0) {
        object_start = i;
      }
      ++depth;
    } else if (c == '}') {
      --depth;
      if (depth == 0 && object_start != std::string::npos) {
        objects.push_back(json.substr(object_start, i - object_start + 1));
        object_start = std::string::npos;
      }
    }
  }
  return objects;
}

std::vector<QuantBiasInfo> parse_biases(const std::string& json, const std::vector<int32_t>& bias_blob) {
  std::vector<QuantBiasInfo> biases;
  for (const std::string& object : extract_array_objects(json, "biases")) {
    QuantBiasInfo bias;
    bias.name = get_string_field(object, "name");
    bias.source_node = get_string_field(object, "source_node");
    bias.data_type = get_string_field(object, "data_type", "int32");
    bias.shape = get_shape_field(object);
    bias.scale = get_double_field(object, "scale", false, 0.0);
    bias.input_scale = get_double_field(object, "input_scale", false, 0.0);
    bias.weight_scale = get_double_field(object, "weight_scale", false, 0.0);
    bias.zero_point = static_cast<int>(get_int_field(object, "zero_point", false, 0));
    bias.offset_bytes = get_int_field(object, "offset_bytes");
    bias.size_bytes = get_int_field(object, "size_bytes");
    if (bias.data_type != "int32") {
      throw std::runtime_error("13-B 需要 int32 bias，但 bias " + bias.name + " 类型为 " + bias.data_type);
    }
    if (bias.offset_bytes % 4 != 0 || bias.size_bytes % 4 != 0) {
      throw std::runtime_error("Bias offset/size 不是 4 字节对齐: " + bias.name);
    }
    const int64_t start = bias.offset_bytes / 4;
    const int64_t count = bias.size_bytes / 4;
    if (start < 0 || count <= 0 || start + count > static_cast<int64_t>(bias_blob.size())) {
      throw std::runtime_error("Bias range exceeds int32_bias.bin: " + bias.name);
    }
    bias.data.assign(bias_blob.begin() + start, bias_blob.begin() + start + count);
    biases.push_back(std::move(bias));
  }
  return biases;
}

std::vector<RequantInfo> parse_requantization(const std::string& json) {
  std::vector<RequantInfo> requants;
  for (const std::string& object : extract_array_objects(json, "requantization")) {
    RequantInfo info;
    info.op = get_string_field(object, "op");
    info.op_type = get_string_field(object, "op_type");
    info.input_scale = get_double_field(object, "input_scale", false, 0.0);
    info.weight_scale = get_double_field(object, "weight_scale", false, 0.0);
    info.accumulator_scale = get_double_field(object, "accumulator_scale", false, 0.0);
    info.output_scale = get_double_field(object, "output_scale", false, 0.0);
    info.multiplier = get_double_field(object, "multiplier", false, 0.0);
    info.saturate = get_string_field(object, "saturate");
    requants.push_back(std::move(info));
  }
  return requants;
}

const QuantBiasInfo& find_bias(const std::vector<QuantBiasInfo>& biases, const std::string& name) {
  for (const QuantBiasInfo& bias : biases) {
    if (bias.name == name) {
      return bias;
    }
  }
  throw std::runtime_error("Missing bias for inference: " + name);
}

const RequantInfo& find_requant(const std::vector<RequantInfo>& requants, const std::string& op) {
  for (const RequantInfo& info : requants) {
    if (info.op == op) {
      return info;
    }
  }
  throw std::runtime_error("Missing requant for inference: " + op);
}

void add_bias_per_channel(std::vector<int32_t>& acc, const std::vector<int32_t>& bias, int channels, int spatial) {
  if (static_cast<int>(bias.size()) != channels) {
    throw std::runtime_error("Conv bias length mismatch");
  }
  for (int c = 0; c < channels; ++c) {
    const int32_t b = bias[static_cast<size_t>(c)];
    for (int s = 0; s < spatial; ++s) {
      acc[static_cast<size_t>(c) * spatial + s] += b;
    }
  }
}

void add_bias_vector(std::vector<int32_t>& acc, const std::vector<int32_t>& bias) {
  if (acc.size() != bias.size()) {
    throw std::runtime_error("Gemm bias length mismatch");
  }
  for (size_t i = 0; i < acc.size(); ++i) {
    acc[i] += bias[i];
  }
}

// int32 accumulator(已加 bias) -> ReLU -> 用真实 multiplier 重量化 -> clamp 到 [0,127]。
std::vector<int8_t> requant_relu_clamp_i8(const std::vector<int32_t>& acc, double multiplier) {
  std::vector<int8_t> out(acc.size(), 0);
  for (size_t i = 0; i < acc.size(); ++i) {
    double scaled = std::round(static_cast<double>(acc[i]) * multiplier);
    if (scaled < 0.0) {
      scaled = 0.0;  // ReLU
    }
    if (scaled > 127.0) {
      scaled = 127.0;
    }
    out[i] = static_cast<int8_t>(static_cast<int>(scaled));
  }
  return out;
}

std::string double_list_to_json(const std::vector<double>& values) {
  std::ostringstream out;
  out << "[";
  for (size_t i = 0; i < values.size(); ++i) {
    if (i > 0) {
      out << ", ";
    }
    out << values[i];
  }
  out << "]";
  return out.str();
}

int argmax_double(const std::vector<double>& values) {
  if (values.empty()) {
    return -1;
  }
  return static_cast<int>(std::max_element(values.begin(), values.end()) - values.begin());
}

}  // namespace

void write_int8_inference_report(
    const std::string& path,
    const QuantArtifacts& artifacts,
    const std::string& params_path,
    const std::string& input_i8_path,
    const std::string& bias_bin_path,
    int sample_count) {
  const std::string json = read_text_file(params_path);
  const std::vector<int32_t> bias_blob = read_int32_le_file(bias_bin_path);
  const std::vector<QuantBiasInfo> biases = parse_biases(json, bias_blob);
  const std::vector<RequantInfo> requants = parse_requantization(json);
  const std::vector<int8_t> input_blob = read_binary_file(input_i8_path);

  // TinyCNN 固定结构（与各阶段 smoke 一致）。
  const QuantTensorInfo& conv1_w = find_tensor(artifacts, "onnx::Conv_30");
  const QuantTensorInfo& conv2_w = find_tensor(artifacts, "onnx::Conv_33");
  const QuantTensorInfo& fc1_w = find_tensor(artifacts, "classifier.1.weight");
  const QuantTensorInfo& fc2_w = find_tensor(artifacts, "classifier.3.weight");
  const QuantBiasInfo& conv1_b = find_bias(biases, "onnx::Conv_31");
  const QuantBiasInfo& conv2_b = find_bias(biases, "onnx::Conv_34");
  const QuantBiasInfo& fc1_b = find_bias(biases, "classifier.1.bias");
  const QuantBiasInfo& fc2_b = find_bias(biases, "classifier.3.bias");
  const RequantInfo& rq_conv1 = find_requant(requants, "/features/features.0/Conv");
  const RequantInfo& rq_conv2 = find_requant(requants, "/features/features.4/Conv");
  const RequantInfo& rq_fc1 = find_requant(requants, "/classifier/classifier.1/Gemm");
  const RequantInfo& rq_fc2 = find_requant(requants, "/classifier/classifier.3/Gemm");

  const int elements_per_sample = 3 * 32 * 32;
  const int available = static_cast<int>(input_blob.size() / elements_per_sample);
  const int total = sample_count > 0 ? std::min(sample_count, available) : available;
  if (total <= 0) {
    throw std::runtime_error("input_i8.bin 中样本数为 0");
  }
  const double logits_dequant_scale = rq_fc2.accumulator_scale;

  struct SampleOut {
    std::vector<int32_t> logits_i32;
    std::vector<double> logits_f;
    int argmax = -1;
  };
  std::vector<SampleOut> outputs;
  outputs.reserve(static_cast<size_t>(total));
  int64_t combined_logits_checksum = 0;

  for (int s = 0; s < total; ++s) {
    const std::vector<int8_t> input(
        input_blob.begin() + static_cast<size_t>(s) * elements_per_sample,
        input_blob.begin() + static_cast<size_t>(s + 1) * elements_per_sample);

    std::vector<int32_t> conv1_acc = run_conv2d_same_nchw(conv1_w, input, 1, 3, 32, 32);
    add_bias_per_channel(conv1_acc, conv1_b.data, 16, 32 * 32);
    const std::vector<int8_t> conv1_i8 = requant_relu_clamp_i8(conv1_acc, rq_conv1.multiplier);
    const std::vector<int8_t> pool1 = maxpool2d_2x2_stride2_nchw_i8(conv1_i8, 1, 16, 32, 32);

    std::vector<int32_t> conv2_acc = run_conv2d_same_nchw(conv2_w, pool1, 1, 16, 16, 16);
    add_bias_per_channel(conv2_acc, conv2_b.data, 32, 16 * 16);
    const std::vector<int8_t> conv2_i8 = requant_relu_clamp_i8(conv2_acc, rq_conv2.multiplier);
    const std::vector<int8_t> pool2 = maxpool2d_2x2_stride2_nchw_i8(conv2_i8, 1, 32, 16, 16);

    // pool2 [32,8,8] flatten -> [2048]（NCHW 行优先即 flatten 顺序）。
    std::vector<int32_t> fc1_acc = run_gemm_single_batch(fc1_w, pool2);
    add_bias_vector(fc1_acc, fc1_b.data);
    const std::vector<int8_t> fc1_i8 = requant_relu_clamp_i8(fc1_acc, rq_fc1.multiplier);

    std::vector<int32_t> fc2_acc = run_gemm_single_batch(fc2_w, fc1_i8);
    add_bias_vector(fc2_acc, fc2_b.data);

    SampleOut out;
    out.logits_i32 = fc2_acc;
    out.logits_f.resize(fc2_acc.size());
    for (size_t j = 0; j < fc2_acc.size(); ++j) {
      out.logits_f[j] = static_cast<double>(fc2_acc[j]) * logits_dequant_scale;
    }
    out.argmax = argmax_double(out.logits_f);
    combined_logits_checksum += vector_checksum(fc2_acc);
    outputs.push_back(std::move(out));
  }

  std::ofstream report(path);
  if (!report) {
    throw std::runtime_error("Failed to write int8 inference report: " + path);
  }
  report << "{\n";
  report << "  \"report_language\": \"zh-CN\",\n";
  report << "  \"stage\": \"13-B-int8-full-inference\",\n";
  report << "  \"status\": \"success\",\n";
  report << "  \"sample_count\": " << total << ",\n";
  report << "  \"logits_dim\": 10,\n";
  report << "  \"input_scale\": " << rq_conv1.input_scale << ",\n";
  report << "  \"logits_dequant_scale\": " << logits_dequant_scale << ",\n";
  report << "  \"requant_multipliers\": {\n";
  report << "    \"conv1\": " << rq_conv1.multiplier << ",\n";
  report << "    \"conv2\": " << rq_conv2.multiplier << ",\n";
  report << "    \"fc1\": " << rq_fc1.multiplier << "\n";
  report << "  },\n";
  report << "  \"combined_logits_checksum\": " << combined_logits_checksum << ",\n";
  report << "  \"note\": \"本报告由 C++ Runtime 用 v2 quant_params（真实 activation scale、int32 bias、requant multiplier）跑完整 TinyCNN INT8 前向得到，不再使用阶段 10 的临时 requant 规则。\",\n";
  report << "  \"samples\": [\n";
  for (int s = 0; s < total; ++s) {
    const SampleOut& out = outputs[static_cast<size_t>(s)];
    report << "    {\n";
    report << "      \"index\": " << s << ",\n";
    report << "      \"argmax\": " << out.argmax << ",\n";
    report << "      \"logits_int32\": " << int32_values_to_json(out.logits_i32, 10) << ",\n";
    report << "      \"logits_float\": " << double_list_to_json(out.logits_f) << "\n";
    report << "    }" << (s + 1 == total ? "\n" : ",\n");
  }
  report << "  ]\n";
  report << "}\n";
}
