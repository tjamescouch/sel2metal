#pragma once
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace sel2metal {

struct TensorData {
  std::vector<int64_t> shape;  // empty = scalar ()
  std::vector<double> values;  // row-major float64 values

  size_t numel() const {
    size_t n = 1;
    for (int64_t d : shape) n *= static_cast<size_t>(d);
    return n;
  }
};

using DataMap = std::unordered_map<std::string, TensorData>;

TensorData parse_npy_bytes(const uint8_t* data, size_t size, const std::string& label = "<npy>");
DataMap load_data_file(const std::string& path);
void write_npz_uncompressed(const std::string& path, const DataMap& tensors);
void write_npz_uncompressed_destructive(const std::string& path, DataMap& tensors, bool as_f32_large = false);

}  // namespace sel2metal
