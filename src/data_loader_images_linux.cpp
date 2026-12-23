#include "data_loader.hpp"
#include "ast.hpp"

#include <filesystem>
#include <string>
#include <utility>
#include <vector>

namespace sel2metal::detail {

namespace fs = std::filesystem;

std::pair<TensorData, TensorData> decode_images_platform(
    const std::vector<std::pair<int, fs::path>>&,
    int,
    int,
    const std::string&) {
  throw RefuseError(
      "images(): macOS ImageIO image decoding is unavailable on this platform (supply preprocessed .npz data)");
}

}  // namespace sel2metal::detail
