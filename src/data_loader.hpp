#pragma once
#include "npz.hpp"
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace sel2metal {

struct CorpusData {
  std::string level = "char"; // "char" or "word"
  std::vector<std::string> vocab;
  std::vector<int32_t> ids;
};

// Auto-discovers a local `sel` checkout ($SEL_REPO, ../selection-calculus/sel, ../sel,
// ~/dev/selection-calculus/sel). Returns empty string if not present.
std::string discover_sel_repo();

// Resolves `rel_or_abs` against `base_dir` (and optional `fallback_dir` or $SEL2METAL_DATA_DIR)
// when relative.
std::string resolve_data_path(const std::string& base_dir, const std::string& rel_or_abs,
                              const std::string& fallback_dir = "");

// Reads and tokenizes a UTF-8 text file at character ("char") or word ("word") level.
CorpusData load_text_corpus(const std::string& path, const std::string& level = "char");

// Resolves a named corpus (e.g. "tinyshakespeare", "tinystories") from base_dir, fallback_dir,
// $SEL_CACHE, or ~/.cache/sel/<name>.txt, and tokenizes it.
CorpusData load_named_corpus(const std::string& name, const std::string& base_dir,
                             const std::string& level = "char",
                             const std::string& fallback_dir = "");

// Reads a CSV table into an [N, C] float64 TensorData (encoding non-numeric columns as sorted
// 0-based integer category codes, matching sel.data.read_csv).
TensorData load_csv_table(const std::string& path);

// Reads an image directory (with optional sorted class subdirectories) using macOS
// ImageIO + CoreGraphics, resizing bilinearly when target_w/target_h > 0 and normalizing pixels
// to [0, 1]. Returns {images_tensor, labels_tensor}.
std::pair<TensorData, TensorData> load_images_dataset(const std::string& dir_path,
                                                      int target_w = 0,
                                                      int target_h = 0,
                                                      const std::string& mode = "");

}  // namespace sel2metal
