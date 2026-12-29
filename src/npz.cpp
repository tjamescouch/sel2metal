#include "npz.hpp"

#include <zlib.h>
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#ifndef _WIN32
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif
#ifdef __APPLE__
#include <dispatch/dispatch.h>
#include <malloc/malloc.h>
#endif

namespace sel2metal {
namespace {

inline void apple_nocache_path(const std::string& path) {
#ifdef __APPLE__
  int fd = ::open(path.c_str(), O_RDONLY);
  if (fd >= 0) {
    (void)::fcntl(fd, F_NOCACHE, 1);
    ::close(fd);
  }
#else
  (void)path;
#endif
}

inline void apple_release_malloc_pressure() {
#ifdef __APPLE__
  malloc_zone_pressure_relief(nullptr, 0);
#endif
}

uint16_t read_u16_le(const uint8_t* p) {
  return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}

uint32_t read_u32_le(const uint8_t* p) {
  return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
         (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}

uint64_t read_u64_le(const uint8_t* p) {
  return static_cast<uint64_t>(read_u32_le(p)) |
         (static_cast<uint64_t>(read_u32_le(p + 4)) << 32);
}

void push_u16_le(std::vector<uint8_t>& b, uint16_t v) {
  b.push_back(static_cast<uint8_t>(v & 0xFF));
  b.push_back(static_cast<uint8_t>((v >> 8) & 0xFF));
}

void push_u32_le(std::vector<uint8_t>& b, uint32_t v) {
  for (int i = 0; i < 4; ++i) b.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xFF));
}

void push_u64_le(std::vector<uint8_t>& b, uint64_t v) {
  for (int i = 0; i < 8; ++i) b.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xFF));
}

std::vector<uint8_t> build_npy_header_descr(const std::vector<int64_t>& shape, const char* descr) {
  std::string shape_str = "(";
  for (size_t i = 0; i < shape.size(); ++i) {
    if (i > 0) shape_str += ", ";
    shape_str += std::to_string(shape[i]);
    if (shape.size() == 1) shape_str += ",";
  }
  shape_str += ")";
  std::string hdr = std::string("{'descr': '") + descr + "', 'fortran_order': False, 'shape': " + shape_str + ", }";
  size_t total_hdr = 10 + hdr.size() + 1;
  size_t pad = (64 - (total_hdr % 64)) % 64;
  hdr.append(pad, ' ');
  hdr.push_back('\n');

  std::vector<uint8_t> out = {0x93, 'N', 'U', 'M', 'P', 'Y', 1, 0};
  push_u16_le(out, static_cast<uint16_t>(hdr.size()));
  out.insert(out.end(), hdr.begin(), hdr.end());
  return out;
}

std::vector<uint8_t> build_npy_header_f64(const std::vector<int64_t>& shape) {
  return build_npy_header_descr(shape, "<f8");
}

uint32_t crc32_chunked(uLong crc, const uint8_t* ptr, size_t nbytes) {
  constexpr size_t kMaxChunk = 1U << 28; // 256 MiB chunks so uInt never overflows
  size_t done = 0;
  while (done < nbytes) {
    size_t blk = std::min(kMaxChunk, nbytes - done);
    crc = crc32(crc, ptr + done, static_cast<uInt>(blk));
    done += blk;
  }
  return static_cast<uint32_t>(crc);
}

inline double bf16_bits_to_f64(uint16_t u16) {
  uint32_t u32 = static_cast<uint32_t>(u16) << 16;
  float f = 0.0f;
  std::memcpy(&f, &u32, sizeof(float));
  return static_cast<double>(f);
}

inline double f16_bits_to_f64(uint16_t h) {
  uint32_t sign = static_cast<uint32_t>(h & 0x8000U) << 16;
  uint32_t exp = (h >> 10) & 0x1FU;
  uint32_t mant = h & 0x03FFU;
  uint32_t fbits = 0;
  if (exp == 0) {
    if (mant == 0) {
      fbits = sign;
    } else {
      exp = 1;
      while ((mant & 0x0400U) == 0) {
        mant <<= 1;
        --exp;
      }
      mant &= 0x03FFU;
      fbits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
  } else if (exp == 31) {
    fbits = sign | 0x7F800000U | (mant << 13);
  } else {
    fbits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
  }
  float f = 0.0f;
  std::memcpy(&f, &fbits, sizeof(float));
  return static_cast<double>(f);
}

void decode_f32_le_to_f64(const uint8_t* src, double* dst, size_t count) {
  if (count == 0) return;
#if defined(__APPLE__) && !defined(SEL2METAL_PORTABLE)
  if ((reinterpret_cast<uintptr_t>(src) & 3U) == 0 && count >= 262144) {
    const float* fp = reinterpret_cast<const float*>(src);
    constexpr size_t kChunk = 131072;
    const size_t n_chunks = (count + kChunk - 1) / kChunk;
    dispatch_apply(n_chunks, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t c) {
      size_t off = c * kChunk;
      size_t end = std::min(count, off + kChunk);
      for (size_t i = off; i < end; ++i) {
        dst[i] = static_cast<double>(fp[i]);
      }
    });
    return;
  }
#endif
  if ((reinterpret_cast<uintptr_t>(src) & 3U) == 0) {
    const float* fp = reinterpret_cast<const float*>(src);
    for (size_t i = 0; i < count; ++i) dst[i] = static_cast<double>(fp[i]);
    return;
  }
  for (size_t i = 0; i < count; ++i) {
    uint32_t bits = read_u32_le(src + i * 4);
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(float));
    dst[i] = static_cast<double>(f);
  }
}

void decode_bf16_le_to_f64(const uint8_t* src, double* dst, size_t count) {
  if (count == 0) return;
#if defined(__APPLE__) && !defined(SEL2METAL_PORTABLE)
  if (count >= 262144) {
    constexpr size_t kChunk = 131072;
    const size_t n_chunks = (count + kChunk - 1) / kChunk;
    dispatch_apply(n_chunks, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t c) {
      size_t off = c * kChunk;
      size_t end = std::min(count, off + kChunk);
      for (size_t i = off; i < end; ++i) {
        dst[i] = bf16_bits_to_f64(read_u16_le(src + i * 2));
      }
    });
    return;
  }
#endif
  for (size_t i = 0; i < count; ++i) {
    dst[i] = bf16_bits_to_f64(read_u16_le(src + i * 2));
  }
}

void decode_f16_le_to_f64(const uint8_t* src, double* dst, size_t count) {
  if (count == 0) return;
#if defined(__APPLE__) && !defined(SEL2METAL_PORTABLE)
  if (count >= 262144) {
    constexpr size_t kChunk = 131072;
    const size_t n_chunks = (count + kChunk - 1) / kChunk;
    dispatch_apply(n_chunks, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t c) {
      size_t off = c * kChunk;
      size_t end = std::min(count, off + kChunk);
      for (size_t i = off; i < end; ++i) {
        dst[i] = f16_bits_to_f64(read_u16_le(src + i * 2));
      }
    });
    return;
  }
#endif
  for (size_t i = 0; i < count; ++i) {
    dst[i] = f16_bits_to_f64(read_u16_le(src + i * 2));
  }
}

bool looks_like_safetensors(const uint8_t* data, size_t size, const std::string& path) {
  if (path.size() >= 12 && path.substr(path.size() - 12) == ".safetensors") return true;
  if (size < 10) return false;
  if (data[0] == 0x93 && std::memcmp(data + 1, "NUMPY", 5) == 0) return false;
  if (read_u32_le(data) == 0x04034b50U) return false;
  uint64_t hdr_len = read_u64_le(data);
  if (hdr_len < 2 || hdr_len > (128ULL << 20) || 8 + hdr_len > size) return false;
  size_t p = 8;
  while (p < 8 + hdr_len && (data[p] == ' ' || data[p] == '\t' || data[p] == '\r' || data[p] == '\n')) ++p;
  return p < 8 + hdr_len && data[p] == '{';
}

struct MiniJson {
  const char* s;
  size_t n;
  size_t i = 0;
  const std::string& label;

  void ws() {
    while (i < n && (s[i] == ' ' || s[i] == '\t' || s[i] == '\r' || s[i] == '\n')) ++i;
  }
  char peek() {
    ws();
    if (i >= n) throw std::runtime_error(label + ": unexpected EOF in safetensors JSON header");
    return s[i];
  }
  void expect(char c) {
    char got = peek();
    if (got != c) {
      throw std::runtime_error(label + ": expected '" + std::string(1, c) + "' in safetensors JSON header");
    }
    ++i;
  }
  std::string str() {
    expect('"');
    std::string out;
    while (i < n) {
      char c = s[i++];
      if (c == '"') return out;
      if (c == '\\') {
        if (i >= n) break;
        char e = s[i++];
        if (e == '"' || e == '\\' || e == '/') out.push_back(e);
        else if (e == 'n') out.push_back('\n');
        else if (e == 't') out.push_back('\t');
        else if (e == 'r') out.push_back('\r');
        else if (e == 'u' && i + 4 <= n) i += 4;
        else out.push_back(e);
      } else {
        out.push_back(c);
      }
    }
    throw std::runtime_error(label + ": unterminated string in safetensors JSON header");
  }
  int64_t int_val() {
    ws();
    size_t start = i;
    if (i < n && s[i] == '-') ++i;
    while (i < n && s[i] >= '0' && s[i] <= '9') ++i;
    if (i == start) throw std::runtime_error(label + ": expected integer in safetensors JSON header");
    return std::stoll(std::string(s + start, i - start));
  }
  uint64_t uint_val() {
    ws();
    size_t start = i;
    while (i < n && s[i] >= '0' && s[i] <= '9') ++i;
    if (i == start) throw std::runtime_error(label + ": expected uint64 in safetensors JSON header");
    return std::stoull(std::string(s + start, i - start));
  }
  void skip_value() {
    char c = peek();
    if (c == '"') {
      (void)str();
    } else if (c == '{') {
      ++i;
      if (peek() == '}') { ++i; return; }
      while (true) {
        (void)str();
        expect(':');
        skip_value();
        char sep = peek();
        if (sep == '}') { ++i; break; }
        expect(',');
      }
    } else if (c == '[') {
      ++i;
      if (peek() == ']') { ++i; return; }
      while (true) {
        skip_value();
        char sep = peek();
        if (sep == ']') { ++i; break; }
        expect(',');
      }
    } else {
      while (i < n && s[i] != ',' && s[i] != '}' && s[i] != ']' &&
             s[i] != ' ' && s[i] != '\t' && s[i] != '\r' && s[i] != '\n') {
        ++i;
      }
    }
  }
};

DataMap parse_safetensors_bytes(const uint8_t* data, size_t size, const std::string& label) {
  if (size < 8) throw std::runtime_error(label + ": truncated .safetensors header");
  uint64_t hdr_len = read_u64_le(data);
  if (hdr_len > size - 8) throw std::runtime_error(label + ": corrupt .safetensors header length");
  const uint8_t* body = data + 8 + hdr_len;
  const size_t body_sz = size - 8 - static_cast<size_t>(hdr_len);

  MiniJson jp{reinterpret_cast<const char*>(data + 8), static_cast<size_t>(hdr_len), 0, label};
  DataMap out;
  jp.expect('{');
  if (jp.peek() == '}') return out;
  while (true) {
    std::string key = jp.str();
    jp.expect(':');
    if (key == "__metadata__") {
      jp.skip_value();
    } else {
      jp.expect('{');
      std::string dtype;
      std::vector<int64_t> shape;
      uint64_t off_begin = 0, off_end = 0;
      bool has_offsets = false;
      if (jp.peek() != '}') {
        while (true) {
          std::string fk = jp.str();
          jp.expect(':');
          if (fk == "dtype") {
            dtype = jp.str();
          } else if (fk == "shape") {
            jp.expect('[');
            if (jp.peek() != ']') {
              while (true) {
                shape.push_back(jp.int_val());
                if (jp.peek() == ']') break;
                jp.expect(',');
              }
            }
            jp.expect(']');
          } else if (fk == "data_offsets") {
            jp.expect('[');
            off_begin = jp.uint_val();
            jp.expect(',');
            off_end = jp.uint_val();
            jp.expect(']');
            has_offsets = true;
          } else {
            jp.skip_value();
          }
          if (jp.peek() == '}') break;
          jp.expect(',');
        }
      }
      jp.expect('}');
      if (!has_offsets || off_end < off_begin || off_end > body_sz) {
        throw std::runtime_error(label + ": invalid data_offsets for tensor '" + key + "'");
      }
      TensorData td;
      td.shape = std::move(shape);
      size_t count = td.numel();
      size_t nbytes = static_cast<size_t>(off_end - off_begin);
      const uint8_t* ptr = body + off_begin;
      td.values.resize(count);
      if (dtype == "F64") {
        if (nbytes < count * 8) throw std::runtime_error(label + ": truncated F64 tensor " + key);
        std::memcpy(td.values.data(), ptr, count * 8);
      } else if (dtype == "F32") {
        if (nbytes < count * 4) throw std::runtime_error(label + ": truncated F32 tensor " + key);
        decode_f32_le_to_f64(ptr, td.values.data(), count);
      } else if (dtype == "BF16") {
        if (nbytes < count * 2) throw std::runtime_error(label + ": truncated BF16 tensor " + key);
        decode_bf16_le_to_f64(ptr, td.values.data(), count);
      } else if (dtype == "F16") {
        if (nbytes < count * 2) throw std::runtime_error(label + ": truncated F16 tensor " + key);
        decode_f16_le_to_f64(ptr, td.values.data(), count);
      } else if (dtype == "I64") {
        if (nbytes < count * 8) throw std::runtime_error(label + ": truncated I64 tensor " + key);
        for (size_t k = 0; k < count; ++k) {
          int64_t v = static_cast<int64_t>(read_u64_le(ptr + k * 8));
          td.values[k] = static_cast<double>(v);
        }
      } else if (dtype == "I32") {
        if (nbytes < count * 4) throw std::runtime_error(label + ": truncated I32 tensor " + key);
        for (size_t k = 0; k < count; ++k) {
          int32_t v = static_cast<int32_t>(read_u32_le(ptr + k * 4));
          td.values[k] = static_cast<double>(v);
        }
      } else if (dtype == "I16") {
        if (nbytes < count * 2) throw std::runtime_error(label + ": truncated I16 tensor " + key);
        for (size_t k = 0; k < count; ++k) {
          int16_t v = static_cast<int16_t>(read_u16_le(ptr + k * 2));
          td.values[k] = static_cast<double>(v);
        }
      } else if (dtype == "U16") {
        if (nbytes < count * 2) throw std::runtime_error(label + ": truncated U16 tensor " + key);
        for (size_t k = 0; k < count; ++k) td.values[k] = static_cast<double>(read_u16_le(ptr + k * 2));
      } else if (dtype == "U8" || dtype == "BOOL") {
        if (nbytes < count) throw std::runtime_error(label + ": truncated U8/BOOL tensor " + key);
        for (size_t k = 0; k < count; ++k) td.values[k] = static_cast<double>(ptr[k]);
      } else if (dtype == "I8") {
        if (nbytes < count) throw std::runtime_error(label + ": truncated I8 tensor " + key);
        for (size_t k = 0; k < count; ++k) td.values[k] = static_cast<double>(static_cast<int8_t>(ptr[k]));
      } else {
        throw std::runtime_error(label + ": unsupported safetensors dtype '" + dtype + "' on " + key);
      }
      out[std::move(key)] = std::move(td);
    }
    if (jp.peek() == '}') break;
    jp.expect(',');
  }
  return out;
}

}  // namespace

TensorData parse_npy_bytes(const uint8_t* data, size_t size, const std::string& label) {
  if (size < 10 || data[0] != 0x93 || std::memcmp(data + 1, "NUMPY", 5) != 0) {
    throw std::runtime_error(label + ": invalid .npy magic header");
  }
  uint8_t major = data[6];
  size_t hdr_offset = (major == 1) ? 10 : 12;
  if (size < hdr_offset) throw std::runtime_error(label + ": truncated .npy header");
  size_t hdr_len = (major == 1) ? read_u16_le(data + 8) : read_u32_le(data + 8);
  if (hdr_offset + hdr_len > size) throw std::runtime_error(label + ": corrupt .npy header length");
  std::string hdr(reinterpret_cast<const char*>(data + hdr_offset), hdr_len);

  if (hdr.find("'fortran_order': True") != std::string::npos) {
    throw std::runtime_error(label + ": Fortran-order .npy arrays are not supported; use C-order");
  }

  auto dpos = hdr.find("'descr'");
  if (dpos == std::string::npos) throw std::runtime_error(label + ": missing 'descr' in .npy");
  auto q1 = hdr.find('\'', dpos + 7);
  auto q2 = (q1 == std::string::npos) ? std::string::npos : hdr.find('\'', q1 + 1);
  if (q2 == std::string::npos) throw std::runtime_error(label + ": malformed 'descr'");
  std::string descr = hdr.substr(q1 + 1, q2 - q1 - 1);

  auto spos = hdr.find("'shape'");
  auto p1 = (spos == std::string::npos) ? std::string::npos : hdr.find('(', spos);
  auto p2 = (p1 == std::string::npos) ? std::string::npos : hdr.find(')', p1);
  if (p2 == std::string::npos) throw std::runtime_error(label + ": malformed 'shape' in .npy");
  std::string sh_body = hdr.substr(p1 + 1, p2 - p1 - 1);

  TensorData out;
  size_t cur = 0;
  while (cur < sh_body.size()) {
    while (cur < sh_body.size() && (sh_body[cur] == ' ' || sh_body[cur] == ',')) ++cur;
    if (cur >= sh_body.size()) break;
    size_t end = cur;
    while (end < sh_body.size() && sh_body[end] >= '0' && sh_body[end] <= '9') ++end;
    if (end == cur) throw std::runtime_error(label + ": non-integer dimension in .npy shape");
    out.shape.push_back(std::stoll(sh_body.substr(cur, end - cur)));
    cur = end;
  }

  size_t count = out.numel();
  const uint8_t* payload = data + hdr_offset + hdr_len;
  size_t avail = size - (hdr_offset + hdr_len);
  out.values.resize(count);

  if (descr == "<f8" || descr == "=f8") {
    if (avail < count * 8) throw std::runtime_error(label + ": truncated <f8 payload");
    std::memcpy(out.values.data(), payload, count * 8);
  } else if (descr == "<f4" || descr == "=f4") {
    if (avail < count * 4) throw std::runtime_error(label + ": truncated <f4 payload");
    decode_f32_le_to_f64(payload, out.values.data(), count);
  } else if (descr == "<f2" || descr == "=f2") {
    if (avail < count * 2) throw std::runtime_error(label + ": truncated <f2 payload");
    decode_f16_le_to_f64(payload, out.values.data(), count);
  } else if (descr == "<i8" || descr == "=i8") {
    if (avail < count * 8) throw std::runtime_error(label + ": truncated <i8 payload");
    const int64_t* ip = reinterpret_cast<const int64_t*>(payload);
    for (size_t i = 0; i < count; ++i) out.values[i] = static_cast<double>(ip[i]);
  } else if (descr == "<i4" || descr == "=i4") {
    if (avail < count * 4) throw std::runtime_error(label + ": truncated <i4 payload");
    const int32_t* ip = reinterpret_cast<const int32_t*>(payload);
    for (size_t i = 0; i < count; ++i) out.values[i] = static_cast<double>(ip[i]);
  } else if (descr == "<u2" || descr == "=u2") {
    if (avail < count * 2) throw std::runtime_error(label + ": truncated <u2 payload");
    const uint16_t* up = reinterpret_cast<const uint16_t*>(payload);
    for (size_t i = 0; i < count; ++i) out.values[i] = static_cast<double>(up[i]);
  } else if (descr == "|u1" || descr == "|b1" || descr == "<u1") {
    if (avail < count) throw std::runtime_error(label + ": truncated |u1 payload");
    for (size_t i = 0; i < count; ++i) out.values[i] = static_cast<double>(payload[i]);
  } else {
    throw std::runtime_error(label + ": unsupported .npy dtype '" + descr + "'");
  }
  return out;
}

DataMap load_bytes_archive(const uint8_t* buf, size_t buf_sz, const std::string& path);

DataMap load_data_file(const std::string& path) {
#ifndef _WIN32
  int fd = ::open(path.c_str(), O_RDONLY);
  if (fd >= 0) {
    struct stat st{};
    if (::fstat(fd, &st) == 0 && st.st_size > 0 && S_ISREG(st.st_mode)) {
      const size_t file_sz = static_cast<size_t>(st.st_size);
      void* mapped = ::mmap(nullptr, file_sz, PROT_READ, MAP_PRIVATE, fd, 0);
      if (mapped != MAP_FAILED) {
#ifdef MADV_SEQUENTIAL
        (void)::madvise(mapped, file_sz, MADV_SEQUENTIAL);
#endif
        struct MmapGuard {
          void* p;
          size_t sz;
          int f;
          ~MmapGuard() {
            ::munmap(p, sz);
            ::close(f);
          }
        } guard{mapped, file_sz, fd};
        return load_bytes_archive(static_cast<const uint8_t*>(mapped), file_sz, path);
      }
    }
    ::close(fd);
  }
#endif
  std::ifstream ifs(path, std::ios::binary | std::ios::ate);
  if (!ifs) throw std::runtime_error("cannot open data file: " + path);
  std::streamoff file_sz = ifs.tellg();

  // Stream multi-GiB .npz archives entry-by-entry so we don't hold a duplicate 10.5 GiB raw file buffer!
  if (file_sz > (32LL << 20)) {
    apple_nocache_path(path);
    uint8_t magic[6] = {0};
    ifs.seekg(0, std::ios::beg);
    ifs.read(reinterpret_cast<char*>(magic), 6);
    if (!(ifs && magic[0] == 0x93 && std::memcmp(magic + 1, "NUMPY", 5) == 0)) {
      const size_t tail_sz = static_cast<size_t>(std::min<std::streamoff>(file_sz, 65600));
      const uint64_t tail_off = static_cast<uint64_t>(file_sz) - tail_sz;
      std::vector<uint8_t> tail(tail_sz);
      ifs.seekg(static_cast<std::streamoff>(tail_off), std::ios::beg);
      if (!ifs.read(reinterpret_cast<char*>(tail.data()), static_cast<std::streamsize>(tail_sz))) {
        throw std::runtime_error("failed reading .npz tail: " + path);
      }
      long eocd = -1;
      for (long i = static_cast<long>(tail.size()) - 22; i >= 0; --i) {
        if (read_u32_le(tail.data() + i) == 0x06054b50U) {
          eocd = i;
          break;
        }
      }
      if (eocd < 0) throw std::runtime_error(path + ": not a valid .npz ZIP archive");
      uint64_t num_entries = read_u16_le(tail.data() + eocd + 10);
      uint64_t cd_offset = read_u32_le(tail.data() + eocd + 16);
      if (eocd >= 20 && read_u32_le(tail.data() + eocd - 20) == 0x07064b50U) {
        uint64_t z64_off = read_u64_le(tail.data() + eocd - 12);
        uint8_t z64_hdr[56];
        ifs.seekg(static_cast<std::streamoff>(z64_off), std::ios::beg);
        if (!ifs.read(reinterpret_cast<char*>(z64_hdr), 56) || read_u32_le(z64_hdr) != 0x06064b50U) {
          throw std::runtime_error(path + ": corrupt ZIP64 end of central directory");
        }
        num_entries = read_u64_le(z64_hdr + 32);
        cd_offset = read_u64_le(z64_hdr + 48);
      }
      tail.clear();
      tail.shrink_to_fit();

      const uint64_t cd_bytes = static_cast<uint64_t>(file_sz) - cd_offset;
      std::vector<uint8_t> cd_buf(static_cast<size_t>(cd_bytes));
      ifs.seekg(static_cast<std::streamoff>(cd_offset), std::ios::beg);
      if (!ifs.read(reinterpret_cast<char*>(cd_buf.data()), static_cast<std::streamsize>(cd_bytes))) {
        throw std::runtime_error("failed reading .npz central directory: " + path);
      }

      DataMap out;
      std::vector<uint8_t> entry_buf;
      size_t pos = 0;
      for (uint64_t e = 0; e < num_entries; ++e) {
        if (pos + 46 > cd_buf.size() || read_u32_le(cd_buf.data() + pos) != 0x02014b50U) {
          throw std::runtime_error(path + ": corrupt ZIP central directory");
        }
        uint16_t method = read_u16_le(cd_buf.data() + pos + 10);
        uint32_t comp32 = read_u32_le(cd_buf.data() + pos + 20);
        uint32_t uncomp32 = read_u32_le(cd_buf.data() + pos + 24);
        uint16_t name_len = read_u16_le(cd_buf.data() + pos + 28);
        uint16_t extra_len = read_u16_le(cd_buf.data() + pos + 30);
        uint16_t comment_len = read_u16_le(cd_buf.data() + pos + 32);
        uint32_t lfh32 = read_u32_le(cd_buf.data() + pos + 42);
        if (pos + 46 + name_len + extra_len + comment_len > cd_buf.size()) {
          throw std::runtime_error(path + ": truncated ZIP central directory entry");
        }
        std::string entry_name(reinterpret_cast<const char*>(cd_buf.data() + pos + 46), name_len);
        uint64_t comp_size = comp32;
        uint64_t uncomp_size = uncomp32;
        uint64_t lfh_offset = lfh32;
        if (uncomp32 == 0xFFFFFFFFU || comp32 == 0xFFFFFFFFU || lfh32 == 0xFFFFFFFFU) {
          size_t ex_pos = pos + 46 + name_len;
          size_t ex_end = ex_pos + extra_len;
          while (ex_pos + 4 <= ex_end) {
            uint16_t ex_id = read_u16_le(cd_buf.data() + ex_pos);
            uint16_t ex_sz = read_u16_le(cd_buf.data() + ex_pos + 2);
            ex_pos += 4;
            if (ex_pos + ex_sz > ex_end) break;
            if (ex_id == 0x0001U) {
              size_t fld = ex_pos;
              if (uncomp32 == 0xFFFFFFFFU && fld + 8 <= ex_pos + ex_sz) {
                uncomp_size = read_u64_le(cd_buf.data() + fld);
                fld += 8;
              }
              if (comp32 == 0xFFFFFFFFU && fld + 8 <= ex_pos + ex_sz) {
                comp_size = read_u64_le(cd_buf.data() + fld);
                fld += 8;
              }
              if (lfh32 == 0xFFFFFFFFU && fld + 8 <= ex_pos + ex_sz) {
                lfh_offset = read_u64_le(cd_buf.data() + fld);
                fld += 8;
              }
              break;
            }
            ex_pos += ex_sz;
          }
        }
        pos += 46 + name_len + extra_len + comment_len;

        uint8_t lfh_hdr[30];
        ifs.seekg(static_cast<std::streamoff>(lfh_offset), std::ios::beg);
        if (!ifs.read(reinterpret_cast<char*>(lfh_hdr), 30) || read_u32_le(lfh_hdr) != 0x04034b50U) {
          throw std::runtime_error(path + ": corrupt ZIP local file header");
        }
        uint16_t l_name = read_u16_le(lfh_hdr + 26);
        uint16_t l_extra = read_u16_le(lfh_hdr + 28);
        uint64_t data_off = lfh_offset + 30 + l_name + l_extra;

        entry_buf.resize(static_cast<size_t>(comp_size));
        ifs.seekg(static_cast<std::streamoff>(data_off), std::ios::beg);
        if (comp_size > 0 &&
            !ifs.read(reinterpret_cast<char*>(entry_buf.data()), static_cast<std::streamsize>(comp_size))) {
          throw std::runtime_error(path + ": truncated ZIP entry " + entry_name);
        }

        std::string key = entry_name;
        if (key.size() > 4 && key.substr(key.size() - 4) == ".npy") {
          key.resize(key.size() - 4);
        }
        if (method == 0) {
          out[key] = parse_npy_bytes(entry_buf.data(), static_cast<size_t>(uncomp_size), path + ":" + entry_name);
        } else if (method == 8) {
          std::vector<uint8_t> raw(static_cast<size_t>(uncomp_size));
          z_stream zs{};
          zs.next_in = const_cast<Bytef*>(entry_buf.data());
          zs.avail_in = static_cast<uInt>(comp_size);
          zs.next_out = raw.data();
          zs.avail_out = static_cast<uInt>(uncomp_size);
          if (inflateInit2(&zs, -MAX_WBITS) != Z_OK) {
            throw std::runtime_error(path + ": zlib inflateInit2 failed");
          }
          int ret = inflate(&zs, Z_FINISH);
          inflateEnd(&zs);
          if (ret != Z_STREAM_END) {
            throw std::runtime_error(path + ": zlib inflate failed on " + entry_name);
          }
          out[key] = parse_npy_bytes(raw.data(), raw.size(), path + ":" + entry_name);
        } else {
          throw std::runtime_error(path + ": unsupported ZIP compression method on " + entry_name);
        }
      }
      return out;
    }
  }
  std::vector<uint8_t> buf;
  if (file_sz > 0) {
    ifs.seekg(0, std::ios::beg);
    buf.resize(static_cast<size_t>(file_sz));
    if (!ifs.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(file_sz))) {
      throw std::runtime_error("failed reading data file: " + path);
    }
  } else {
    ifs.clear();
    ifs.seekg(0, std::ios::beg);
    buf.assign((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
  }
  if (buf.size() >= 6 && buf[0] == 0x93 && std::memcmp(buf.data() + 1, "NUMPY", 5) == 0) {
    DataMap m;
    m["data"] = parse_npy_bytes(buf.data(), buf.size(), path);
    return m;
  }
  return load_bytes_archive(buf.data(), buf.size(), path);
}

DataMap load_bytes_archive(const uint8_t* raw_ptr, size_t raw_sz, const std::string& path) {
  if (raw_sz >= 6 && raw_ptr[0] == 0x93 && std::memcmp(raw_ptr + 1, "NUMPY", 5) == 0) {
    DataMap m;
    m["data"] = parse_npy_bytes(raw_ptr, raw_sz, path);
    return m;
  }
  if (looks_like_safetensors(raw_ptr, raw_sz, path)) {
    return parse_safetensors_bytes(raw_ptr, raw_sz, path);
  }
  struct SpanView {
    const uint8_t* ptr;
    size_t sz;
    const uint8_t* data() const { return ptr; }
    size_t size() const { return sz; }
    uint8_t operator[](size_t i) const { return ptr[i]; }
  } buf{raw_ptr, raw_sz};

  // Parse ZIP central directory at end of .npz archive (handles both stored and deflated entries)
  if (buf.size() < 22) throw std::runtime_error(path + ": file too small to be .npz or .npy");
  long eocd = -1;
  for (long i = static_cast<long>(buf.size()) - 22;
       i >= std::max<long>(0, static_cast<long>(buf.size()) - 65557); --i) {
    if (read_u32_le(buf.data() + i) == 0x06054b50U) {
      eocd = i;
      break;
    }
  }
  if (eocd < 0) throw std::runtime_error(path + ": not a valid .npz ZIP archive");
  uint64_t num_entries = read_u16_le(buf.data() + eocd + 10);
  uint64_t cd_offset = read_u32_le(buf.data() + eocd + 16);
  if (eocd >= 20 && read_u32_le(buf.data() + eocd - 20) == 0x07064b50U) {
    uint64_t z64_off = read_u64_le(buf.data() + eocd - 12);
    if (z64_off + 56 > buf.size() || read_u32_le(buf.data() + z64_off) != 0x06064b50U) {
      throw std::runtime_error(path + ": corrupt ZIP64 end of central directory");
    }
    num_entries = read_u64_le(buf.data() + z64_off + 32);
    cd_offset = read_u64_le(buf.data() + z64_off + 48);
  }

  DataMap out;
  size_t pos = static_cast<size_t>(cd_offset);
  for (uint64_t e = 0; e < num_entries; ++e) {
    if (pos + 46 > buf.size() || read_u32_le(buf.data() + pos) != 0x02014b50U) {
      throw std::runtime_error(path + ": corrupt ZIP central directory");
    }
    uint16_t method = read_u16_le(buf.data() + pos + 10);
    uint32_t comp32 = read_u32_le(buf.data() + pos + 20);
    uint32_t uncomp32 = read_u32_le(buf.data() + pos + 24);
    uint16_t name_len = read_u16_le(buf.data() + pos + 28);
    uint16_t extra_len = read_u16_le(buf.data() + pos + 30);
    uint16_t comment_len = read_u16_le(buf.data() + pos + 32);
    uint32_t lfh32 = read_u32_le(buf.data() + pos + 42);
    if (pos + 46 + name_len + extra_len + comment_len > buf.size()) {
      throw std::runtime_error(path + ": truncated ZIP central directory entry");
    }
    std::string entry_name(reinterpret_cast<const char*>(buf.data() + pos + 46), name_len);
    uint64_t comp_size = comp32;
    uint64_t uncomp_size = uncomp32;
    uint64_t lfh_offset = lfh32;
    if (uncomp32 == 0xFFFFFFFFU || comp32 == 0xFFFFFFFFU || lfh32 == 0xFFFFFFFFU) {
      size_t ex_pos = pos + 46 + name_len;
      size_t ex_end = ex_pos + extra_len;
      while (ex_pos + 4 <= ex_end) {
        uint16_t ex_id = read_u16_le(buf.data() + ex_pos);
        uint16_t ex_sz = read_u16_le(buf.data() + ex_pos + 2);
        ex_pos += 4;
        if (ex_pos + ex_sz > ex_end) break;
        if (ex_id == 0x0001U) {
          size_t fld = ex_pos;
          if (uncomp32 == 0xFFFFFFFFU && fld + 8 <= ex_pos + ex_sz) {
            uncomp_size = read_u64_le(buf.data() + fld);
            fld += 8;
          }
          if (comp32 == 0xFFFFFFFFU && fld + 8 <= ex_pos + ex_sz) {
            comp_size = read_u64_le(buf.data() + fld);
            fld += 8;
          }
          if (lfh32 == 0xFFFFFFFFU && fld + 8 <= ex_pos + ex_sz) {
            lfh_offset = read_u64_le(buf.data() + fld);
            fld += 8;
          }
          break;
        }
        ex_pos += ex_sz;
      }
    }
    pos += 46 + name_len + extra_len + comment_len;

    if (lfh_offset + 30 > buf.size() || read_u32_le(buf.data() + lfh_offset) != 0x04034b50U) {
      throw std::runtime_error(path + ": corrupt ZIP local file header");
    }
    uint16_t l_name = read_u16_le(buf.data() + lfh_offset + 26);
    uint16_t l_extra = read_u16_le(buf.data() + lfh_offset + 28);
    size_t data_off = static_cast<size_t>(lfh_offset) + 30 + l_name + l_extra;
    if (data_off + comp_size > buf.size()) {
      throw std::runtime_error(path + ": truncated ZIP entry " + entry_name);
    }

    std::string key = entry_name;
    if (key.size() > 4 && key.substr(key.size() - 4) == ".npy") {
      key.resize(key.size() - 4);
    }

    if (method == 0) {
      out[key] = parse_npy_bytes(buf.data() + data_off, static_cast<size_t>(uncomp_size), path + ":" + entry_name);
    } else if (method == 8) {
      std::vector<uint8_t> raw(static_cast<size_t>(uncomp_size));
      z_stream zs{};
      zs.next_in = const_cast<Bytef*>(buf.data() + data_off);
      zs.avail_in = static_cast<uInt>(comp_size);
      zs.next_out = raw.data();
      zs.avail_out = static_cast<uInt>(uncomp_size);
      if (inflateInit2(&zs, -MAX_WBITS) != Z_OK) {
        throw std::runtime_error(path + ": zlib inflateInit2 failed");
      }
      int ret = inflate(&zs, Z_FINISH);
      inflateEnd(&zs);
      if (ret != Z_STREAM_END) {
        throw std::runtime_error(path + ": zlib inflate failed on " + entry_name);
      }
      out[key] = parse_npy_bytes(raw.data(), raw.size(), path + ":" + entry_name);
    } else {
      throw std::runtime_error(path + ": unsupported ZIP compression method on " + entry_name);
    }
  }
  return out;
}

void write_npz_uncompressed(const std::string& path, const DataMap& tensors) {
  std::ofstream ofs(path, std::ios::binary);
  if (!ofs) throw std::runtime_error("cannot write .npz file: " + path);

  struct CdRec {
    std::string name;
    uint32_t crc;
    uint64_t size;
    uint64_t offset;
  };
  std::vector<CdRec> cds;
  cds.reserve(tensors.size());
  std::vector<uint8_t> lfh;
  lfh.reserve(256);
  uint64_t written = 0;
  bool any_zip64 = false;

  for (const auto& [k, t] : tensors) {
    std::string fname = k + ".npy";
    std::vector<uint8_t> npy_hdr = build_npy_header_f64(t.shape);
    const size_t raw_bytes = t.values.size() * sizeof(double);
    const uint64_t npy_size64 = static_cast<uint64_t>(npy_hdr.size()) + raw_bytes;

    uLong c0 = crc32_chunked(crc32(0L, Z_NULL, 0), npy_hdr.data(), npy_hdr.size());
    uint32_t crc =
        crc32_chunked(c0, reinterpret_cast<const uint8_t*>(t.values.data()), raw_bytes);
    uint64_t offset64 = written;
    bool lfh_z64 = (npy_size64 >= 0xFFFFFFFFULL);
    if (lfh_z64 || offset64 >= 0xFFFFFFFFULL) any_zip64 = true;

    lfh.clear();
    push_u32_le(lfh, 0x04034b50U);
    push_u16_le(lfh, lfh_z64 ? 45 : 20);
    push_u16_le(lfh, 0);
    push_u16_le(lfh, 0);
    push_u16_le(lfh, 0);
    push_u16_le(lfh, 0);
    push_u32_le(lfh, crc);
    push_u32_le(lfh, lfh_z64 ? 0xFFFFFFFFU : static_cast<uint32_t>(npy_size64));
    push_u32_le(lfh, lfh_z64 ? 0xFFFFFFFFU : static_cast<uint32_t>(npy_size64));
    push_u16_le(lfh, static_cast<uint16_t>(fname.size()));
    push_u16_le(lfh, lfh_z64 ? 20 : 0);
    lfh.insert(lfh.end(), fname.begin(), fname.end());
    if (lfh_z64) {
      push_u16_le(lfh, 0x0001U);
      push_u16_le(lfh, 16);
      push_u64_le(lfh, npy_size64);
      push_u64_le(lfh, npy_size64);
    }

    ofs.write(reinterpret_cast<const char*>(lfh.data()), static_cast<std::streamsize>(lfh.size()));
    ofs.write(reinterpret_cast<const char*>(npy_hdr.data()),
              static_cast<std::streamsize>(npy_hdr.size()));
    if (raw_bytes > 0) {
      ofs.write(reinterpret_cast<const char*>(t.values.data()),
                static_cast<std::streamsize>(raw_bytes));
    }
    written += lfh.size() + npy_size64;
    cds.push_back(CdRec{fname, crc, npy_size64, offset64});
  }

  uint64_t cd_start64 = written;
  if (cd_start64 >= 0xFFFFFFFFULL || cds.size() >= 0xFFFFU) any_zip64 = true;
  std::vector<uint8_t> tail;
  tail.reserve(cds.size() * 80 + 128);
  std::vector<uint8_t> cd_extra;
  for (const auto& c : cds) {
    bool sz_z64 = (c.size >= 0xFFFFFFFFULL);
    bool off_z64 = (c.offset >= 0xFFFFFFFFULL);
    cd_extra.clear();
    if (sz_z64 || off_z64) {
      uint16_t payload_len = (sz_z64 ? 16 : 0) + (off_z64 ? 8 : 0);
      push_u16_le(cd_extra, 0x0001U);
      push_u16_le(cd_extra, payload_len);
      if (sz_z64) {
        push_u64_le(cd_extra, c.size);
        push_u64_le(cd_extra, c.size);
      }
      if (off_z64) {
        push_u64_le(cd_extra, c.offset);
      }
    }
    uint16_t ver = (sz_z64 || off_z64) ? 45 : 20;
    push_u32_le(tail, 0x02014b50U);
    push_u16_le(tail, ver);
    push_u16_le(tail, ver);
    push_u16_le(tail, 0);
    push_u16_le(tail, 0);
    push_u16_le(tail, 0);
    push_u16_le(tail, 0);
    push_u32_le(tail, c.crc);
    push_u32_le(tail, sz_z64 ? 0xFFFFFFFFU : static_cast<uint32_t>(c.size));
    push_u32_le(tail, sz_z64 ? 0xFFFFFFFFU : static_cast<uint32_t>(c.size));
    push_u16_le(tail, static_cast<uint16_t>(c.name.size()));
    push_u16_le(tail, static_cast<uint16_t>(cd_extra.size()));
    push_u16_le(tail, 0);
    push_u16_le(tail, 0);
    push_u16_le(tail, 0);
    push_u32_le(tail, 0);
    push_u32_le(tail, off_z64 ? 0xFFFFFFFFU : static_cast<uint32_t>(c.offset));
    tail.insert(tail.end(), c.name.begin(), c.name.end());
    tail.insert(tail.end(), cd_extra.begin(), cd_extra.end());
  }
  uint64_t cd_size64 = tail.size();
  if (cd_size64 >= 0xFFFFFFFFULL) any_zip64 = true;

  if (any_zip64) {
    uint64_t z64_eocd_off = cd_start64 + cd_size64;
    push_u32_le(tail, 0x06064b50U);
    push_u64_le(tail, 44);
    push_u16_le(tail, 45);
    push_u16_le(tail, 45);
    push_u32_le(tail, 0);
    push_u32_le(tail, 0);
    push_u64_le(tail, cds.size());
    push_u64_le(tail, cds.size());
    push_u64_le(tail, cd_size64);
    push_u64_le(tail, cd_start64);
    push_u32_le(tail, 0x07064b50U);
    push_u32_le(tail, 0);
    push_u64_le(tail, z64_eocd_off);
    push_u32_le(tail, 1);
  }

  uint16_t eocd_cnt = (cds.size() >= 0xFFFFU) ? 0xFFFFU : static_cast<uint16_t>(cds.size());
  uint32_t eocd_sz = (cd_size64 >= 0xFFFFFFFFULL) ? 0xFFFFFFFFU : static_cast<uint32_t>(cd_size64);
  uint32_t eocd_off = (cd_start64 >= 0xFFFFFFFFULL) ? 0xFFFFFFFFU : static_cast<uint32_t>(cd_start64);
  push_u32_le(tail, 0x06054b50U);
  push_u16_le(tail, 0);
  push_u16_le(tail, 0);
  push_u16_le(tail, eocd_cnt);
  push_u16_le(tail, eocd_cnt);
  push_u32_le(tail, eocd_sz);
  push_u32_le(tail, eocd_off);
  push_u16_le(tail, 0);

  ofs.write(reinterpret_cast<const char*>(tail.data()), static_cast<std::streamsize>(tail.size()));
  if (!ofs) throw std::runtime_error("failed writing .npz file: " + path);
}

void write_npz_uncompressed_destructive(const std::string& path, DataMap& tensors, bool as_f32_large) {
  FILE* fp = std::fopen(path.c_str(), "wb");
  if (!fp) throw std::runtime_error("cannot write .npz file: " + path);
#ifdef __APPLE__
  (void)::fcntl(::fileno(fp), F_NOCACHE, 1);
#endif

  struct CdRec {
    std::string name;
    uint32_t crc;
    uint64_t size;
    uint64_t offset;
  };
  std::vector<CdRec> cds;
  cds.reserve(tensors.size());
  std::vector<uint8_t> lfh;
  lfh.reserve(256);
  std::vector<float> f32_chunk;
  uint64_t written = 0;
  bool any_zip64 = false;
  size_t freed_large = 0;

  for (auto& [k, t] : tensors) {
    std::string fname = k + ".npy";
    const bool write_f32 = as_f32_large && t.values.size() >= 1024;
    std::vector<uint8_t> npy_hdr = build_npy_header_descr(t.shape, write_f32 ? "<f4" : "<f8");
    const size_t elem_sz = write_f32 ? sizeof(float) : sizeof(double);
    const size_t raw_bytes = t.values.size() * elem_sz;
    const uint64_t npy_size64 = static_cast<uint64_t>(npy_hdr.size()) + raw_bytes;

    uLong c0 = crc32_chunked(crc32(0L, Z_NULL, 0), npy_hdr.data(), npy_hdr.size());
    uint32_t crc = 0;
    if (write_f32) {
      f32_chunk.resize(t.values.size());
      for (size_t i = 0; i < t.values.size(); ++i) {
        f32_chunk[i] = static_cast<float>(t.values[i]);
      }
      crc = crc32_chunked(c0, reinterpret_cast<const uint8_t*>(f32_chunk.data()), raw_bytes);
    } else {
      crc = crc32_chunked(c0, reinterpret_cast<const uint8_t*>(t.values.data()), raw_bytes);
    }

    uint64_t offset64 = written;
    bool lfh_z64 = (npy_size64 >= 0xFFFFFFFFULL);
    if (lfh_z64 || offset64 >= 0xFFFFFFFFULL) any_zip64 = true;

    lfh.clear();
    push_u32_le(lfh, 0x04034b50U);
    push_u16_le(lfh, lfh_z64 ? 45 : 20);
    push_u16_le(lfh, 0);
    push_u16_le(lfh, 0);
    push_u16_le(lfh, 0);
    push_u16_le(lfh, 0);
    push_u32_le(lfh, crc);
    push_u32_le(lfh, lfh_z64 ? 0xFFFFFFFFU : static_cast<uint32_t>(npy_size64));
    push_u32_le(lfh, lfh_z64 ? 0xFFFFFFFFU : static_cast<uint32_t>(npy_size64));
    push_u16_le(lfh, static_cast<uint16_t>(fname.size()));
    push_u16_le(lfh, lfh_z64 ? 20 : 0);
    lfh.insert(lfh.end(), fname.begin(), fname.end());
    if (lfh_z64) {
      push_u16_le(lfh, 0x0001U);
      push_u16_le(lfh, 16);
      push_u64_le(lfh, npy_size64);
      push_u64_le(lfh, npy_size64);
    }

    if (std::fwrite(lfh.data(), 1, lfh.size(), fp) != lfh.size() ||
        std::fwrite(npy_hdr.data(), 1, npy_hdr.size(), fp) != npy_hdr.size()) {
      std::fclose(fp);
      throw std::runtime_error("failed writing .npz header: " + path);
    }
    if (raw_bytes > 0) {
      const void* raw_ptr = write_f32 ? static_cast<const void*>(f32_chunk.data())
                                      : static_cast<const void*>(t.values.data());
      if (std::fwrite(raw_ptr, 1, raw_bytes, fp) != raw_bytes) {
        std::fclose(fp);
        throw std::runtime_error("failed writing .npz payload: " + path);
      }
    }
    const bool was_large = t.values.size() >= 65536;
    t.values.clear();
    t.values.shrink_to_fit();
    f32_chunk.clear();
    f32_chunk.shrink_to_fit();
    if (was_large && (++freed_large % 12 == 0)) {
      apple_release_malloc_pressure();
    }
    written += lfh.size() + npy_size64;
    cds.push_back(CdRec{fname, crc, npy_size64, offset64});
  }
  tensors.clear();
  apple_release_malloc_pressure();

  uint64_t cd_start64 = written;
  if (cd_start64 >= 0xFFFFFFFFULL || cds.size() >= 0xFFFFU) any_zip64 = true;
  std::vector<uint8_t> tail;
  tail.reserve(cds.size() * 80 + 128);
  std::vector<uint8_t> cd_extra;
  for (const auto& c : cds) {
    bool sz_z64 = (c.size >= 0xFFFFFFFFULL);
    bool off_z64 = (c.offset >= 0xFFFFFFFFULL);
    cd_extra.clear();
    if (sz_z64 || off_z64) {
      uint16_t payload_len = (sz_z64 ? 16 : 0) + (off_z64 ? 8 : 0);
      push_u16_le(cd_extra, 0x0001U);
      push_u16_le(cd_extra, payload_len);
      if (sz_z64) {
        push_u64_le(cd_extra, c.size);
        push_u64_le(cd_extra, c.size);
      }
      if (off_z64) push_u64_le(cd_extra, c.offset);
    }
    uint16_t ver = (sz_z64 || off_z64) ? 45 : 20;
    push_u32_le(tail, 0x02014b50U);
    push_u16_le(tail, ver);
    push_u16_le(tail, ver);
    push_u16_le(tail, 0);
    push_u16_le(tail, 0);
    push_u16_le(tail, 0);
    push_u16_le(tail, 0);
    push_u32_le(tail, c.crc);
    push_u32_le(tail, sz_z64 ? 0xFFFFFFFFU : static_cast<uint32_t>(c.size));
    push_u32_le(tail, sz_z64 ? 0xFFFFFFFFU : static_cast<uint32_t>(c.size));
    push_u16_le(tail, static_cast<uint16_t>(c.name.size()));
    push_u16_le(tail, static_cast<uint16_t>(cd_extra.size()));
    push_u16_le(tail, 0);
    push_u16_le(tail, 0);
    push_u16_le(tail, 0);
    push_u32_le(tail, 0);
    push_u32_le(tail, off_z64 ? 0xFFFFFFFFU : static_cast<uint32_t>(c.offset));
    tail.insert(tail.end(), c.name.begin(), c.name.end());
    tail.insert(tail.end(), cd_extra.begin(), cd_extra.end());
  }
  uint64_t cd_size64 = tail.size();
  if (cd_size64 >= 0xFFFFFFFFULL) any_zip64 = true;
  if (any_zip64) {
    uint64_t z64_eocd_off = cd_start64 + cd_size64;
    push_u32_le(tail, 0x06064b50U);
    push_u64_le(tail, 44);
    push_u16_le(tail, 45);
    push_u16_le(tail, 45);
    push_u32_le(tail, 0);
    push_u32_le(tail, 0);
    push_u64_le(tail, cds.size());
    push_u64_le(tail, cds.size());
    push_u64_le(tail, cd_size64);
    push_u64_le(tail, cd_start64);
    push_u32_le(tail, 0x07064b50U);
    push_u32_le(tail, 0);
    push_u64_le(tail, z64_eocd_off);
    push_u32_le(tail, 1);
  }
  uint16_t eocd_cnt = (cds.size() >= 0xFFFFU) ? 0xFFFFU : static_cast<uint16_t>(cds.size());
  uint32_t eocd_sz = (cd_size64 >= 0xFFFFFFFFULL) ? 0xFFFFFFFFU : static_cast<uint32_t>(cd_size64);
  uint32_t eocd_off = (cd_start64 >= 0xFFFFFFFFULL) ? 0xFFFFFFFFU : static_cast<uint32_t>(cd_start64);
  push_u32_le(tail, 0x06054b50U);
  push_u16_le(tail, 0);
  push_u16_le(tail, 0);
  push_u16_le(tail, eocd_cnt);
  push_u16_le(tail, eocd_cnt);
  push_u32_le(tail, eocd_sz);
  push_u32_le(tail, eocd_off);
  push_u16_le(tail, 0);

  bool ok = (std::fwrite(tail.data(), 1, tail.size(), fp) == tail.size());
  std::fclose(fp);
  if (!ok) throw std::runtime_error("failed writing .npz footer: " + path);
}

}  // namespace sel2metal
