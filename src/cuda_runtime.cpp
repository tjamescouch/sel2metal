#include "cuda_runtime.hpp"

#include <cuda.h>
#include <nvrtc.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace sel2metal {

namespace {

struct Df64Host {
  float hi;
  float lo;
};

inline Df64Host double_to_df64(double d) {
  if (!std::isfinite(d)) {
    return Df64Host{static_cast<float>(d), 0.0f};
  }
  float hi = static_cast<float>(d);
  float lo = static_cast<float>(d - static_cast<double>(hi));
  return Df64Host{hi, lo};
}

inline double df64_to_double(Df64Host v) {
  return static_cast<double>(v.hi) + static_cast<double>(v.lo);
}

void check_cu(CUresult res, const char* what) {
  if (res == CUDA_SUCCESS) return;
  const char* err_name = nullptr;
  const char* err_str = nullptr;
  cuGetErrorName(res, &err_name);
  cuGetErrorString(res, &err_str);
  std::string msg = std::string(what) + " failed: " +
                    (err_name ? err_name : "CUresult") + " (" +
                    (err_str ? err_str : std::to_string(static_cast<int>(res))) + ")";
  throw std::runtime_error(msg);
}

void check_nvrtc(nvrtcResult res, const char* what) {
  if (res == NVRTC_SUCCESS) return;
  throw std::runtime_error(std::string(what) + " failed: " + nvrtcGetErrorString(res));
}

struct CudaDeviceState {
  bool available = false;
  CUdevice device = 0;
  CUcontext context = nullptr;
  int cc_major = 0;
  int cc_minor = 0;
  std::string name = "unavailable";
};

CudaDeviceState& shared_cuda_state() {
  static CudaDeviceState s_state = []() {
    CudaDeviceState st;
    if (cuInit(0) != CUDA_SUCCESS) {
      st.name = "unavailable (cuInit failed)";
      return st;
    }
    int count = 0;
    if (cuDeviceGetCount(&count) != CUDA_SUCCESS || count <= 0) {
      st.name = "unavailable (no CUDA device)";
      return st;
    }
    if (cuDeviceGet(&st.device, 0) != CUDA_SUCCESS) {
      st.name = "unavailable (cuDeviceGet failed)";
      return st;
    }
    char raw_name[256] = {0};
    if (cuDeviceGetName(raw_name, sizeof(raw_name) - 1, st.device) == CUDA_SUCCESS) {
      st.name = raw_name;
    } else {
      st.name = "NVIDIA CUDA GPU";
    }
    cuDeviceGetAttribute(&st.cc_major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, st.device);
    cuDeviceGetAttribute(&st.cc_minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, st.device);
    if (cuDevicePrimaryCtxRetain(&st.context, st.device) != CUDA_SUCCESS || !st.context) {
      st.name = "unavailable (cuDevicePrimaryCtxRetain failed)";
      return st;
    }
    if (cuCtxSetCurrent(st.context) != CUDA_SUCCESS) {
      st.name = "unavailable (cuCtxSetCurrent failed)";
      return st;
    }
    st.available = true;
    return st;
  }();
  if (s_state.available) {
    cuCtxSetCurrent(s_state.context);
  }
  return s_state;
}

size_t elem_bytes_for(Precision prec) {
  if (prec == Precision::F32) return sizeof(float);
  if (prec == Precision::DF64) return sizeof(Df64Host);
  return sizeof(double);
}

struct OwnedCudaAlloc {
  CUdeviceptr ptr = 0;
  size_t bytes = 0;
  OwnedCudaAlloc() = default;
  explicit OwnedCudaAlloc(size_t nbytes) : bytes(std::max<size_t>(16, nbytes)) {
    check_cu(cuMemAlloc(&ptr, bytes), "cuMemAlloc");
    if (bytes <= 65536) {
      check_cu(cuMemsetD8(ptr, 0, bytes), "cuMemsetD8");
    }
  }
  ~OwnedCudaAlloc() {
    if (ptr != 0) {
      cuMemFree(ptr);
      ptr = 0;
    }
  }
  OwnedCudaAlloc(const OwnedCudaAlloc&) = delete;
  OwnedCudaAlloc& operator=(const OwnedCudaAlloc&) = delete;
  OwnedCudaAlloc(OwnedCudaAlloc&& o) noexcept : ptr(o.ptr), bytes(o.bytes) {
    o.ptr = 0;
    o.bytes = 0;
  }
  OwnedCudaAlloc& operator=(OwnedCudaAlloc&& o) noexcept {
    if (this != &o) {
      if (ptr != 0) cuMemFree(ptr);
      ptr = o.ptr;
      bytes = o.bytes;
      o.ptr = 0;
      o.bytes = 0;
    }
    return *this;
  }
};

void write_host_ptr_to_cuda(CUdeviceptr dst_base,
                            size_t dst_elem_offset,
                            Precision prec,
                            const double* src,
                            size_t count) {
  if (count == 0) return;
  const size_t eb = elem_bytes_for(prec);
  CUdeviceptr dst = dst_base + static_cast<CUdeviceptr>(dst_elem_offset * eb);
  if (prec == Precision::F64) {
    check_cu(cuMemcpyHtoD(dst, src, count * sizeof(double)), "cuMemcpyHtoD(F64)");
  } else if (prec == Precision::F32) {
    std::vector<float> tmp(count);
    for (size_t i = 0; i < count; ++i) tmp[i] = static_cast<float>(src[i]);
    check_cu(cuMemcpyHtoD(dst, tmp.data(), count * sizeof(float)), "cuMemcpyHtoD(F32)");
  } else {
    std::vector<Df64Host> tmp(count);
    for (size_t i = 0; i < count; ++i) tmp[i] = double_to_df64(src[i]);
    check_cu(cuMemcpyHtoD(dst, tmp.data(), count * sizeof(Df64Host)), "cuMemcpyHtoD(DF64)");
  }
}

void write_host_to_cuda(CUdeviceptr dst, Precision prec, const std::vector<double>& src) {
  write_host_ptr_to_cuda(dst, 0, prec, src.data(), src.size());
}

void read_cuda_to_host_ptr(CUdeviceptr src, Precision prec, double* dst, size_t count) {
  if (count == 0) return;
  if (prec == Precision::F64) {
    check_cu(cuMemcpyDtoH(dst, src, count * sizeof(double)), "cuMemcpyDtoH(F64)");
  } else if (prec == Precision::F32) {
    std::vector<float> tmp(count);
    check_cu(cuMemcpyDtoH(tmp.data(), src, count * sizeof(float)), "cuMemcpyDtoH(F32)");
    for (size_t i = 0; i < count; ++i) dst[i] = static_cast<double>(tmp[i]);
  } else {
    std::vector<Df64Host> tmp(count);
    check_cu(cuMemcpyDtoH(tmp.data(), src, count * sizeof(Df64Host)), "cuMemcpyDtoH(DF64)");
    for (size_t i = 0; i < count; ++i) dst[i] = df64_to_double(tmp[i]);
  }
}

std::vector<double> read_cuda_to_host(CUdeviceptr src, Precision prec, size_t count) {
  std::vector<double> out(count, 0.0);
  read_cuda_to_host_ptr(src, prec, out.data(), count);
  return out;
}

struct CachedCudaModule {
  CUmodule module = nullptr;
  std::unordered_map<std::string, CUfunction> functions;
};

std::string compile_cuda_to_ptx(const std::string& src, Precision prec, int cc_major, int cc_minor) {
  std::vector<std::string> arch_cands;
  if (cc_major > 0) {
    arch_cands.push_back("compute_" + std::to_string(cc_major) + std::to_string(cc_minor));
    arch_cands.push_back("compute_" + std::to_string(cc_major) + "0");
  }
  for (const char* fb : {"compute_89", "compute_80", "compute_75", "compute_70"}) {
    if (std::find(arch_cands.begin(), arch_cands.end(), fb) == arch_cands.end()) {
      arch_cands.emplace_back(fb);
    }
  }

  std::string last_err;
  for (const auto& arch : arch_cands) {
    nvrtcProgram prog = nullptr;
    check_nvrtc(nvrtcCreateProgram(&prog, src.c_str(), "sel2metal_kernels.cu", 0, nullptr, nullptr),
                "nvrtcCreateProgram");
    std::string arch_flag = "--gpu-architecture=" + arch;
    // Disable automatic FMAD contraction (`--fmad=false`) across F64, DF64, and F32 so
    // fused elementwise kernels give the exact same IEEE-754 bits as one kernel per node
    // and Knuth 2Sum `(a - (s - v)) + (b - v)` is never folded; explicit `fma`/`fmaf`
    // calls in `s_fma` and `two_prod` still emit hardware FMA instructions.
    std::vector<const char*> opts = {arch_flag.c_str(), "--std=c++17", "--fmad=false"};
    nvrtcResult cres = nvrtcCompileProgram(prog, static_cast<int>(opts.size()), opts.data());
    if (cres == NVRTC_SUCCESS) {
      size_t ptx_size = 0;
      check_nvrtc(nvrtcGetPTXSize(prog, &ptx_size), "nvrtcGetPTXSize");
      std::string ptx(ptx_size, '\0');
      check_nvrtc(nvrtcGetPTX(prog, ptx.data()), "nvrtcGetPTX");
      nvrtcDestroyProgram(&prog);
      return ptx;
    }
    size_t log_size = 0;
    nvrtcGetProgramLogSize(prog, &log_size);
    std::string log_str(log_size, '\0');
    if (log_size > 1) nvrtcGetProgramLog(prog, log_str.data());
    nvrtcDestroyProgram(&prog);
    last_err = std::string(nvrtcGetErrorString(cres)) + " (" + arch + "): " + log_str;
    if (cres != NVRTC_ERROR_INVALID_OPTION) {
      break;
    }
  }
  throw std::runtime_error("NVRTC CUDA compilation failed: " + last_err);
}

CachedCudaModule& get_or_compile_cuda_module(const CudaDeviceState& dev,
                                             const std::string& cuda_source,
                                             Precision prec) {
  static std::mutex s_mu;
  static std::unordered_map<std::string, CachedCudaModule> s_cache;
  std::lock_guard<std::mutex> lk(s_mu);

  std::string key = std::to_string(static_cast<int>(prec)) + ":" + cuda_source;
  auto it = s_cache.find(key);
  if (it != s_cache.end()) return it->second;

  if (s_cache.size() >= 256) {
    for (auto& kv : s_cache) {
      if (kv.second.module) cuModuleUnload(kv.second.module);
    }
    s_cache.clear();
  }

  std::string ptx = compile_cuda_to_ptx(cuda_source, prec, dev.cc_major, dev.cc_minor);
  CUmodule mod = nullptr;
  check_cu(cuModuleLoadData(&mod, ptx.c_str()), "cuModuleLoadData");
  auto [ins_it, _] = s_cache.emplace(std::move(key), CachedCudaModule{mod, {}});
  return ins_it->second;
}

struct PlanRuntime;

struct StepRuntime {
  std::unique_ptr<PlanRuntime> sub_rt;
  OwnedCudaAlloc scratch_carry;
  OwnedCudaAlloc full_traj;
  OwnedCudaAlloc adj_carry;
  OwnedCudaAlloc next_adj;
};

struct PlanRuntime {
  std::vector<OwnedCudaAlloc> owned_allocs;
  std::vector<CUdeviceptr> buffers;
  std::vector<StepRuntime> steps;
  size_t logical_buffers = 0;
  size_t physical_buffers = 0;
  size_t logical_bytes = 0;
  size_t physical_bytes = 0;
};

}  // namespace

bool cuda_gpu_available() {
  return shared_cuda_state().available;
}

std::string cuda_device_name() {
  return shared_cuda_state().name;
}

struct CudaCompiledGraph::Impl {
  IRGraph graph;
  CompiledCUDA compiled;
  CUmodule module = nullptr;
  std::unordered_map<std::string, CUfunction> functions;

  CUfunction fn_zero = nullptr;
  CUfunction fn_copy_slice = nullptr;
  CUfunction fn_add_slice = nullptr;
  CUfunction fn_shift_carry = nullptr;
  CUfunction fn_bwd_shift_adj = nullptr;
  CUfunction fn_adam_step = nullptr;
  CUfunction fn_sgd_step = nullptr;
  CUfunction fn_chunk_sum_sq = nullptr;
  CUfunction fn_finalize_clip_scale = nullptr;
  CUfunction fn_multi_chunk_sum_sq = nullptr;
  CUfunction fn_multi_adam_step = nullptr;
  CUfunction fn_multi_sgd_step = nullptr;

  std::unique_ptr<PlanRuntime> root_rt;
  std::vector<OwnedCudaAlloc> opt_m_bufs;
  std::vector<OwnedCudaAlloc> opt_v_bufs;

  size_t elem_bytes() const { return elem_bytes_for(compiled.precision); }

  size_t aligned_buffer_bytes(int64_t numel) const {
    return static_cast<size_t>(std::max<int64_t>(
        16, std::max<int64_t>(1, numel) * static_cast<int64_t>(elem_bytes())));
  }

  CUdeviceptr alloc_in(PlanRuntime& rt, int64_t numel) {
    rt.owned_allocs.emplace_back(aligned_buffer_bytes(numel));
    return rt.owned_allocs.back().ptr;
  }

  CUfunction resolve_fn(const std::string& fn_name) {
    auto it = functions.find(fn_name);
    if (it != functions.end()) return it->second;
    CUfunction fn = nullptr;
    check_cu(cuModuleGetFunction(&fn, module, fn_name.c_str()),
             ("cuModuleGetFunction(" + fn_name + ")").c_str());
    functions[fn_name] = fn;
    return fn;
  }

  std::unique_ptr<PlanRuntime> init_plan_runtime(const CudaGraphPlan& plan,
                                                 const std::vector<int>& extra_pinned = {}) {
    auto rt = std::make_unique<PlanRuntime>();
    const size_t B = plan.buffers.size();
    const size_t S = plan.steps.size();
    rt->buffers.resize(B, 0);
    rt->logical_buffers = B;
    for (size_t i = 0; i < B; ++i) {
      rt->logical_bytes += aligned_buffer_bytes(plan.buffers[i].numel);
    }

    if (!compiled.reuse_buffers || S == 0 || B == 0) {
      rt->owned_allocs.reserve(B);
      for (size_t i = 0; i < B; ++i) {
        const auto& spec = plan.buffers[i];
        CUdeviceptr dptr = alloc_in(*rt, spec.numel);
        if (spec.is_const) {
          write_host_to_cuda(dptr, compiled.precision, spec.const_values);
        }
        rt->buffers[i] = dptr;
        rt->physical_buffers += 1;
        rt->physical_bytes += aligned_buffer_bytes(spec.numel);
      }
    } else {
      std::vector<char> pinned(B, 0);
      auto mark_pin = [&](int bid) {
        if (bid >= 0 && static_cast<size_t>(bid) < B) pinned[static_cast<size_t>(bid)] = 1;
      };
      for (size_t i = 0; i < B; ++i) {
        if (plan.buffers[i].is_const) pinned[i] = 1;
      }
      for (int bid : plan.param_bufs) mark_pin(bid);
      for (const auto& kv : plan.input_bufs) mark_pin(kv.second);
      for (int bid : plan.output_bufs) mark_pin(bid);
      for (int bid : extra_pinned) mark_pin(bid);

      const int S_int = static_cast<int>(S);
      std::vector<int> first_step(B, S_int);
      std::vector<int> last_step(B, -1);
      auto touch = [&](int bid, int s_idx) {
        if (bid >= 0 && static_cast<size_t>(bid) < B && !pinned[static_cast<size_t>(bid)]) {
          size_t u = static_cast<size_t>(bid);
          if (s_idx < first_step[u]) first_step[u] = s_idx;
          if (s_idx > last_step[u]) last_step[u] = s_idx;
        }
      };

      for (int s_idx = 0; s_idx < S_int; ++s_idx) {
        const auto& st = plan.steps[static_cast<size_t>(s_idx)];
        if (st.kind == CudaStep::Kind::Kernel) {
          for (int bid : st.buffer_args) touch(bid, s_idx);
        } else if (st.kind == CudaStep::Kind::Scan) {
          touch(st.init_window_buf, s_idx);
          touch(st.ys_buf, s_idx);
          for (int bid : st.outer_seq_bufs) touch(bid, s_idx);
          for (int bid : st.outer_cap_bufs) touch(bid, s_idx);
        } else if (st.kind == CudaStep::Kind::ScanBwd) {
          touch(st.init_window_buf, s_idx);
          touch(st.ys_buf, s_idx);
          touch(st.d_ys_buf, s_idx);
          touch(st.packed_out_buf, s_idx);
          for (int bid : st.outer_seq_bufs) touch(bid, s_idx);
          for (int bid : st.outer_cap_bufs) touch(bid, s_idx);
        }
      }

      std::vector<std::vector<int>> starts_at(S);
      std::vector<std::vector<int>> ends_at(S);
      for (size_t i = 0; i < B; ++i) {
        if (!pinned[i] && last_step[i] >= first_step[i]) {
          starts_at[static_cast<size_t>(first_step[i])].push_back(static_cast<int>(i));
          ends_at[static_cast<size_t>(last_step[i])].push_back(static_cast<int>(i));
        }
      }
      for (size_t s_idx = 0; s_idx < S; ++s_idx) {
        auto& vec = starts_at[s_idx];
        std::sort(vec.begin(), vec.end(), [&](int a, int b) {
          int64_t na = plan.buffers[static_cast<size_t>(a)].numel;
          int64_t nb = plan.buffers[static_cast<size_t>(b)].numel;
          return (na != nb) ? (na > nb) : (a < b);
        });
      }

      std::vector<int64_t> slot_max_numel;
      std::vector<int> free_slots;
      std::vector<int> buf_to_slot(B, -1);

      for (size_t s_idx = 0; s_idx < S; ++s_idx) {
        for (int bid : starts_at[s_idx]) {
          int64_t ne = std::max<int64_t>(1, plan.buffers[static_cast<size_t>(bid)].numel);
          int chosen_pos = -1;
          int64_t best_cap = -1;
          for (size_t fi = 0; fi < free_slots.size(); ++fi) {
            int64_t cap = slot_max_numel[static_cast<size_t>(free_slots[fi])];
            if (cap >= ne && cap <= ne * 4 && (chosen_pos < 0 || cap < best_cap)) {
              chosen_pos = static_cast<int>(fi);
              best_cap = cap;
            }
          }
          if (chosen_pos < 0) {
            for (size_t fi = 0; fi < free_slots.size(); ++fi) {
              int64_t cap = slot_max_numel[static_cast<size_t>(free_slots[fi])];
              if (cap < ne && cap * 4 >= ne && (chosen_pos < 0 || cap > best_cap)) {
                chosen_pos = static_cast<int>(fi);
                best_cap = cap;
              }
            }
          }
          int sl = -1;
          if (chosen_pos >= 0) {
            sl = free_slots[static_cast<size_t>(chosen_pos)];
            free_slots[static_cast<size_t>(chosen_pos)] = free_slots.back();
            free_slots.pop_back();
            if (slot_max_numel[static_cast<size_t>(sl)] < ne) {
              slot_max_numel[static_cast<size_t>(sl)] = ne;
            }
          } else {
            sl = static_cast<int>(slot_max_numel.size());
            slot_max_numel.push_back(ne);
          }
          buf_to_slot[static_cast<size_t>(bid)] = sl;
        }
        for (int bid : ends_at[s_idx]) {
          free_slots.push_back(buf_to_slot[static_cast<size_t>(bid)]);
        }
      }

      std::vector<CUdeviceptr> slot_ptrs(slot_max_numel.size(), 0);
      for (size_t sl = 0; sl < slot_max_numel.size(); ++sl) {
        slot_ptrs[sl] = alloc_in(*rt, slot_max_numel[sl]);
        rt->physical_buffers += 1;
        rt->physical_bytes += aligned_buffer_bytes(slot_max_numel[sl]);
      }

      for (size_t i = 0; i < B; ++i) {
        const auto& spec = plan.buffers[i];
        if (pinned[i]) {
          CUdeviceptr dptr = alloc_in(*rt, spec.numel);
          if (spec.is_const) {
            write_host_to_cuda(dptr, compiled.precision, spec.const_values);
          }
          rt->buffers[i] = dptr;
          rt->physical_buffers += 1;
          rt->physical_bytes += aligned_buffer_bytes(spec.numel);
        } else if (buf_to_slot[i] >= 0) {
          rt->buffers[i] = slot_ptrs[static_cast<size_t>(buf_to_slot[i])];
        } else {
          rt->buffers[i] = alloc_in(*rt, 1);
          rt->physical_buffers += 1;
          rt->physical_bytes += aligned_buffer_bytes(1);
        }
      }
    }

    rt->steps.resize(S);
    for (size_t i = 0; i < S; ++i) {
      const auto& st = plan.steps[i];
      auto& srt = rt->steps[i];
      if (st.kind == CudaStep::Kind::Kernel) {
        resolve_fn(st.kernel_name);
      } else if (st.kind == CudaStep::Kind::Scan) {
        std::vector<int> sub_pins = {st.sub_carry_in_buf, st.sub_step_out_buf};
        sub_pins.insert(sub_pins.end(), st.sub_seq_in_bufs.begin(), st.sub_seq_in_bufs.end());
        sub_pins.insert(sub_pins.end(), st.sub_cap_in_bufs.begin(), st.sub_cap_in_bufs.end());
        srt.sub_rt = init_plan_runtime(*st.sub_plan, sub_pins);
        srt.scratch_carry = OwnedCudaAlloc(aligned_buffer_bytes(st.scan_lag * st.scan_carry_dim));
        rt->logical_buffers += srt.sub_rt->logical_buffers + 1;
        rt->physical_buffers += srt.sub_rt->physical_buffers + 1;
        rt->logical_bytes +=
            srt.sub_rt->logical_bytes + aligned_buffer_bytes(st.scan_lag * st.scan_carry_dim);
        rt->physical_bytes +=
            srt.sub_rt->physical_bytes + aligned_buffer_bytes(st.scan_lag * st.scan_carry_dim);
      } else if (st.kind == CudaStep::Kind::ScanBwd) {
        std::vector<int> sub_pins = {st.sub_carry_in_buf, st.sub_dy_in_buf,
                                     st.sub_d_carry_out_buf};
        sub_pins.insert(sub_pins.end(), st.sub_seq_in_bufs.begin(), st.sub_seq_in_bufs.end());
        sub_pins.insert(sub_pins.end(), st.sub_cap_in_bufs.begin(), st.sub_cap_in_bufs.end());
        sub_pins.insert(sub_pins.end(), st.sub_d_seq_out_bufs.begin(),
                        st.sub_d_seq_out_bufs.end());
        sub_pins.insert(sub_pins.end(), st.sub_d_cap_out_bufs.begin(),
                        st.sub_d_cap_out_bufs.end());
        srt.sub_rt = init_plan_runtime(*st.sub_plan, sub_pins);
        int64_t ft_n = (st.scan_lag + st.scan_steps) * st.scan_carry_dim;
        int64_t kd_n = st.scan_lag * st.scan_carry_dim;
        srt.full_traj = OwnedCudaAlloc(aligned_buffer_bytes(ft_n));
        srt.adj_carry = OwnedCudaAlloc(aligned_buffer_bytes(kd_n));
        srt.next_adj = OwnedCudaAlloc(aligned_buffer_bytes(kd_n));
        size_t aux_bytes = aligned_buffer_bytes(ft_n) + 2 * aligned_buffer_bytes(kd_n);
        rt->logical_buffers += srt.sub_rt->logical_buffers + 3;
        rt->physical_buffers += srt.sub_rt->physical_buffers + 3;
        rt->logical_bytes += srt.sub_rt->logical_bytes + aux_bytes;
        rt->physical_bytes += srt.sub_rt->physical_bytes + aux_bytes;
      }
    }
    return rt;
  }

  void launch_1d(CUfunction fn, uint32_t count, void** args) {
    uint32_t n = std::max<uint32_t>(1, count);
    uint32_t tg = std::min<uint32_t>(256, n);
    uint32_t groups = (n + tg - 1) / tg;
    check_cu(cuLaunchKernel(fn, groups, 1, 1, tg, 1, 1, 0, nullptr, args, nullptr),
             "cuLaunchKernel(1d)");
  }

  void launch_zero(CUdeviceptr dst, uint32_t count) {
    if (count == 0) return;
    void* args[] = {&dst, &count};
    launch_1d(fn_zero, count, args);
  }

  void launch_copy_slice(CUdeviceptr src,
                         uint32_t src_off,
                         CUdeviceptr dst,
                         uint32_t dst_off,
                         uint32_t len) {
    if (len == 0) return;
    void* args[] = {&src, &dst, &src_off, &dst_off, &len};
    launch_1d(fn_copy_slice, len, args);
  }

  void launch_add_slice(CUdeviceptr src,
                        uint32_t src_off,
                        CUdeviceptr dst,
                        uint32_t dst_off,
                        uint32_t len) {
    if (len == 0) return;
    void* args[] = {&src, &dst, &src_off, &dst_off, &len};
    launch_1d(fn_add_slice, len, args);
  }

  void launch_shift_carry(CUdeviceptr old_c,
                          CUdeviceptr y_s,
                          CUdeviceptr new_c,
                          uint32_t K,
                          uint32_t D) {
    uint32_t kd = K * D;
    if (kd == 0) return;
    void* args[] = {&old_c, &y_s, &new_c, &K, &D};
    launch_1d(fn_shift_carry, kd, args);
  }

  void launch_bwd_shift_adj(CUdeviceptr d_carry_s,
                            CUdeviceptr old_adj,
                            CUdeviceptr new_adj,
                            uint32_t K,
                            uint32_t D) {
    uint32_t kd = K * D;
    if (kd == 0) return;
    void* args[] = {&d_carry_s, &old_adj, &new_adj, &K, &D};
    launch_1d(fn_bwd_shift_adj, kd, args);
  }

  void launch_chunk_sum_sq(CUdeviceptr g_buf,
                           CUdeviceptr partial_sq_buf,
                           uint32_t count,
                           uint32_t out_off,
                           uint32_t num_groups) {
    if (count == 0 || num_groups == 0) return;
    uint32_t stride_all = num_groups * 256u;
    void* args[] = {&g_buf, &partial_sq_buf, &count, &out_off, &stride_all};
    check_cu(cuLaunchKernel(fn_chunk_sum_sq, num_groups, 1, 1, 256, 1, 1, 0, nullptr, args, nullptr),
             "cuLaunchKernel(k_util_chunk_sum_sq)");
  }

  void launch_finalize_clip_scale(CUdeviceptr partial_sq_buf,
                                  CUdeviceptr clip_scale_buf,
                                  CUdeviceptr clip_hp_buf,
                                  uint32_t num_partials) {
    void* args[] = {&partial_sq_buf, &clip_scale_buf, &clip_hp_buf, &num_partials};
    check_cu(cuLaunchKernel(fn_finalize_clip_scale, 1, 1, 1, 256, 1, 1, 0, nullptr, args, nullptr),
             "cuLaunchKernel(k_util_finalize_clip_scale)");
  }

  void launch_adam_step(CUdeviceptr x_buf,
                        CUdeviceptr g_buf,
                        CUdeviceptr m_buf,
                        CUdeviceptr v_buf,
                        CUdeviceptr hp_buf,
                        uint32_t n,
                        uint32_t has_lo,
                        uint32_t has_hi,
                        uint32_t flags,
                        CUdeviceptr clip_scale_buf) {
    if (n == 0) return;
    void* args[] = {&x_buf, &g_buf, &m_buf, &v_buf, &hp_buf,
                    &n,     &has_lo, &has_hi, &flags, &clip_scale_buf};
    launch_1d(fn_adam_step, n, args);
  }

  void launch_sgd_step(CUdeviceptr x_buf,
                       CUdeviceptr g_buf,
                       CUdeviceptr m_buf,
                       CUdeviceptr hp_buf,
                       uint32_t n,
                       uint32_t has_lo,
                       uint32_t has_hi,
                       uint32_t flags,
                       CUdeviceptr clip_scale_buf) {
    if (n == 0) return;
    void* args[] = {&x_buf, &g_buf, &m_buf, &hp_buf,
                    &n,     &has_lo, &has_hi, &flags, &clip_scale_buf};
    launch_1d(fn_sgd_step, n, args);
  }

  void launch_multi_chunk_sum_sq(CUdeviceptr meta_buf,
                                 CUdeviceptr partial_sq_buf,
                                 uint32_t num_params,
                                 uint32_t total_dim,
                                 uint32_t num_groups) {
    if (total_dim == 0 || num_groups == 0) return;
    uint32_t stride_all = num_groups * 256u;
    void* args[] = {&meta_buf, &partial_sq_buf, &num_params, &total_dim, &stride_all};
    check_cu(cuLaunchKernel(fn_multi_chunk_sum_sq, num_groups, 1, 1, 256, 1, 1, 0, nullptr, args,
                            nullptr),
             "cuLaunchKernel(k_util_multi_chunk_sum_sq)");
  }

  void launch_multi_opt_step(bool is_adam,
                             CUdeviceptr meta_buf,
                             CUdeviceptr bounds_buf,
                             CUdeviceptr const_hp_buf,
                             CUdeviceptr step_hp_buf,
                             CUdeviceptr clip_scale_buf,
                             uint32_t num_params,
                             uint32_t total_dim) {
    if (total_dim == 0) return;
    uint32_t groups = (total_dim + 255u) / 256u;
    void* args[] = {&meta_buf,      &bounds_buf, &const_hp_buf, &step_hp_buf,
                    &clip_scale_buf, &num_params, &total_dim};
    check_cu(cuLaunchKernel(is_adam ? fn_multi_adam_step : fn_multi_sgd_step, groups, 1, 1, 256, 1,
                            1, 0, nullptr, args, nullptr),
             is_adam ? "cuLaunchKernel(k_util_multi_adam_step)"
                     : "cuLaunchKernel(k_util_multi_sgd_step)");
  }

  void launch_plan(const CudaGraphPlan& plan, PlanRuntime& rt) {
    std::vector<CUdeviceptr> k_ptrs;
    std::vector<void*> k_args;

    for (size_t i = 0; i < plan.steps.size(); ++i) {
      const auto& st = plan.steps[i];
      auto& srt = rt.steps[i];

      if (st.kind == CudaStep::Kind::Kernel) {
        CUfunction fn = functions.at(st.kernel_name);
        const size_t na = st.buffer_args.size();
        k_ptrs.resize(na);
        k_args.resize(na);
        for (size_t b = 0; b < na; ++b) {
          k_ptrs[b] = rt.buffers[static_cast<size_t>(st.buffer_args[b])];
          k_args[b] = &k_ptrs[b];
        }
        check_cu(cuLaunchKernel(fn, st.groups_x, st.groups_y, st.groups_z, st.tg_x, st.tg_y,
                                st.tg_z, 0, nullptr, k_args.data(), nullptr),
                 ("cuLaunchKernel(" + st.kernel_name + ")").c_str());
      } else if (st.kind == CudaStep::Kind::Scan) {
        const uint32_t S = static_cast<uint32_t>(st.scan_steps);
        const uint32_t K = static_cast<uint32_t>(st.scan_lag);
        const uint32_t D = static_cast<uint32_t>(st.scan_carry_dim);
        auto& sub_rt = *srt.sub_rt;

        CUdeviceptr sub_carry = sub_rt.buffers[static_cast<size_t>(st.sub_carry_in_buf)];
        CUdeviceptr sub_out = sub_rt.buffers[static_cast<size_t>(st.sub_step_out_buf)];
        CUdeviceptr outer_init = rt.buffers[static_cast<size_t>(st.init_window_buf)];
        CUdeviceptr outer_ys = rt.buffers[static_cast<size_t>(st.ys_buf)];

        launch_copy_slice(outer_init, 0, sub_carry, 0, K * D);
        for (size_t c = 0; c < st.outer_cap_bufs.size(); ++c) {
          launch_copy_slice(rt.buffers[static_cast<size_t>(st.outer_cap_bufs[c])], 0,
                            sub_rt.buffers[static_cast<size_t>(st.sub_cap_in_bufs[c])], 0,
                            static_cast<uint32_t>(st.cap_elem_sizes[c]));
        }

        for (uint32_t s = 0; s < S; ++s) {
          for (size_t m = 0; m < st.outer_seq_bufs.size(); ++m) {
            uint32_t esz = static_cast<uint32_t>(st.seq_elem_sizes[m]);
            launch_copy_slice(rt.buffers[static_cast<size_t>(st.outer_seq_bufs[m])], s * esz,
                              sub_rt.buffers[static_cast<size_t>(st.sub_seq_in_bufs[m])], 0, esz);
          }
          launch_plan(*st.sub_plan, sub_rt);
          launch_copy_slice(sub_out, 0, outer_ys, s * D, D);
          if (K == 1) {
            launch_copy_slice(sub_out, 0, sub_carry, 0, D);
          } else {
            launch_shift_carry(sub_carry, sub_out, srt.scratch_carry.ptr, K, D);
            launch_copy_slice(srt.scratch_carry.ptr, 0, sub_carry, 0, K * D);
          }
        }
      } else if (st.kind == CudaStep::Kind::ScanBwd) {
        const uint32_t S = static_cast<uint32_t>(st.scan_steps);
        const uint32_t K = static_cast<uint32_t>(st.scan_lag);
        const uint32_t D = static_cast<uint32_t>(st.scan_carry_dim);
        auto& sub_rt = *srt.sub_rt;

        CUdeviceptr outer_init = rt.buffers[static_cast<size_t>(st.init_window_buf)];
        CUdeviceptr outer_ys = rt.buffers[static_cast<size_t>(st.ys_buf)];
        CUdeviceptr outer_dys = rt.buffers[static_cast<size_t>(st.d_ys_buf)];
        CUdeviceptr packed_out = rt.buffers[static_cast<size_t>(st.packed_out_buf)];

        CUdeviceptr sub_carry = sub_rt.buffers[static_cast<size_t>(st.sub_carry_in_buf)];
        CUdeviceptr sub_dy = sub_rt.buffers[static_cast<size_t>(st.sub_dy_in_buf)];
        CUdeviceptr sub_d_carry = sub_rt.buffers[static_cast<size_t>(st.sub_d_carry_out_buf)];

        uint32_t packed_total = K * D;
        std::vector<uint32_t> d_seq_off(st.outer_seq_bufs.size(), 0);
        for (size_t m = 0; m < st.outer_seq_bufs.size(); ++m) {
          d_seq_off[m] = packed_total;
          packed_total += S * static_cast<uint32_t>(st.seq_elem_sizes[m]);
        }
        std::vector<uint32_t> d_cap_off(st.outer_cap_bufs.size(), 0);
        for (size_t c = 0; c < st.outer_cap_bufs.size(); ++c) {
          d_cap_off[c] = packed_total;
          packed_total += static_cast<uint32_t>(st.cap_elem_sizes[c]);
        }

        launch_zero(packed_out, packed_total);
        launch_zero(srt.adj_carry.ptr, K * D);
        launch_copy_slice(outer_init, 0, srt.full_traj.ptr, 0, K * D);
        launch_copy_slice(outer_ys, 0, srt.full_traj.ptr, K * D, S * D);

        for (size_t c = 0; c < st.outer_cap_bufs.size(); ++c) {
          launch_copy_slice(rt.buffers[static_cast<size_t>(st.outer_cap_bufs[c])], 0,
                            sub_rt.buffers[static_cast<size_t>(st.sub_cap_in_bufs[c])], 0,
                            static_cast<uint32_t>(st.cap_elem_sizes[c]));
        }

        for (int64_t s_signed = static_cast<int64_t>(S) - 1; s_signed >= 0; --s_signed) {
          uint32_t s = static_cast<uint32_t>(s_signed);
          launch_copy_slice(srt.full_traj.ptr, s * D, sub_carry, 0, K * D);
          launch_copy_slice(outer_dys, s * D, sub_dy, 0, D);
          launch_add_slice(srt.adj_carry.ptr, (K - 1) * D, sub_dy, 0, D);

          for (size_t m = 0; m < st.outer_seq_bufs.size(); ++m) {
            uint32_t esz = static_cast<uint32_t>(st.seq_elem_sizes[m]);
            launch_copy_slice(rt.buffers[static_cast<size_t>(st.outer_seq_bufs[m])], s * esz,
                              sub_rt.buffers[static_cast<size_t>(st.sub_seq_in_bufs[m])], 0, esz);
          }

          launch_plan(*st.sub_plan, sub_rt);

          if (K == 1) {
            launch_copy_slice(sub_d_carry, 0, srt.adj_carry.ptr, 0, D);
          } else {
            launch_bwd_shift_adj(sub_d_carry, srt.adj_carry.ptr, srt.next_adj.ptr, K, D);
            launch_copy_slice(srt.next_adj.ptr, 0, srt.adj_carry.ptr, 0, K * D);
          }

          for (size_t m = 0; m < st.outer_seq_bufs.size(); ++m) {
            uint32_t esz = static_cast<uint32_t>(st.seq_elem_sizes[m]);
            launch_copy_slice(sub_rt.buffers[static_cast<size_t>(st.sub_d_seq_out_bufs[m])], 0,
                              packed_out, d_seq_off[m] + s * esz, esz);
          }
          for (size_t c = 0; c < st.outer_cap_bufs.size(); ++c) {
            uint32_t cesz = static_cast<uint32_t>(st.cap_elem_sizes[c]);
            launch_add_slice(sub_rt.buffers[static_cast<size_t>(st.sub_d_cap_out_bufs[c])], 0,
                             packed_out, d_cap_off[c], cesz);
          }
        }

        launch_copy_slice(srt.adj_carry.ptr, 0, packed_out, 0, K * D);
      }
    }
  }
};

CudaCompiledGraph::CudaCompiledGraph(const IRGraph& g, const CompiledCUDA& compiled)
    : impl_(std::make_unique<Impl>()) {
  validate_cuda_static(compiled);
  auto& dev = shared_cuda_state();
  if (!dev.available) {
    throw std::runtime_error("CUDA GPU device unavailable (" + dev.name + ")");
  }
  impl_->graph = g;
  impl_->compiled = compiled;

  auto& cached = get_or_compile_cuda_module(dev, compiled.cuda_source, compiled.precision);
  impl_->module = cached.module;
  impl_->functions = cached.functions;

  impl_->fn_zero = impl_->resolve_fn("k_util_zero");
  impl_->fn_copy_slice = impl_->resolve_fn("k_util_copy_slice");
  impl_->fn_add_slice = impl_->resolve_fn("k_util_add_slice");
  impl_->fn_shift_carry = impl_->resolve_fn("k_util_shift_carry");
  impl_->fn_bwd_shift_adj = impl_->resolve_fn("k_util_bwd_shift_adj");
  impl_->fn_adam_step = impl_->resolve_fn("k_util_adam_step");
  impl_->fn_sgd_step = impl_->resolve_fn("k_util_sgd_step");
  impl_->fn_chunk_sum_sq = impl_->resolve_fn("k_util_chunk_sum_sq");
  impl_->fn_finalize_clip_scale = impl_->resolve_fn("k_util_finalize_clip_scale");
  impl_->fn_multi_chunk_sum_sq = impl_->resolve_fn("k_util_multi_chunk_sum_sq");
  impl_->fn_multi_adam_step = impl_->resolve_fn("k_util_multi_adam_step");
  impl_->fn_multi_sgd_step = impl_->resolve_fn("k_util_multi_sgd_step");

  impl_->root_rt = impl_->init_plan_runtime(impl_->compiled.root_plan);
  cached.functions = impl_->functions;
}

CudaCompiledGraph::~CudaCompiledGraph() = default;
CudaCompiledGraph::CudaCompiledGraph(CudaCompiledGraph&&) noexcept = default;
CudaCompiledGraph& CudaCompiledGraph::operator=(CudaCompiledGraph&&) noexcept = default;

Precision CudaCompiledGraph::precision() const { return impl_->compiled.precision; }
size_t CudaCompiledGraph::logical_buffer_count() const { return impl_->root_rt->logical_buffers; }
size_t CudaCompiledGraph::physical_buffer_count() const { return impl_->root_rt->physical_buffers; }
size_t CudaCompiledGraph::logical_buffer_bytes() const { return impl_->root_rt->logical_bytes; }
size_t CudaCompiledGraph::physical_buffer_bytes() const { return impl_->root_rt->physical_bytes; }

std::vector<std::vector<double>> CudaCompiledGraph::run(const ExecutionInputs& in) {
  auto& dev = shared_cuda_state();
  if (!dev.available) {
    throw std::runtime_error("CUDA GPU device unavailable (" + dev.name + ")");
  }

  const auto& g = impl_->graph;
  const auto& plan = impl_->compiled.root_plan;
  auto& rt = *impl_->root_rt;

  if (!in.params.empty() && in.params.size() != g.params.size()) {
    throw std::runtime_error("CudaCompiledGraph::run: parameter count mismatch");
  }

  for (size_t i = 0; i < g.params.size(); ++i) {
    const auto& vals = in.params.empty() ? g.params[i].init_values : in.params[i];
    int bid = plan.param_bufs[i];
    write_host_to_cuda(rt.buffers[static_cast<size_t>(bid)], impl_->compiled.precision, vals);
  }

  for (const auto& inp : g.inputs) {
    auto it = in.inputs.find(inp.name);
    const auto& vals = (it != in.inputs.end()) ? it->second : inp.default_values;
    int bid = plan.input_bufs.at(inp.name);
    write_host_to_cuda(rt.buffers[static_cast<size_t>(bid)], impl_->compiled.precision, vals);
  }

  impl_->launch_plan(plan, rt);
  check_cu(cuCtxSynchronize(), "cuCtxSynchronize");

  std::vector<std::vector<double>> outs;
  outs.reserve(g.outputs.size());
  for (size_t i = 0; i < g.outputs.size(); ++i) {
    size_t count = static_cast<size_t>(shape_numel(g.node(g.outputs[i]).shape));
    int bid = plan.output_bufs[i];
    outs.push_back(read_cuda_to_host(rt.buffers[static_cast<size_t>(bid)],
                                     impl_->compiled.precision, count));
  }
  return outs;
}

void CudaCompiledGraph::run_first_order_steps(
    bool is_adam,
    int steps,
    double beta1,
    double beta2,
    double eps,
    double weight_decay,
    double grad_clip,
    const std::vector<char>& param_decay_mask,
    const std::vector<MetalParamBounds>& param_bounds,
    double* flat_x,
    double* flat_m,
    double* flat_v,
    size_t total_dim,
    const std::unordered_map<std::string, std::vector<double>>& static_inputs,
    const std::vector<std::string>& dynamic_input_names,
    const MetalStepInputCallback& step_cb,
    std::vector<double>* host_vec_x,
    std::vector<double>* host_vec_m,
    std::vector<double>* host_vec_v,
    double* out_last_raw_obj,
    double* out_last_loss) {
  auto& dev = shared_cuda_state();
  if (!dev.available) {
    throw std::runtime_error("CUDA GPU device unavailable (" + dev.name + ")");
  }

  const auto& g = impl_->graph;
  const auto& plan = impl_->compiled.root_plan;
  auto& rt = *impl_->root_rt;
  const Precision prec = impl_->compiled.precision;
  const size_t P = g.params.size();
  const size_t eb = impl_->elem_bytes();

  if (steps <= 0 || P == 0 || total_dim == 0) return;
  if (param_bounds.size() != P) {
    throw std::runtime_error("CudaCompiledGraph::run_first_order_steps: param_bounds mismatch");
  }
  if (g.outputs.size() < 2 + P) {
    throw std::runtime_error(
        "CudaCompiledGraph::run_first_order_steps: graph lacks VJP parameter gradient outputs");
  }

  std::vector<size_t> offsets(P, 0);
  std::vector<size_t> sizes(P, 0);
  std::vector<uint32_t> counts_u32(P, 0);
  size_t cursor = 0;
  for (size_t p = 0; p < P; ++p) {
    size_t sz = static_cast<size_t>(shape_numel(g.params[p].shape));
    offsets[p] = cursor;
    sizes[p] = sz;
    counts_u32[p] = static_cast<uint32_t>(sz);
    cursor += sz;
  }
  if (cursor != total_dim) {
    throw std::runtime_error("CudaCompiledGraph::run_first_order_steps: total_dim mismatch");
  }

  const bool offload_host_doubles =
      (total_dim >= 16'777'216 && host_vec_x != nullptr && host_vec_m != nullptr &&
       (!is_adam || host_vec_v != nullptr));
  const double* src_x = offload_host_doubles ? host_vec_x->data() : flat_x;
  const double* src_m = offload_host_doubles ? host_vec_m->data() : flat_m;
  const double* src_v = (is_adam && offload_host_doubles) ? host_vec_v->data() : flat_v;

  if (impl_->opt_m_bufs.size() != P) {
    impl_->opt_m_bufs.clear();
    impl_->opt_m_bufs.reserve(P);
    for (size_t p = 0; p < P; ++p) {
      impl_->opt_m_bufs.emplace_back(impl_->aligned_buffer_bytes(static_cast<int64_t>(sizes[p])));
    }
  }
  if (is_adam && impl_->opt_v_bufs.size() != P) {
    impl_->opt_v_bufs.clear();
    impl_->opt_v_bufs.reserve(P);
    for (size_t p = 0; p < P; ++p) {
      impl_->opt_v_bufs.emplace_back(impl_->aligned_buffer_bytes(static_cast<int64_t>(sizes[p])));
    }
  }

  for (size_t p = 0; p < P; ++p) {
    int p_bid = plan.param_bufs[p];
    write_host_ptr_to_cuda(rt.buffers[static_cast<size_t>(p_bid)], 0, prec, src_x + offsets[p],
                           sizes[p]);
    write_host_ptr_to_cuda(impl_->opt_m_bufs[p].ptr, 0, prec, src_m + offsets[p], sizes[p]);
    if (is_adam) {
      write_host_ptr_to_cuda(impl_->opt_v_bufs[p].ptr, 0, prec, src_v + offsets[p], sizes[p]);
    }
  }
  if (offload_host_doubles) {
    host_vec_x->clear();
    host_vec_x->shrink_to_fit();
    host_vec_m->clear();
    host_vec_m->shrink_to_fit();
    if (is_adam) {
      host_vec_v->clear();
      host_vec_v->shrink_to_fit();
    }
  }

  std::unordered_set<std::string> dyn_set(dynamic_input_names.begin(), dynamic_input_names.end());
  for (const auto& inp : g.inputs) {
    if (dyn_set.count(inp.name) > 0) continue;
    auto it = static_inputs.find(inp.name);
    const auto& vals = (it != static_inputs.end()) ? it->second : inp.default_values;
    int bid = plan.input_bufs.at(inp.name);
    write_host_to_cuda(rt.buffers[static_cast<size_t>(bid)], prec, vals);
  }

  const size_t K_dyn = dynamic_input_names.size();
  std::vector<int> dyn_bids(K_dyn, -1);
  std::vector<int64_t> dyn_numels(K_dyn, 0);
  for (size_t k = 0; k < K_dyn; ++k) {
    int bid = plan.input_bufs.at(dynamic_input_names[k]);
    dyn_bids[k] = bid;
    dyn_numels[k] = plan.buffers[static_cast<size_t>(bid)].numel;
  }

  std::unordered_set<int> param_bid_set(plan.param_bufs.begin(), plan.param_bufs.end());
  std::vector<OwnedCudaAlloc> grad_scratch(P);
  for (size_t p = 0; p < P; ++p) {
    if (param_bid_set.count(plan.output_bufs[2 + p]) > 0) {
      grad_scratch[p] = OwnedCudaAlloc(impl_->aligned_buffer_bytes(static_cast<int64_t>(sizes[p])));
    }
  }

  const bool use_clip = (grad_clip > 0.0);
  const bool can_fuse_multi = (total_dim <= static_cast<size_t>(UINT32_MAX));

  // Pre-evaluate all `steps` step callbacks on CPU and bulk-upload dynamic inputs & step schedules
  // once before step 0, eliminating every per-step synchronous pageable `cuMemcpyHtoD` pipeline stall!
  std::vector<size_t> dyn_sub_offsets(K_dyn, 0);
  size_t step_dyn_stride = 0;
  for (size_t k = 0; k < K_dyn; ++k) {
    dyn_sub_offsets[k] = step_dyn_stride;
    size_t ne = static_cast<size_t>(dyn_numels[k]);
    size_t aligned_ne = ((ne + 3u) / 4u) * 4u;
    step_dyn_stride += std::max<size_t>(4u, aligned_ne);
  }

  const size_t step_hp_stride = is_adam ? 4u : 2u;
  std::vector<double> host_all_dyn(static_cast<size_t>(steps) * step_dyn_stride, 0.0);
  std::vector<double> host_all_step_hp(static_cast<size_t>(steps) * step_hp_stride, 0.0);
  std::vector<std::vector<double>> dyn_vals(K_dyn);

  for (int s = 0; s < steps; ++s) {
    double lr = 0.0, bc1 = 1.0, bc2 = 1.0;
    step_cb(s, lr, bc1, bc2, dyn_vals);
    for (size_t k = 0; k < K_dyn; ++k) {
      size_t expected = static_cast<size_t>(dyn_numels[k]);
      if (dyn_vals[k].size() != expected) {
        throw std::runtime_error(
            "CudaCompiledGraph::run_first_order_steps: dynamic input length mismatch");
      }
      if (expected > 0) {
        std::memcpy(host_all_dyn.data() + static_cast<size_t>(s) * step_dyn_stride +
                        dyn_sub_offsets[k],
                    dyn_vals[k].data(), expected * sizeof(double));
      }
    }
    double* shp = host_all_step_hp.data() + static_cast<size_t>(s) * step_hp_stride;
    const double wd_keep = (weight_decay > 0.0) ? (1.0 - lr * weight_decay) : 1.0;
    if (is_adam) {
      shp[0] = lr;
      shp[1] = bc1;
      shp[2] = bc2;
      shp[3] = wd_keep;
    } else {
      shp[0] = lr;
      shp[1] = wd_keep;
    }
  }

  OwnedCudaAlloc all_dyn_buf;
  if (step_dyn_stride > 0) {
    all_dyn_buf = OwnedCudaAlloc(
        impl_->aligned_buffer_bytes(static_cast<int64_t>(host_all_dyn.size())));
    write_host_ptr_to_cuda(all_dyn_buf.ptr, 0, prec, host_all_dyn.data(), host_all_dyn.size());
  }

  OwnedCudaAlloc all_step_hp_buf(
      impl_->aligned_buffer_bytes(static_cast<int64_t>(host_all_step_hp.size())));
  write_host_ptr_to_cuda(all_step_hp_buf.ptr, 0, prec, host_all_step_hp.data(),
                         host_all_step_hp.size());

  std::vector<double> host_const_hp =
      is_adam ? std::vector<double>{beta1, 1.0 - beta1, beta2, 1.0 - beta2, eps}
              : std::vector<double>{0.9};
  OwnedCudaAlloc const_hp_buf(
      impl_->aligned_buffer_bytes(static_cast<int64_t>(host_const_hp.size())));
  write_host_to_cuda(const_hp_buf.ptr, prec, host_const_hp);

  std::vector<double> host_bounds(2 * P, 0.0);
  for (size_t p = 0; p < P; ++p) {
    host_bounds[2 * p] = std::isfinite(param_bounds[p].lower) ? param_bounds[p].lower : 0.0;
    host_bounds[2 * p + 1] = std::isfinite(param_bounds[p].upper) ? param_bounds[p].upper : 0.0;
  }
  OwnedCudaAlloc bounds_buf(impl_->aligned_buffer_bytes(static_cast<int64_t>(host_bounds.size())));
  write_host_to_cuda(bounds_buf.ptr, prec, host_bounds);

  struct HostMultiParamMeta {
    uint64_t x_ptr;
    uint64_t g_ptr;
    uint64_t m_ptr;
    uint64_t v_ptr;
    uint32_t offset;
    uint32_t end;
    uint32_t flags;
    uint32_t pad;
  };
  static_assert(sizeof(HostMultiParamMeta) == 48, "CudaMultiParamMeta layout mismatch");

  std::vector<HostMultiParamMeta> host_meta(P);
  for (size_t p = 0; p < P; ++p) {
    CUdeviceptr x_ptr = rt.buffers[static_cast<size_t>(plan.param_bufs[p])];
    CUdeviceptr g_ptr = (grad_scratch[p].ptr != 0)
                            ? grad_scratch[p].ptr
                            : rt.buffers[static_cast<size_t>(plan.output_bufs[2 + p])];
    const bool do_wd =
        (weight_decay > 0.0) && (p < param_decay_mask.size() && param_decay_mask[p] != 0);
    const bool has_lo = std::isfinite(param_bounds[p].lower);
    const bool has_hi = std::isfinite(param_bounds[p].upper);
    uint32_t fl = (use_clip ? 1u : 0u) | (do_wd ? 2u : 0u) | (has_lo ? 4u : 0u) | (has_hi ? 8u : 0u);
    host_meta[p] = HostMultiParamMeta{
        static_cast<uint64_t>(x_ptr),
        static_cast<uint64_t>(g_ptr),
        static_cast<uint64_t>(impl_->opt_m_bufs[p].ptr),
        static_cast<uint64_t>(is_adam ? impl_->opt_v_bufs[p].ptr : 0),
        static_cast<uint32_t>(offsets[p]),
        static_cast<uint32_t>(offsets[p] + sizes[p]),
        fl,
        0u,
    };
  }
  OwnedCudaAlloc meta_buf(P * sizeof(HostMultiParamMeta));
  check_cu(cuMemcpyHtoD(meta_buf.ptr, host_meta.data(), P * sizeof(HostMultiParamMeta)),
           "cuMemcpyHtoD(CudaMultiParamMeta)");

  const uint32_t multi_clip_groups =
      use_clip ? std::min<uint32_t>(256u, static_cast<uint32_t>((total_dim + 255u) / 256u)) : 1u;
  OwnedCudaAlloc partial_sq_buf(
      impl_->aligned_buffer_bytes(std::max<int64_t>(1, multi_clip_groups)));
  OwnedCudaAlloc clip_scale_buf(impl_->aligned_buffer_bytes(1));
  write_host_to_cuda(clip_scale_buf.ptr, prec, {1.0});
  OwnedCudaAlloc clip_hp_buf(impl_->aligned_buffer_bytes(2));
  if (use_clip) {
    write_host_to_cuda(clip_hp_buf.ptr, prec, {grad_clip, 1e-12});
  }

  std::vector<CUdeviceptr> saved_dyn_ptrs(K_dyn, 0);
  for (size_t k = 0; k < K_dyn; ++k) {
    saved_dyn_ptrs[k] = rt.buffers[static_cast<size_t>(dyn_bids[k])];
  }
  struct RestoreDynGuard {
    PlanRuntime& rt;
    const std::vector<int>& bids;
    const std::vector<CUdeviceptr>& ptrs;
    ~RestoreDynGuard() {
      for (size_t k = 0; k < bids.size(); ++k) {
        rt.buffers[static_cast<size_t>(bids[k])] = ptrs[k];
      }
    }
  } restore_dyn{rt, dyn_bids, saved_dyn_ptrs};

  const uint32_t num_params_u32 = static_cast<uint32_t>(P);
  const uint32_t total_dim_u32 = static_cast<uint32_t>(total_dim);
  (void)can_fuse_multi;

  for (int s = 0; s < steps; ++s) {
    for (size_t k = 0; k < K_dyn; ++k) {
      size_t elem_off = static_cast<size_t>(s) * step_dyn_stride + dyn_sub_offsets[k];
      rt.buffers[static_cast<size_t>(dyn_bids[k])] =
          all_dyn_buf.ptr + static_cast<CUdeviceptr>(elem_off * eb);
    }

    impl_->launch_plan(plan, rt);

    for (size_t p = 0; p < P; ++p) {
      if (grad_scratch[p].ptr != 0) {
        impl_->launch_copy_slice(rt.buffers[static_cast<size_t>(plan.output_bufs[2 + p])], 0,
                                 grad_scratch[p].ptr, 0, counts_u32[p]);
      }
    }

    if (use_clip) {
      impl_->launch_multi_chunk_sum_sq(meta_buf.ptr, partial_sq_buf.ptr, num_params_u32,
                                       total_dim_u32, multi_clip_groups);
      impl_->launch_finalize_clip_scale(partial_sq_buf.ptr, clip_scale_buf.ptr, clip_hp_buf.ptr,
                                        multi_clip_groups);
    }

    CUdeviceptr step_hp_s =
        all_step_hp_buf.ptr + static_cast<CUdeviceptr>(static_cast<size_t>(s) * step_hp_stride * eb);
    impl_->launch_multi_opt_step(is_adam, meta_buf.ptr, bounds_buf.ptr, const_hp_buf.ptr,
                                 step_hp_s, clip_scale_buf.ptr, num_params_u32, total_dim_u32);

    if (((s + 1) & 127) == 0) {
      check_cu(cuCtxSynchronize(), "cuCtxSynchronize(first_order_ring)");
    }
  }

  check_cu(cuCtxSynchronize(), "cuCtxSynchronize(first_order)");

  if (out_last_loss != nullptr && !plan.output_bufs.empty()) {
    const int loss_bid = plan.output_bufs[0];
    if (loss_bid >= 0 && static_cast<size_t>(loss_bid) < rt.buffers.size()) {
      double last_loss = std::numeric_limits<double>::quiet_NaN();
      read_cuda_to_host_ptr(rt.buffers[static_cast<size_t>(loss_bid)], prec, &last_loss, 1);
      *out_last_loss = last_loss;
    }
  }
  if (out_last_raw_obj != nullptr && !plan.output_bufs.empty()) {
    const int raw_bid = (plan.output_bufs.size() >= 2) ? plan.output_bufs[1] : plan.output_bufs[0];
    if (raw_bid >= 0 && static_cast<size_t>(raw_bid) < rt.buffers.size()) {
      double last_val = std::numeric_limits<double>::quiet_NaN();
      read_cuda_to_host_ptr(rt.buffers[static_cast<size_t>(raw_bid)], prec, &last_val, 1);
      *out_last_raw_obj = last_val;
    }
  }

  if (offload_host_doubles) {
    host_vec_x->assign(total_dim, 0.0);
    host_vec_m->assign(total_dim, 0.0);
    if (is_adam) host_vec_v->assign(total_dim, 0.0);
    for (size_t p = 0; p < P; ++p) {
      read_cuda_to_host_ptr(rt.buffers[static_cast<size_t>(plan.param_bufs[p])], prec,
                            host_vec_x->data() + offsets[p], sizes[p]);
      read_cuda_to_host_ptr(impl_->opt_m_bufs[p].ptr, prec, host_vec_m->data() + offsets[p],
                            sizes[p]);
      if (is_adam) {
        read_cuda_to_host_ptr(impl_->opt_v_bufs[p].ptr, prec, host_vec_v->data() + offsets[p],
                              sizes[p]);
      }
    }
  } else {
    for (size_t p = 0; p < P; ++p) {
      int p_bid = plan.param_bufs[p];
      read_cuda_to_host_ptr(rt.buffers[static_cast<size_t>(p_bid)], prec, flat_x + offsets[p],
                            sizes[p]);
      read_cuda_to_host_ptr(impl_->opt_m_bufs[p].ptr, prec, flat_m + offsets[p], sizes[p]);
      if (is_adam) {
        read_cuda_to_host_ptr(impl_->opt_v_bufs[p].ptr, prec, flat_v + offsets[p], sizes[p]);
      }
    }
  }
}

std::vector<std::vector<double>> execute_ir_cuda(const IRGraph& g,
                                                 const ExecutionInputs& in,
                                                 const CodegenOptions& opts) {
  CompiledCUDA compiled = compile_cuda(g, opts);
  CudaCompiledGraph runner(g, compiled);
  return runner.run(in);
}

}  // namespace sel2metal
