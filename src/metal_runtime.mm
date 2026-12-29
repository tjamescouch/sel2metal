#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <Accelerate/Accelerate.h>

#include "metal_runtime.hpp"
#include <malloc/malloc.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

namespace sel2metal {

namespace {

struct Df64Host {
  float hi;
  float lo;
};

struct alignas(8) MslUInt2 {
  uint32_t x;
  uint32_t y;
};

struct alignas(16) MslUInt3 {
  uint32_t x;
  uint32_t y;
  uint32_t z;
  uint32_t pad;
};

struct alignas(16) MslUInt4 {
  uint32_t x;
  uint32_t y;
  uint32_t z;
  uint32_t w;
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

constexpr size_t kVdspChunk = 16'777'216;

void write_host_ptr_to_mtl_buffer(id<MTLBuffer> buf,
                                  size_t dst_elem_offset,
                                  Precision prec,
                                  const double* src,
                                  size_t count) {
  if (count == 0) return;
  if (prec == Precision::F32) {
    float* dst = static_cast<float*>([buf contents]) + dst_elem_offset;
    size_t done = 0;
    while (done < count) {
      size_t blk = std::min(kVdspChunk, count - done);
      vDSP_vdpsp(src + done, 1, dst + done, 1, static_cast<vDSP_Length>(blk));
      done += blk;
    }
  } else {
    Df64Host* dst = static_cast<Df64Host*>([buf contents]) + dst_elem_offset;
    for (size_t i = 0; i < count; ++i) {
      dst[i] = double_to_df64(src[i]);
    }
  }
}

void write_host_to_mtl_buffer(id<MTLBuffer> buf, Precision prec, const std::vector<double>& src) {
  write_host_ptr_to_mtl_buffer(buf, 0, prec, src.data(), src.size());
}

void read_mtl_buffer_to_host_ptr(id<MTLBuffer> buf, Precision prec, double* dst, size_t count) {
  if (count == 0) return;
  if (prec == Precision::F32) {
    const float* src = static_cast<const float*>([buf contents]);
    size_t done = 0;
    while (done < count) {
      size_t blk = std::min(kVdspChunk, count - done);
      vDSP_vspdp(src + done, 1, dst + done, 1, static_cast<vDSP_Length>(blk));
      done += blk;
    }
  } else {
    const Df64Host* src = static_cast<const Df64Host*>([buf contents]);
    for (size_t i = 0; i < count; ++i) {
      dst[i] = df64_to_double(src[i]);
    }
  }
}

std::vector<double> read_mtl_buffer_to_host(id<MTLBuffer> buf, Precision prec, size_t count) {
  std::vector<double> out(count, 0.0);
  read_mtl_buffer_to_host_ptr(buf, prec, out.data(), count);
  return out;
}

void check_cmd_buffer_status(id<MTLCommandBuffer> cmdBuf) {
  if ([cmdBuf status] == MTLCommandBufferStatusError) {
    NSError* err = [cmdBuf error];
    std::string msg = err ? [[err localizedDescription] UTF8String] : "unknown GPU command error";
    throw std::runtime_error("Metal command buffer execution failed: " + msg);
  }
}

id<MTLDevice> shared_metal_device() {
  static id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
  return dev;
}

struct PlanRuntime;

struct StepRuntime {
  std::unique_ptr<PlanRuntime> sub_rt;
  id<MTLBuffer> scratch_carry = nil;
  id<MTLBuffer> full_traj = nil;
  id<MTLBuffer> adj_carry = nil;
  id<MTLBuffer> next_adj = nil;
};

struct PlanRuntime {
  std::vector<id<MTLBuffer>> buffers;
  std::vector<StepRuntime> steps;
  size_t logical_buffers = 0;
  size_t physical_buffers = 0;
  size_t logical_bytes = 0;
  size_t physical_bytes = 0;
};

}  // namespace

bool metal_gpu_available() {
  @autoreleasepool {
    return shared_metal_device() != nil;
  }
}

std::string metal_device_name() {
  @autoreleasepool {
    id<MTLDevice> dev = shared_metal_device();
    if (!dev) return "unavailable";
    return std::string([[dev name] UTF8String]);
  }
}

struct MetalCompiledGraph::Impl {
  IRGraph graph;
  CompiledMSL compiled;
  id<MTLDevice> device = nil;
  id<MTLCommandQueue> queue = nil;
  id<MTLLibrary> library = nil;
  std::unordered_map<std::string, id<MTLComputePipelineState>> pipelines;

  id<MTLComputePipelineState> pso_zero = nil;
  id<MTLComputePipelineState> pso_copy_slice = nil;
  id<MTLComputePipelineState> pso_add_slice = nil;
  id<MTLComputePipelineState> pso_shift_carry = nil;
  id<MTLComputePipelineState> pso_bwd_shift_adj = nil;
  id<MTLComputePipelineState> pso_adam_step = nil;
  id<MTLComputePipelineState> pso_sgd_step = nil;
  id<MTLComputePipelineState> pso_chunk_sum_sq = nil;
  id<MTLComputePipelineState> pso_finalize_clip_scale = nil;

  std::unique_ptr<PlanRuntime> root_rt;
  std::vector<id<MTLBuffer>> opt_m_bufs;
  std::vector<id<MTLBuffer>> opt_v_bufs;

  void ensure_root_runtime() {
    bool needs_init = !root_rt || (root_rt->steps.empty() && !compiled.root_plan.steps.empty());
    if (!needs_init) {
      for (int p_bid : compiled.root_plan.param_bufs) {
        if (p_bid >= 0 &&
            (static_cast<size_t>(p_bid) >= root_rt->buffers.size() ||
             root_rt->buffers[static_cast<size_t>(p_bid)] == nil)) {
          needs_init = true;
          break;
        }
      }
    }
    if (needs_init) {
      root_rt = init_plan_runtime(compiled.root_plan);
    }
  }

  size_t elem_bytes() const { return compiled.precision == Precision::F32 ? 4 : 8; }

  id<MTLBuffer> alloc_shared_buffer(int64_t numel) {
    NSUInteger nbytes =
        static_cast<NSUInteger>(std::max<int64_t>(16, std::max<int64_t>(1, numel) *
                                                          static_cast<int64_t>(elem_bytes())));
    id<MTLBuffer> b = [device newBufferWithLength:nbytes options:MTLResourceStorageModeShared];
    if (!b) {
      throw std::runtime_error("Metal buffer allocation failed for " + std::to_string(nbytes) +
                               " bytes");
    }
    // macOS IOGPU zero-fills new kernel pages; avoid multi-GB single-core CPU page-fault
    // memset storms on large activation buffers that every kernel overwrites anyway.
    if (nbytes <= 65536) {
      std::memset([b contents], 0, nbytes);
    }
    return b;
  }

  id<MTLComputePipelineState> build_pso(const std::string& fn_name) {
    auto it = pipelines.find(fn_name);
    if (it != pipelines.end()) return it->second;

    NSString* nsName = [NSString stringWithUTF8String:fn_name.c_str()];
    id<MTLFunction> fn = [library newFunctionWithName:nsName];
    if (!fn) {
      throw std::runtime_error("Metal library missing shader function: " + fn_name);
    }
    NSError* err = nil;
    id<MTLComputePipelineState> pso = [device newComputePipelineStateWithFunction:fn error:&err];
    if (!pso) {
      std::string msg = err ? [[err localizedDescription] UTF8String] : "unknown error";
      throw std::runtime_error("Metal pipeline state creation failed for '" + fn_name +
                               "': " + msg);
    }
    pipelines[fn_name] = pso;
    return pso;
  }

  size_t aligned_buffer_bytes(int64_t numel) const {
    return static_cast<size_t>(std::max<int64_t>(
        16, std::max<int64_t>(1, numel) * static_cast<int64_t>(elem_bytes())));
  }

  std::unique_ptr<PlanRuntime> init_plan_runtime(const MetalGraphPlan& plan,
                                                 const std::vector<int>& extra_pinned = {}) {
    auto rt = std::make_unique<PlanRuntime>();
    const size_t B = plan.buffers.size();
    const size_t S = plan.steps.size();
    rt->buffers.resize(B, nil);
    rt->logical_buffers = B;
    for (size_t i = 0; i < B; ++i) {
      rt->logical_bytes += aligned_buffer_bytes(plan.buffers[i].numel);
    }

    if (!compiled.reuse_buffers || S == 0 || B == 0) {
      for (size_t i = 0; i < B; ++i) {
        const auto& spec = plan.buffers[i];
        id<MTLBuffer> buf = alloc_shared_buffer(spec.numel);
        if (spec.is_const) {
          write_host_to_mtl_buffer(buf, compiled.precision, spec.const_values);
        }
        rt->buffers[i] = buf;
        rt->physical_buffers += 1;
        rt->physical_bytes += aligned_buffer_bytes(spec.numel);
      }
    } else {
      std::vector<char> pinned(B, 0);
      auto mark_pin = [&](int bid) {
        if (bid >= 0 && static_cast<size_t>(bid) < B) {
          pinned[static_cast<size_t>(bid)] = 1;
        }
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
        if (st.kind == MetalStep::Kind::Kernel) {
          for (int bid : st.buffer_args) touch(bid, s_idx);
        } else if (st.kind == MetalStep::Kind::Scan) {
          touch(st.init_window_buf, s_idx);
          touch(st.ys_buf, s_idx);
          for (int bid : st.outer_seq_bufs) touch(bid, s_idx);
          for (int bid : st.outer_cap_bufs) touch(bid, s_idx);
        } else if (st.kind == MetalStep::Kind::ScanBwd) {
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
          // 1. Best-fit free slot with capacity in [ne, 4 * ne]
          for (size_t fi = 0; fi < free_slots.size(); ++fi) {
            int64_t cap = slot_max_numel[static_cast<size_t>(free_slots[fi])];
            if (cap >= ne && cap <= ne * 4 && (chosen_pos < 0 || cap < best_cap)) {
              chosen_pos = static_cast<int>(fi);
              best_cap = cap;
            }
          }
          // 2. Growable free slot with capacity in [ne / 4, ne)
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
        // Release buffers whose final reader finished at step s_idx strictly AFTER starts_at[s_idx]
        for (int bid : ends_at[s_idx]) {
          free_slots.push_back(buf_to_slot[static_cast<size_t>(bid)]);
        }
      }

      std::vector<id<MTLBuffer>> slot_bufs(slot_max_numel.size(), nil);
      for (size_t sl = 0; sl < slot_max_numel.size(); ++sl) {
        slot_bufs[sl] = alloc_shared_buffer(slot_max_numel[sl]);
        rt->physical_buffers += 1;
        rt->physical_bytes += aligned_buffer_bytes(slot_max_numel[sl]);
      }

      for (size_t i = 0; i < B; ++i) {
        const auto& spec = plan.buffers[i];
        if (pinned[i]) {
          id<MTLBuffer> buf = alloc_shared_buffer(spec.numel);
          if (spec.is_const) {
            write_host_to_mtl_buffer(buf, compiled.precision, spec.const_values);
          }
          rt->buffers[i] = buf;
          rt->physical_buffers += 1;
          rt->physical_bytes += aligned_buffer_bytes(spec.numel);
        } else if (buf_to_slot[i] >= 0) {
          rt->buffers[i] = slot_bufs[static_cast<size_t>(buf_to_slot[i])];
        } else {
          // Dead unreferenced transient buffer: allocate minimal 1-element placeholder
          rt->buffers[i] = alloc_shared_buffer(1);
          rt->physical_buffers += 1;
          rt->physical_bytes += aligned_buffer_bytes(1);
        }
      }
    }

    rt->steps.resize(S);
    for (size_t i = 0; i < S; ++i) {
      const auto& st = plan.steps[i];
      auto& srt = rt->steps[i];
      if (st.kind == MetalStep::Kind::Kernel) {
        build_pso(st.kernel_name);
      } else if (st.kind == MetalStep::Kind::Scan) {
        std::vector<int> sub_pins = {st.sub_carry_in_buf, st.sub_step_out_buf};
        sub_pins.insert(sub_pins.end(), st.sub_seq_in_bufs.begin(), st.sub_seq_in_bufs.end());
        sub_pins.insert(sub_pins.end(), st.sub_cap_in_bufs.begin(), st.sub_cap_in_bufs.end());
        srt.sub_rt = init_plan_runtime(*st.sub_plan, sub_pins);
        srt.scratch_carry = alloc_shared_buffer(st.scan_lag * st.scan_carry_dim);
        rt->logical_buffers += srt.sub_rt->logical_buffers + 1;
        rt->physical_buffers += srt.sub_rt->physical_buffers + 1;
        rt->logical_bytes +=
            srt.sub_rt->logical_bytes + aligned_buffer_bytes(st.scan_lag * st.scan_carry_dim);
        rt->physical_bytes +=
            srt.sub_rt->physical_bytes + aligned_buffer_bytes(st.scan_lag * st.scan_carry_dim);
      } else if (st.kind == MetalStep::Kind::ScanBwd) {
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
        srt.full_traj = alloc_shared_buffer(ft_n);
        srt.adj_carry = alloc_shared_buffer(kd_n);
        srt.next_adj = alloc_shared_buffer(kd_n);
        size_t aux_bytes = aligned_buffer_bytes(ft_n) + 2 * aligned_buffer_bytes(kd_n);
        rt->logical_buffers += srt.sub_rt->logical_buffers + 3;
        rt->physical_buffers += srt.sub_rt->physical_buffers + 3;
        rt->logical_bytes += srt.sub_rt->logical_bytes + aux_bytes;
        rt->physical_bytes += srt.sub_rt->physical_bytes + aux_bytes;
      }
    }
    return rt;
  }

  void dispatch_1d(id<MTLComputeCommandEncoder> enc, uint32_t count) {
    uint32_t n = std::max<uint32_t>(1, count);
    uint32_t tg = std::min<uint32_t>(256, n);
    uint32_t groups = (n + tg - 1) / tg;
    [enc dispatchThreadgroups:MTLSizeMake(groups, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
  }

  void encode_zero(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> dst, uint32_t count) {
    if (count == 0) return;
    [enc setComputePipelineState:pso_zero];
    [enc setBuffer:dst offset:0 atIndex:0];
    [enc setBytes:&count length:sizeof(uint32_t) atIndex:1];
    dispatch_1d(enc, count);
  }

  void encode_copy_slice(id<MTLComputeCommandEncoder> enc,
                         id<MTLBuffer> src,
                         uint32_t src_off,
                         id<MTLBuffer> dst,
                         uint32_t dst_off,
                         uint32_t count) {
    if (count == 0) return;
    MslUInt3 p{src_off, dst_off, count, 0};
    [enc setComputePipelineState:pso_copy_slice];
    [enc setBuffer:src offset:0 atIndex:0];
    [enc setBuffer:dst offset:0 atIndex:1];
    [enc setBytes:&p length:sizeof(MslUInt3) atIndex:2];
    dispatch_1d(enc, count);
  }

  void encode_add_slice(id<MTLComputeCommandEncoder> enc,
                        id<MTLBuffer> src,
                        uint32_t src_off,
                        id<MTLBuffer> dst,
                        uint32_t dst_off,
                        uint32_t count) {
    if (count == 0) return;
    MslUInt3 p{src_off, dst_off, count, 0};
    [enc setComputePipelineState:pso_add_slice];
    [enc setBuffer:src offset:0 atIndex:0];
    [enc setBuffer:dst offset:0 atIndex:1];
    [enc setBytes:&p length:sizeof(MslUInt3) atIndex:2];
    dispatch_1d(enc, count);
  }

  void encode_shift_carry(id<MTLComputeCommandEncoder> enc,
                          id<MTLBuffer> old_c,
                          id<MTLBuffer> y_s,
                          id<MTLBuffer> new_c,
                          uint32_t K,
                          uint32_t D) {
    uint32_t kd_total = K * D;
    if (kd_total == 0) return;
    MslUInt2 kd{K, D};
    [enc setComputePipelineState:pso_shift_carry];
    [enc setBuffer:old_c offset:0 atIndex:0];
    [enc setBuffer:y_s offset:0 atIndex:1];
    [enc setBuffer:new_c offset:0 atIndex:2];
    [enc setBytes:&kd length:sizeof(MslUInt2) atIndex:3];
    dispatch_1d(enc, kd_total);
  }

  void encode_bwd_shift_adj(id<MTLComputeCommandEncoder> enc,
                            id<MTLBuffer> d_carry_s,
                            id<MTLBuffer> old_adj,
                            id<MTLBuffer> new_adj,
                            uint32_t K,
                            uint32_t D) {
    uint32_t kd_total = K * D;
    if (kd_total == 0) return;
    MslUInt2 kd{K, D};
    [enc setComputePipelineState:pso_bwd_shift_adj];
    [enc setBuffer:d_carry_s offset:0 atIndex:0];
    [enc setBuffer:old_adj offset:0 atIndex:1];
    [enc setBuffer:new_adj offset:0 atIndex:2];
    [enc setBytes:&kd length:sizeof(MslUInt2) atIndex:3];
    dispatch_1d(enc, kd_total);
  }

  void encode_chunk_sum_sq(id<MTLComputeCommandEncoder> enc,
                           id<MTLBuffer> g_buf,
                           id<MTLBuffer> partial_sq_buf,
                           uint32_t count,
                           uint32_t out_base_idx,
                           uint32_t num_groups) {
    if (count == 0 || num_groups == 0) return;
    MslUInt3 info{count, out_base_idx, num_groups * 256u, 0};
    [enc setComputePipelineState:pso_chunk_sum_sq];
    [enc setBuffer:g_buf offset:0 atIndex:0];
    [enc setBuffer:partial_sq_buf offset:0 atIndex:1];
    [enc setBytes:&info length:sizeof(MslUInt3) atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(num_groups, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  }

  void encode_finalize_clip_scale(id<MTLComputeCommandEncoder> enc,
                                  id<MTLBuffer> partial_sq_buf,
                                  id<MTLBuffer> clip_scale_buf,
                                  double max_norm,
                                  uint32_t num_partials) {
    [enc setComputePipelineState:pso_finalize_clip_scale];
    [enc setBuffer:partial_sq_buf offset:0 atIndex:0];
    [enc setBuffer:clip_scale_buf offset:0 atIndex:1];
    if (compiled.precision == Precision::F32) {
      float hp[2] = {static_cast<float>(max_norm), 1e-12f};
      [enc setBytes:hp length:sizeof(hp) atIndex:2];
    } else {
      Df64Host hp[2] = {double_to_df64(max_norm), double_to_df64(1e-12)};
      [enc setBytes:hp length:sizeof(hp) atIndex:2];
    }
    [enc setBytes:&num_partials length:sizeof(uint32_t) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  }

  void encode_adam_step(id<MTLComputeCommandEncoder> enc,
                        id<MTLBuffer> x_buf,
                        id<MTLBuffer> g_buf,
                        id<MTLBuffer> m_buf,
                        id<MTLBuffer> v_buf,
                        id<MTLBuffer> clip_scale_buf,
                        double lr,
                        double b1,
                        double om_b1,
                        double b2,
                        double om_b2,
                        double bc1,
                        double bc2,
                        double eps,
                        double lo_v,
                        double hi_v,
                        double wd_keep,
                        const MslUInt4& meta) {
    if (meta.x == 0) return;
    [enc setComputePipelineState:pso_adam_step];
    [enc setBuffer:x_buf offset:0 atIndex:0];
    [enc setBuffer:g_buf offset:0 atIndex:1];
    [enc setBuffer:m_buf offset:0 atIndex:2];
    [enc setBuffer:v_buf offset:0 atIndex:3];
    if (compiled.precision == Precision::F32) {
      float hp[11] = {static_cast<float>(lr),      static_cast<float>(b1),
                      static_cast<float>(om_b1),   static_cast<float>(b2),
                      static_cast<float>(om_b2),   static_cast<float>(bc1),
                      static_cast<float>(bc2),     static_cast<float>(eps),
                      static_cast<float>(lo_v),    static_cast<float>(hi_v),
                      static_cast<float>(wd_keep)};
      [enc setBytes:hp length:sizeof(hp) atIndex:4];
    } else {
      Df64Host hp[11] = {double_to_df64(lr),      double_to_df64(b1),
                         double_to_df64(om_b1),   double_to_df64(b2),
                         double_to_df64(om_b2),   double_to_df64(bc1),
                         double_to_df64(bc2),     double_to_df64(eps),
                         double_to_df64(lo_v),    double_to_df64(hi_v),
                         double_to_df64(wd_keep)};
      [enc setBytes:hp length:sizeof(hp) atIndex:4];
    }
    [enc setBytes:&meta length:sizeof(MslUInt4) atIndex:5];
    [enc setBuffer:clip_scale_buf offset:0 atIndex:6];
    dispatch_1d(enc, meta.x);
  }

  void encode_sgd_step(id<MTLComputeCommandEncoder> enc,
                       id<MTLBuffer> x_buf,
                       id<MTLBuffer> g_buf,
                       id<MTLBuffer> m_buf,
                       id<MTLBuffer> clip_scale_buf,
                       double lr,
                       double lo_v,
                       double hi_v,
                       double wd_keep,
                       double momentum,
                       const MslUInt4& meta) {
    if (meta.x == 0) return;
    [enc setComputePipelineState:pso_sgd_step];
    [enc setBuffer:x_buf offset:0 atIndex:0];
    [enc setBuffer:g_buf offset:0 atIndex:1];
    [enc setBuffer:m_buf offset:0 atIndex:2];
    if (compiled.precision == Precision::F32) {
      float hp[5] = {static_cast<float>(lr), static_cast<float>(lo_v), static_cast<float>(hi_v),
                     static_cast<float>(wd_keep), static_cast<float>(momentum)};
      [enc setBytes:hp length:sizeof(hp) atIndex:3];
    } else {
      Df64Host hp[5] = {double_to_df64(lr), double_to_df64(lo_v), double_to_df64(hi_v),
                        double_to_df64(wd_keep), double_to_df64(momentum)};
      [enc setBytes:hp length:sizeof(hp) atIndex:3];
    }
    [enc setBytes:&meta length:sizeof(MslUInt4) atIndex:4];
    [enc setBuffer:clip_scale_buf offset:0 atIndex:5];
    dispatch_1d(enc, meta.x);
  }

  void encode_plan(id<MTLComputeCommandEncoder> enc,
                   const MetalGraphPlan& plan,
                   PlanRuntime& rt) {
    for (size_t i = 0; i < plan.steps.size(); ++i) {
      const auto& st = plan.steps[i];
      auto& srt = rt.steps[i];

      if (st.kind == MetalStep::Kind::Kernel) {
        id<MTLComputePipelineState> pso = pipelines.at(st.kernel_name);
        [enc setComputePipelineState:pso];
        for (size_t b = 0; b < st.buffer_args.size(); ++b) {
          id<MTLBuffer> arg_buf = rt.buffers[static_cast<size_t>(st.buffer_args[b])];
          [enc setBuffer:arg_buf offset:0 atIndex:static_cast<NSUInteger>(b)];
        }
        [enc dispatchThreadgroups:MTLSizeMake(st.groups_x, st.groups_y, st.groups_z)
            threadsPerThreadgroup:MTLSizeMake(st.tg_x, st.tg_y, st.tg_z)];
      } else if (st.kind == MetalStep::Kind::Scan) {
        const uint32_t S = static_cast<uint32_t>(st.scan_steps);
        const uint32_t K = static_cast<uint32_t>(st.scan_lag);
        const uint32_t D = static_cast<uint32_t>(st.scan_carry_dim);
        auto& sub_rt = *srt.sub_rt;

        id<MTLBuffer> sub_carry = sub_rt.buffers[static_cast<size_t>(st.sub_carry_in_buf)];
        id<MTLBuffer> sub_out = sub_rt.buffers[static_cast<size_t>(st.sub_step_out_buf)];
        id<MTLBuffer> outer_init = rt.buffers[static_cast<size_t>(st.init_window_buf)];
        id<MTLBuffer> outer_ys = rt.buffers[static_cast<size_t>(st.ys_buf)];

        encode_copy_slice(enc, outer_init, 0, sub_carry, 0, K * D);
        for (size_t c = 0; c < st.outer_cap_bufs.size(); ++c) {
          encode_copy_slice(enc, rt.buffers[static_cast<size_t>(st.outer_cap_bufs[c])], 0,
                            sub_rt.buffers[static_cast<size_t>(st.sub_cap_in_bufs[c])], 0,
                            static_cast<uint32_t>(st.cap_elem_sizes[c]));
        }

        for (uint32_t s = 0; s < S; ++s) {
          for (size_t m = 0; m < st.outer_seq_bufs.size(); ++m) {
            uint32_t esz = static_cast<uint32_t>(st.seq_elem_sizes[m]);
            encode_copy_slice(enc, rt.buffers[static_cast<size_t>(st.outer_seq_bufs[m])], s * esz,
                              sub_rt.buffers[static_cast<size_t>(st.sub_seq_in_bufs[m])], 0, esz);
          }
          encode_plan(enc, *st.sub_plan, sub_rt);
          encode_copy_slice(enc, sub_out, 0, outer_ys, s * D, D);
          if (K == 1) {
            encode_copy_slice(enc, sub_out, 0, sub_carry, 0, D);
          } else {
            encode_shift_carry(enc, sub_carry, sub_out, srt.scratch_carry, K, D);
            encode_copy_slice(enc, srt.scratch_carry, 0, sub_carry, 0, K * D);
          }
        }
      } else if (st.kind == MetalStep::Kind::ScanBwd) {
        const uint32_t S = static_cast<uint32_t>(st.scan_steps);
        const uint32_t K = static_cast<uint32_t>(st.scan_lag);
        const uint32_t D = static_cast<uint32_t>(st.scan_carry_dim);
        auto& sub_rt = *srt.sub_rt;

        id<MTLBuffer> outer_init = rt.buffers[static_cast<size_t>(st.init_window_buf)];
        id<MTLBuffer> outer_ys = rt.buffers[static_cast<size_t>(st.ys_buf)];
        id<MTLBuffer> outer_dys = rt.buffers[static_cast<size_t>(st.d_ys_buf)];
        id<MTLBuffer> packed_out = rt.buffers[static_cast<size_t>(st.packed_out_buf)];

        id<MTLBuffer> sub_carry = sub_rt.buffers[static_cast<size_t>(st.sub_carry_in_buf)];
        id<MTLBuffer> sub_dy = sub_rt.buffers[static_cast<size_t>(st.sub_dy_in_buf)];
        id<MTLBuffer> sub_d_carry = sub_rt.buffers[static_cast<size_t>(st.sub_d_carry_out_buf)];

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

        encode_zero(enc, packed_out, packed_total);
        encode_zero(enc, srt.adj_carry, K * D);
        encode_copy_slice(enc, outer_init, 0, srt.full_traj, 0, K * D);
        encode_copy_slice(enc, outer_ys, 0, srt.full_traj, K * D, S * D);

        for (size_t c = 0; c < st.outer_cap_bufs.size(); ++c) {
          encode_copy_slice(enc, rt.buffers[static_cast<size_t>(st.outer_cap_bufs[c])], 0,
                            sub_rt.buffers[static_cast<size_t>(st.sub_cap_in_bufs[c])], 0,
                            static_cast<uint32_t>(st.cap_elem_sizes[c]));
        }

        for (int64_t s_signed = static_cast<int64_t>(S) - 1; s_signed >= 0; --s_signed) {
          uint32_t s = static_cast<uint32_t>(s_signed);
          encode_copy_slice(enc, srt.full_traj, s * D, sub_carry, 0, K * D);
          encode_copy_slice(enc, outer_dys, s * D, sub_dy, 0, D);
          encode_add_slice(enc, srt.adj_carry, (K - 1) * D, sub_dy, 0, D);

          for (size_t m = 0; m < st.outer_seq_bufs.size(); ++m) {
            uint32_t esz = static_cast<uint32_t>(st.seq_elem_sizes[m]);
            encode_copy_slice(enc, rt.buffers[static_cast<size_t>(st.outer_seq_bufs[m])], s * esz,
                              sub_rt.buffers[static_cast<size_t>(st.sub_seq_in_bufs[m])], 0, esz);
          }

          encode_plan(enc, *st.sub_plan, sub_rt);

          if (K == 1) {
            encode_copy_slice(enc, sub_d_carry, 0, srt.adj_carry, 0, D);
          } else {
            encode_bwd_shift_adj(enc, sub_d_carry, srt.adj_carry, srt.next_adj, K, D);
            encode_copy_slice(enc, srt.next_adj, 0, srt.adj_carry, 0, K * D);
          }

          for (size_t m = 0; m < st.outer_seq_bufs.size(); ++m) {
            uint32_t esz = static_cast<uint32_t>(st.seq_elem_sizes[m]);
            encode_copy_slice(enc, sub_rt.buffers[static_cast<size_t>(st.sub_d_seq_out_bufs[m])], 0,
                              packed_out, d_seq_off[m] + s * esz, esz);
          }
          for (size_t c = 0; c < st.outer_cap_bufs.size(); ++c) {
            uint32_t cesz = static_cast<uint32_t>(st.cap_elem_sizes[c]);
            encode_add_slice(enc, sub_rt.buffers[static_cast<size_t>(st.sub_d_cap_out_bufs[c])], 0,
                             packed_out, d_cap_off[c], cesz);
          }
        }

        encode_copy_slice(enc, srt.adj_carry, 0, packed_out, 0, K * D);
      }
    }
  }
};

id<MTLCommandQueue> shared_metal_queue() {
  id<MTLDevice> dev = shared_metal_device();
  if (!dev) return nil;
  static id<MTLCommandQueue> q = [dev newCommandQueue];
  return q;
}

struct CachedShaderEntry {
  id<MTLLibrary> library = nil;
  std::unordered_map<std::string, id<MTLComputePipelineState>> pipelines;
};

CachedShaderEntry& get_or_compile_shader_library(id<MTLDevice> dev, const std::string& msl_source) {
  static std::unordered_map<std::string, CachedShaderEntry> s_cache;
  auto it = s_cache.find(msl_source);
  if (it != s_cache.end()) return it->second;

  if (s_cache.size() >= 256) {
    s_cache.clear();
  }

  MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
  // Preserve exact IEEE-754 rounding so Knuth 2Sum `(a - (s - v)) + (b - v)` in DF64
  // is never algebraically folded by fast-math optimizations!
  if (@available(macOS 15.0, *)) {
    opts.mathMode = MTLMathModeSafe;
    opts.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
  } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
    opts.fastMathEnabled = NO;
#pragma clang diagnostic pop
  }

  NSString* mslSrc = [NSString stringWithUTF8String:msl_source.c_str()];
  NSError* err = nil;
  id<MTLLibrary> lib = [dev newLibraryWithSource:mslSrc options:opts error:&err];
  if (!lib) {
    std::string msg = err ? [[err localizedDescription] UTF8String] : "unknown error";
    throw std::runtime_error("Metal shader compilation failed: " + msg);
  }
  auto [ins_it, _] = s_cache.emplace(msl_source, CachedShaderEntry{lib, {}});
  return ins_it->second;
}

MetalCompiledGraph::MetalCompiledGraph(const IRGraph& g, const CompiledMSL& compiled)
    : impl_(std::make_unique<Impl>()) {
  @autoreleasepool {
    validate_msl_static(compiled);
    impl_->graph = g;
    impl_->compiled = compiled;
    impl_->device = shared_metal_device();
    if (!impl_->device) {
      throw std::runtime_error(
          "Metal GPU device unavailable (MTLCreateSystemDefaultDevice returned nil)");
    }
    impl_->queue = shared_metal_queue();
    if (!impl_->queue) {
      throw std::runtime_error("Metal command queue creation failed");
    }

    auto& cached = get_or_compile_shader_library(impl_->device, compiled.msl_source);
    impl_->library = cached.library;
    impl_->pipelines = cached.pipelines;

    impl_->pso_zero = impl_->build_pso("k_util_zero");
    impl_->pso_copy_slice = impl_->build_pso("k_util_copy_slice");
    impl_->pso_add_slice = impl_->build_pso("k_util_add_slice");
    impl_->pso_shift_carry = impl_->build_pso("k_util_shift_carry");
    impl_->pso_bwd_shift_adj = impl_->build_pso("k_util_bwd_shift_adj");
    impl_->pso_adam_step = impl_->build_pso("k_util_adam_step");
    impl_->pso_sgd_step = impl_->build_pso("k_util_sgd_step");
    impl_->pso_chunk_sum_sq = impl_->build_pso("k_util_chunk_sum_sq");
    impl_->pso_finalize_clip_scale = impl_->build_pso("k_util_finalize_clip_scale");

    impl_->root_rt = impl_->init_plan_runtime(impl_->compiled.root_plan);
    cached.pipelines = impl_->pipelines;
  }
}

MetalCompiledGraph::~MetalCompiledGraph() = default;
MetalCompiledGraph::MetalCompiledGraph(MetalCompiledGraph&&) noexcept = default;
MetalCompiledGraph& MetalCompiledGraph::operator=(MetalCompiledGraph&&) noexcept = default;

Precision MetalCompiledGraph::precision() const { return impl_->compiled.precision; }
size_t MetalCompiledGraph::logical_buffer_count() const { return impl_->root_rt->logical_buffers; }
size_t MetalCompiledGraph::physical_buffer_count() const { return impl_->root_rt->physical_buffers; }
size_t MetalCompiledGraph::logical_buffer_bytes() const { return impl_->root_rt->logical_bytes; }
size_t MetalCompiledGraph::physical_buffer_bytes() const { return impl_->root_rt->physical_bytes; }

std::vector<std::vector<double>> MetalCompiledGraph::run(const ExecutionInputs& in) {
  @autoreleasepool {
    impl_->ensure_root_runtime();
    const auto& g = impl_->graph;
    const auto& plan = impl_->compiled.root_plan;
    auto& rt = *impl_->root_rt;

    if (!in.params.empty() && in.params.size() != g.params.size()) {
      throw std::runtime_error("MetalCompiledGraph::run: parameter count mismatch");
    }

    for (size_t i = 0; i < g.params.size(); ++i) {
      const auto& vals = in.params.empty() ? g.params[i].init_values : in.params[i];
      int bid = plan.param_bufs[i];
      write_host_to_mtl_buffer(rt.buffers[static_cast<size_t>(bid)], impl_->compiled.precision,
                               vals);
    }

    for (const auto& inp : g.inputs) {
      auto it = in.inputs.find(inp.name);
      const auto& vals = (it != in.inputs.end()) ? it->second : inp.default_values;
      int bid = plan.input_bufs.at(inp.name);
      write_host_to_mtl_buffer(rt.buffers[static_cast<size_t>(bid)], impl_->compiled.precision,
                               vals);
    }

    id<MTLCommandBuffer> cmdBuf = [impl_->queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cmdBuf computeCommandEncoder];
    impl_->encode_plan(enc, plan, rt);
    [enc endEncoding];
    [cmdBuf commit];
    [cmdBuf waitUntilCompleted];
    check_cmd_buffer_status(cmdBuf);

    std::vector<std::vector<double>> outs;
    outs.reserve(g.outputs.size());
    for (size_t i = 0; i < g.outputs.size(); ++i) {
      size_t count = static_cast<size_t>(shape_numel(g.node(g.outputs[i]).shape));
      int bid = plan.output_bufs[i];
      outs.push_back(read_mtl_buffer_to_host(rt.buffers[static_cast<size_t>(bid)],
                                             impl_->compiled.precision, count));
    }
    return outs;
  }
}

void MetalCompiledGraph::run_first_order_steps(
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
  @autoreleasepool {
    impl_->ensure_root_runtime();
    const auto& g = impl_->graph;
    const auto& plan = impl_->compiled.root_plan;
    auto& rt = *impl_->root_rt;
    const Precision prec = impl_->compiled.precision;
    const size_t P = g.params.size();

    if (steps <= 0 || P == 0 || total_dim == 0) return;
    if (param_bounds.size() != P) {
      throw std::runtime_error("MetalCompiledGraph::run_first_order_steps: param_bounds mismatch");
    }
    if (g.outputs.size() < 2 + P) {
      throw std::runtime_error(
          "MetalCompiledGraph::run_first_order_steps: graph lacks VJP parameter gradient outputs");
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
      throw std::runtime_error("MetalCompiledGraph::run_first_order_steps: total_dim mismatch");
    }

    // 1. Upload initial parameters and first/second moments once.
    // On Unified Memory Macs with >=16M params (`>=384 MB` host double vectors, `41.5 GB` at 1.73B),
    // immediately release host `std::vector<double>` copies after uploading each group to Metal so
    // CPU double vectors and Metal GPU float32 buffers NEVER coexist during the training loop!
    const bool offload_host_doubles =
        (total_dim >= 16'777'216 && host_vec_x != nullptr && host_vec_m != nullptr &&
         (!is_adam || host_vec_v != nullptr));

    const double* src_x = offload_host_doubles ? host_vec_x->data() : flat_x;
    for (size_t p = 0; p < P; ++p) {
      int p_bid = plan.param_bufs[p];
      write_host_ptr_to_mtl_buffer(rt.buffers[static_cast<size_t>(p_bid)], 0, prec,
                                   src_x + offsets[p], sizes[p]);
    }
    if (offload_host_doubles) {
      host_vec_x->clear();
      host_vec_x->shrink_to_fit();
      malloc_zone_pressure_relief(nullptr, 0);
    }

    if (impl_->opt_m_bufs.size() != P) {
      impl_->opt_m_bufs.resize(P, nil);
      for (size_t p = 0; p < P; ++p) {
        impl_->opt_m_bufs[p] = impl_->alloc_shared_buffer(static_cast<int64_t>(sizes[p]));
      }
    }
    const double* src_m = offload_host_doubles ? host_vec_m->data() : flat_m;
    for (size_t p = 0; p < P; ++p) {
      write_host_ptr_to_mtl_buffer(impl_->opt_m_bufs[p], 0, prec, src_m + offsets[p], sizes[p]);
    }
    if (offload_host_doubles) {
      host_vec_m->clear();
      host_vec_m->shrink_to_fit();
      malloc_zone_pressure_relief(nullptr, 0);
    }

    if (is_adam) {
      if (impl_->opt_v_bufs.size() != P) {
        impl_->opt_v_bufs.resize(P, nil);
        for (size_t p = 0; p < P; ++p) {
          impl_->opt_v_bufs[p] = impl_->alloc_shared_buffer(static_cast<int64_t>(sizes[p]));
        }
      }
      const double* src_v = offload_host_doubles ? host_vec_v->data() : flat_v;
      for (size_t p = 0; p < P; ++p) {
        write_host_ptr_to_mtl_buffer(impl_->opt_v_bufs[p], 0, prec, src_v + offsets[p], sizes[p]);
      }
      if (offload_host_doubles) {
        host_vec_v->clear();
        host_vec_v->shrink_to_fit();
        malloc_zone_pressure_relief(nullptr, 0);
      }
    }

    // 2. Upload static inputs once, and build race-free 2-slot staging buffers for dynamic inputs
    std::unordered_set<std::string> dyn_set(dynamic_input_names.begin(), dynamic_input_names.end());
    for (const auto& inp : g.inputs) {
      if (dyn_set.count(inp.name) > 0) continue;
      auto it = static_inputs.find(inp.name);
      const auto& vals = (it != static_inputs.end()) ? it->second : inp.default_values;
      int bid = plan.input_bufs.at(inp.name);
      write_host_to_mtl_buffer(rt.buffers[static_cast<size_t>(bid)], prec, vals);
    }

    const int steps_per_cmd =
        std::min(steps, (total_dim >= 4'000'000) ? 1 : ((total_dim >= 200'000) ? 4 : 16));
    const size_t K_dyn = dynamic_input_names.size();
    std::vector<int> dyn_bids(K_dyn, -1);
    std::vector<int64_t> dyn_numels(K_dyn, 0);
    std::vector<id<MTLBuffer>> staging_bufs(K_dyn, nil);
    for (size_t k = 0; k < K_dyn; ++k) {
      int bid = plan.input_bufs.at(dynamic_input_names[k]);
      int64_t ne = plan.buffers[static_cast<size_t>(bid)].numel;
      dyn_bids[k] = bid;
      dyn_numels[k] = ne;
      staging_bufs[k] = impl_->alloc_shared_buffer(2 * static_cast<int64_t>(steps_per_cmd) * ne);
    }

    // Guard rare algebraic graphs (e.g. f = x . y) where a gradient output buffer aliases a param buffer
    std::unordered_set<int> param_bid_set(plan.param_bufs.begin(), plan.param_bufs.end());
    std::vector<id<MTLBuffer>> grad_scratch(P, nil);
    for (size_t p = 0; p < P; ++p) {
      if (param_bid_set.count(plan.output_bufs[2 + p]) > 0) {
        grad_scratch[p] = impl_->alloc_shared_buffer(static_cast<int64_t>(sizes[p]));
      }
    }

    const bool use_clip = (grad_clip > 0.0);
    std::vector<uint32_t> clip_groups(P, 0);
    std::vector<uint32_t> clip_offsets(P, 0);
    uint32_t total_clip_partials = 0;
    if (use_clip) {
      for (size_t p = 0; p < P; ++p) {
        clip_offsets[p] = total_clip_partials;
        if (counts_u32[p] > 0) {
          uint32_t g_cnt = std::min<uint32_t>(16u, (counts_u32[p] + 255u) / 256u);
          clip_groups[p] = std::max<uint32_t>(1u, g_cnt);
          total_clip_partials += clip_groups[p];
        }
      }
    }
    id<MTLBuffer> partial_sq_buf =
        use_clip ? impl_->alloc_shared_buffer(std::max<int64_t>(1, total_clip_partials)) : nil;
    id<MTLBuffer> clip_scale_buf = impl_->alloc_shared_buffer(1);
    write_host_to_mtl_buffer(clip_scale_buf, prec, {1.0});

    // 3. Double-buffered GPU command loop: zero per-step weight/gradient host marshaling
    struct StepHP {
      double lr;
      double bc1;
      double bc2;
    };
    const double om_b1 = 1.0 - beta1;
    const double om_b2 = 1.0 - beta2;
    id<MTLCommandBuffer> in_flight[2] = {nil, nil};
    std::vector<std::vector<double>> dyn_vals(K_dyn);
    std::vector<StepHP> batch_hp;
    batch_hp.reserve(static_cast<size_t>(steps_per_cmd));

    int step_cursor = 0;
    int cmd_idx = 0;
    while (step_cursor < steps) {
      const int slot = cmd_idx & 1;
      if (in_flight[slot] != nil) {
        [in_flight[slot] waitUntilCompleted];
        check_cmd_buffer_status(in_flight[slot]);
        in_flight[slot] = nil;
      }

      const int chunk_n = std::min(steps_per_cmd, steps - step_cursor);
      batch_hp.resize(static_cast<size_t>(chunk_n));
      for (int s = 0; s < chunk_n; ++s) {
        double lr = 0.0, bc1 = 1.0, bc2 = 1.0;
        step_cb(step_cursor + s, lr, bc1, bc2, dyn_vals);
        batch_hp[static_cast<size_t>(s)] = StepHP{lr, bc1, bc2};
        for (size_t k = 0; k < K_dyn; ++k) {
          size_t expected = static_cast<size_t>(dyn_numels[k]);
          if (dyn_vals[k].size() != expected) {
            throw std::runtime_error(
                "MetalCompiledGraph::run_first_order_steps: dynamic input length mismatch");
          }
          size_t dst_off =
              static_cast<size_t>(slot * steps_per_cmd + s) * static_cast<size_t>(dyn_numels[k]);
          write_host_ptr_to_mtl_buffer(staging_bufs[k], dst_off, prec, dyn_vals[k].data(),
                                       expected);
        }
      }

      id<MTLCommandBuffer> cmdBuf = [impl_->queue commandBuffer];
      id<MTLComputeCommandEncoder> enc = [cmdBuf computeCommandEncoder];
      for (int s = 0; s < chunk_n; ++s) {
        for (size_t k = 0; k < K_dyn; ++k) {
          uint32_t src_off =
              static_cast<uint32_t>((slot * steps_per_cmd + s) * static_cast<int>(dyn_numels[k]));
          impl_->encode_copy_slice(enc, staging_bufs[k], src_off,
                                   rt.buffers[static_cast<size_t>(dyn_bids[k])], 0,
                                   static_cast<uint32_t>(dyn_numels[k]));
        }

        impl_->encode_plan(enc, plan, rt);

        for (size_t p = 0; p < P; ++p) {
          if (grad_scratch[p] != nil) {
            impl_->encode_copy_slice(enc,
                                     rt.buffers[static_cast<size_t>(plan.output_bufs[2 + p])], 0,
                                     grad_scratch[p], 0, counts_u32[p]);
          }
        }

        if (use_clip) {
          for (size_t p = 0; p < P; ++p) {
            if (counts_u32[p] == 0) continue;
            id<MTLBuffer> g_buf = (grad_scratch[p] != nil)
                                      ? grad_scratch[p]
                                      : rt.buffers[static_cast<size_t>(plan.output_bufs[2 + p])];
            impl_->encode_chunk_sum_sq(enc, g_buf, partial_sq_buf, counts_u32[p], clip_offsets[p],
                                       clip_groups[p]);
          }
          impl_->encode_finalize_clip_scale(enc, partial_sq_buf, clip_scale_buf, grad_clip,
                                            total_clip_partials);
        }

        const auto& shp = batch_hp[static_cast<size_t>(s)];
        for (size_t p = 0; p < P; ++p) {
          id<MTLBuffer> x_buf = rt.buffers[static_cast<size_t>(plan.param_bufs[p])];
          id<MTLBuffer> g_buf = (grad_scratch[p] != nil)
                                    ? grad_scratch[p]
                                    : rt.buffers[static_cast<size_t>(plan.output_bufs[2 + p])];
          const double lo_v = param_bounds[p].lower;
          const double hi_v = param_bounds[p].upper;
          const uint32_t has_lo = std::isfinite(lo_v) ? 1u : 0u;
          const uint32_t has_hi = std::isfinite(hi_v) ? 1u : 0u;
          const bool do_wd =
              (weight_decay > 0.0) && (p < param_decay_mask.size() && param_decay_mask[p] != 0);
          const double wd_keep = do_wd ? (1.0 - shp.lr * weight_decay) : 1.0;
          const uint32_t flags = (use_clip ? 1u : 0u) | (do_wd ? 2u : 0u);
          MslUInt4 meta{counts_u32[p], has_lo, has_hi, flags};
          if (is_adam) {
            impl_->encode_adam_step(enc, x_buf, g_buf, impl_->opt_m_bufs[p], impl_->opt_v_bufs[p],
                                    clip_scale_buf, shp.lr, beta1, om_b1, beta2, om_b2, shp.bc1,
                                    shp.bc2, eps, has_lo ? lo_v : 0.0, has_hi ? hi_v : 0.0,
                                    wd_keep, meta);
          } else {
            impl_->encode_sgd_step(enc, x_buf, g_buf, impl_->opt_m_bufs[p], clip_scale_buf, shp.lr,
                                   has_lo ? lo_v : 0.0, has_hi ? hi_v : 0.0, wd_keep, 0.9, meta);
          }
        }
      }
      [enc endEncoding];
      [cmdBuf commit];
      in_flight[slot] = cmdBuf;

      step_cursor += chunk_n;
      ++cmd_idx;
    }

    for (int slot = 0; slot < 2; ++slot) {
      if (in_flight[slot] != nil) {
        [in_flight[slot] waitUntilCompleted];
        check_cmd_buffer_status(in_flight[slot]);
        in_flight[slot] = nil;
      }
    }

    if (out_last_loss != nullptr && !plan.output_bufs.empty()) {
      int loss_bid = plan.output_bufs[0];
      if (loss_bid >= 0 && static_cast<size_t>(loss_bid) < rt.buffers.size() &&
          rt.buffers[static_cast<size_t>(loss_bid)] != nil) {
        double last_loss = std::numeric_limits<double>::quiet_NaN();
        read_mtl_buffer_to_host_ptr(rt.buffers[static_cast<size_t>(loss_bid)], prec, &last_loss, 1);
        *out_last_loss = last_loss;
      }
    }
    if (out_last_raw_obj != nullptr && !plan.output_bufs.empty()) {
      int raw_bid = (plan.output_bufs.size() >= 2) ? plan.output_bufs[1] : plan.output_bufs[0];
      if (raw_bid >= 0 && static_cast<size_t>(raw_bid) < rt.buffers.size() &&
          rt.buffers[static_cast<size_t>(raw_bid)] != nil) {
        double last_val = std::numeric_limits<double>::quiet_NaN();
        read_mtl_buffer_to_host_ptr(rt.buffers[static_cast<size_t>(raw_bid)], prec, &last_val, 1);
        *out_last_raw_obj = last_val;
      }
    }

    // 4. Read updated parameters and moments back to host once (releasing Metal buffers tensor-by-tensor
    // when `offload_host_doubles` is active so Metal buffers & host double vectors never double-stack!)
    if (offload_host_doubles) {
      // Free all activation, gradient, and scan Metal buffers (~13+ GB at 1.73B) BEFORE allocating host doubles!
      rt.steps.clear();
      rt.steps.shrink_to_fit();
      for (auto& sb : staging_bufs) sb = nil;
      for (auto& gs : grad_scratch) gs = nil;
      partial_sq_buf = nil;
      clip_scale_buf = nil;
      for (size_t bi = 0; bi < rt.buffers.size(); ++bi) {
        if (param_bid_set.count(static_cast<int>(bi)) == 0) {
          rt.buffers[bi] = nil;
        }
      }

      host_vec_x->assign(total_dim, 0.0);
      for (size_t p = 0; p < P; ++p) {
        int p_bid = plan.param_bufs[p];
        read_mtl_buffer_to_host_ptr(rt.buffers[static_cast<size_t>(p_bid)], prec,
                                    host_vec_x->data() + offsets[p], sizes[p]);
        rt.buffers[static_cast<size_t>(p_bid)] = nil;
      }
      host_vec_m->assign(total_dim, 0.0);
      for (size_t p = 0; p < P; ++p) {
        read_mtl_buffer_to_host_ptr(impl_->opt_m_bufs[p], prec, host_vec_m->data() + offsets[p],
                                    sizes[p]);
        impl_->opt_m_bufs[p] = nil;
      }
      impl_->opt_m_bufs.clear();
      if (is_adam) {
        host_vec_v->assign(total_dim, 0.0);
        for (size_t p = 0; p < P; ++p) {
          read_mtl_buffer_to_host_ptr(impl_->opt_v_bufs[p], prec, host_vec_v->data() + offsets[p],
                                      sizes[p]);
          impl_->opt_v_bufs[p] = nil;
        }
        impl_->opt_v_bufs.clear();
      }
      malloc_zone_pressure_relief(nullptr, 0);
    } else {
      for (size_t p = 0; p < P; ++p) {
        int p_bid = plan.param_bufs[p];
        read_mtl_buffer_to_host_ptr(rt.buffers[static_cast<size_t>(p_bid)], prec,
                                    flat_x + offsets[p], sizes[p]);
        read_mtl_buffer_to_host_ptr(impl_->opt_m_bufs[p], prec, flat_m + offsets[p], sizes[p]);
        if (is_adam) {
          read_mtl_buffer_to_host_ptr(impl_->opt_v_bufs[p], prec, flat_v + offsets[p], sizes[p]);
        }
      }
    }
  }
}

std::vector<std::vector<double>> execute_ir_metal(const IRGraph& g,
                                                  const ExecutionInputs& in,
                                                  const CodegenOptions& opts) {
  CompiledMSL compiled = compile_msl(g, opts);
  MetalCompiledGraph runner(g, compiled);
  return runner.run(in);
}

}  // namespace sel2metal
