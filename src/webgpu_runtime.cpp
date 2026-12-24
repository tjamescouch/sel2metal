// Runs what wgsl_codegen.cpp emits, on a WebGPU device, through webgpu.h.
//
// One device for the process. A graph is one shader module, a buffer for
// every buffer of its plan, and a pipeline and bind group for every kernel.
// A run writes the parameters and inputs, encodes one compute pass a kernel
// in plan order, copies the outputs to a buffer that can be mapped, and
// waits for it.
//
// A validation error anywhere (a shader the device's compiler refuses, a
// binding that does not fit) reaches the device's error callback; it is kept
// and thrown at the end of the call that caused it, never swallowed.
#include "webgpu_runtime.hpp"

#include <webgpu/webgpu.h>

#include <algorithm>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>

#include "ast.hpp"

namespace sel2metal {

namespace {

WGPUStringView view(const std::string& s) { return WGPUStringView{s.data(), s.size()}; }
std::string text(WGPUStringView v) {
  if (!v.data) return "";
  return v.length == WGPU_STRLEN ? std::string(v.data) : std::string(v.data, v.length);
}

struct Device {
  WGPUInstance instance = nullptr;
  WGPUAdapter adapter = nullptr;
  WGPUDevice device = nullptr;
  WGPUQueue queue = nullptr;
  std::string name;        // adapter description, backend
  std::string unavailable; // why there is no device, when there is none
  std::string error;       // the first uncaptured error since it was last taken
  uint64_t max_buffer_bytes = 0;  // the largest storage buffer the device binds
};

void wait(Device& d, WGPUFuture f, const char* what) {
  WGPUFutureWaitInfo info{f, 0};
  const WGPUWaitStatus st = wgpuInstanceWaitAny(d.instance, 1, &info, 60ull * 1000 * 1000 * 1000);
  if (st != WGPUWaitStatus_Success || !info.completed) {
    throw std::runtime_error(std::string("WebGPU: waiting for ") + what + " did not finish");
  }
}

const char* backend_text(WGPUBackendType t) {
  switch (t) {
    case WGPUBackendType_Metal: return "Metal";
    case WGPUBackendType_Vulkan: return "Vulkan";
    case WGPUBackendType_D3D12: return "D3D12";
    case WGPUBackendType_D3D11: return "D3D11";
    case WGPUBackendType_OpenGL: return "OpenGL";
    case WGPUBackendType_OpenGLES: return "OpenGL ES";
    case WGPUBackendType_WebGPU: return "browser";
    case WGPUBackendType_Null: return "null";
    default: return "unknown backend";
  }
}

Device& device() {
  static Device d;
  static std::once_flag once;
  std::call_once(once, [] {
    WGPUInstanceFeatureName features[] = {WGPUInstanceFeatureName_TimedWaitAny};
    WGPUInstanceDescriptor idesc = WGPU_INSTANCE_DESCRIPTOR_INIT;
    idesc.requiredFeatureCount = 1;
    idesc.requiredFeatures = features;
    d.instance = wgpuCreateInstance(&idesc);
    if (!d.instance) {
      d.unavailable = "none: no WebGPU instance";
      return;
    }
    try {
      WGPURequestAdapterOptions aopts = WGPU_REQUEST_ADAPTER_OPTIONS_INIT;
      aopts.powerPreference = WGPUPowerPreference_HighPerformance;
      WGPURequestAdapterCallbackInfo acb = WGPU_REQUEST_ADAPTER_CALLBACK_INFO_INIT;
      acb.mode = WGPUCallbackMode_WaitAnyOnly;
      acb.userdata1 = &d;
      acb.callback = [](WGPURequestAdapterStatus status, WGPUAdapter adapter, WGPUStringView msg,
                        void* u1, void*) {
        Device& dev = *static_cast<Device*>(u1);
        if (status == WGPURequestAdapterStatus_Success) {
          dev.adapter = adapter;
        } else {
          dev.unavailable = "none: no WebGPU adapter (" + text(msg) + ")";
        }
      };
      wait(d, wgpuInstanceRequestAdapter(d.instance, &aopts, acb), "an adapter");
      if (!d.adapter) {
        if (d.unavailable.empty()) d.unavailable = "none: no WebGPU adapter";
        return;
      }
      WGPUAdapterInfo ainfo = WGPU_ADAPTER_INFO_INIT;
      if (wgpuAdapterGetInfo(d.adapter, &ainfo) == WGPUStatus_Success) {
        std::string desc = text(ainfo.device);
        if (desc.empty()) desc = text(ainfo.description);
        if (desc.empty()) desc = text(ainfo.vendor);
        d.name = desc + ", " + backend_text(ainfo.backendType);
        if (ainfo.adapterType == WGPUAdapterType_CPU) d.name += ", software";
        wgpuAdapterInfoFreeMembers(ainfo);
      }

      // The defaults allow a 256 MB buffer and a 128 MB binding. Ask for
      // what the adapter has: one tensor is one buffer here.
      WGPULimits have = WGPU_LIMITS_INIT;
      WGPULimits want = WGPU_LIMITS_INIT;
      if (wgpuAdapterGetLimits(d.adapter, &have) == WGPUStatus_Success) {
        want.maxBufferSize = have.maxBufferSize;
        want.maxStorageBufferBindingSize = have.maxStorageBufferBindingSize;
      }
      WGPUDeviceDescriptor ddesc = WGPU_DEVICE_DESCRIPTOR_INIT;
      ddesc.requiredLimits = &want;
      ddesc.uncapturedErrorCallbackInfo.userdata1 = &d;
      ddesc.uncapturedErrorCallbackInfo.callback = [](WGPUDevice const*, WGPUErrorType,
                                                      WGPUStringView msg, void* u1, void*) {
        Device& dev = *static_cast<Device*>(u1);
        if (dev.error.empty()) dev.error = text(msg);
      };
      WGPURequestDeviceCallbackInfo dcb = WGPU_REQUEST_DEVICE_CALLBACK_INFO_INIT;
      dcb.mode = WGPUCallbackMode_WaitAnyOnly;
      dcb.userdata1 = &d;
      dcb.callback = [](WGPURequestDeviceStatus status, WGPUDevice dv, WGPUStringView msg,
                        void* u1, void*) {
        Device& dev = *static_cast<Device*>(u1);
        if (status == WGPURequestDeviceStatus_Success) {
          dev.device = dv;
        } else {
          dev.unavailable = "none: no WebGPU device (" + text(msg) + ")";
        }
      };
      wait(d, wgpuAdapterRequestDevice(d.adapter, &ddesc, dcb), "a device");
      if (!d.device) {
        if (d.unavailable.empty()) d.unavailable = "none: no WebGPU device";
        return;
      }
      d.queue = wgpuDeviceGetQueue(d.device);
      WGPULimits got = WGPU_LIMITS_INIT;
      if (wgpuDeviceGetLimits(d.device, &got) == WGPUStatus_Success) {
        d.max_buffer_bytes = std::min(got.maxBufferSize, got.maxStorageBufferBindingSize);
      }
    } catch (const std::exception& e) {
      d.device = nullptr;
      d.unavailable = std::string("none: ") + e.what();
    }
  });
  return d;
}

// Throws what the device has complained of since the last call, if anything
void check(Device& d, const std::string& during) {
  wgpuInstanceProcessEvents(d.instance);
  if (d.error.empty()) return;
  std::string e;
  e.swap(d.error);
  throw std::runtime_error("WebGPU error while " + during + ": " + e);
}

}  // namespace

bool webgpu_available() { return device().device != nullptr; }

std::string webgpu_device_name() {
  Device& d = device();
  return d.device ? d.name : d.unavailable;
}

// A plan on the device: its buffers, a pipeline and bind group for each
// kernel step, and for each recurrence step the step's own plan and the
// scratch the loop needs.
struct PlanRt {
  const MetalGraphPlan* plan = nullptr;
  std::vector<WGPUBuffer> buffers;
  struct Step {
    WGPUComputePipeline pipeline = nullptr;
    WGPUBindGroup group = nullptr;
    std::unique_ptr<PlanRt> sub;
    // recurrences: scratch buffers and the additions between steps
    WGPUBuffer scratch_carry = nullptr, full_traj = nullptr, adj_carry = nullptr,
               next_adj = nullptr, shifted_adj = nullptr, dy_sum = nullptr;
    WGPUBindGroup add_dy = nullptr, add_adj = nullptr;
    WGPUComputePipeline add_d_pipe = nullptr, add_kd_pipe = nullptr;
    std::vector<WGPUBuffer> cap_acc, cap_sum;
    std::vector<WGPUBindGroup> add_cap;
    std::vector<WGPUComputePipeline> add_cap_pipe;
  };
  std::vector<Step> steps;
};

uint64_t bytes_of(int64_t numel) { return static_cast<uint64_t>(std::max<int64_t>(1, numel)) * 4; }

struct WebGpuCompiledGraph::Impl {
  const IRGraph& g;
  CompiledWGSL compiled;
  WGPUShaderModule module = nullptr;
  PlanRt root;
  // everything made, to be released: plans do not own their handles one by one
  std::vector<WGPUBuffer> all_buffers;
  std::vector<WGPUComputePipeline> all_pipelines;
  std::vector<WGPUBindGroup> all_groups;
  // never written, so always zero: the source for clearing a buffer
  WGPUBuffer zeros = nullptr;
  uint64_t zeros_bytes = 0;
  // the outputs side by side, to be mapped and read
  WGPUBuffer readback = nullptr;
  std::vector<uint64_t> out_offset;
  uint64_t readback_bytes = 0;

  Impl(const IRGraph& graph, const CompiledWGSL& c) : g(graph), compiled(c) {}

  WGPUBuffer make_buffer(int64_t numel, const std::string& label) {
    WGPUBufferDescriptor bdesc = WGPU_BUFFER_DESCRIPTOR_INIT;
    bdesc.label = view(label);
    bdesc.usage = WGPUBufferUsage_Storage | WGPUBufferUsage_CopySrc | WGPUBufferUsage_CopyDst;
    bdesc.size = bytes_of(numel);
    if (device().max_buffer_bytes > 0 && bdesc.size > device().max_buffer_bytes) {
      throw RefuseError("webgpu-f32: a tensor of " + std::to_string(numel) + " values (" +
                        std::to_string(bdesc.size >> 20) + " MB) is more than this device binds as one buffer (" +
                        std::to_string(device().max_buffer_bytes >> 20) + " MB)");
    }
    WGPUBuffer b = wgpuDeviceCreateBuffer(device().device, &bdesc);
    all_buffers.push_back(b);
    return b;
  }

  WGPUComputePipeline make_pipeline(const std::string& entry) {
    WGPUComputePipelineDescriptor pdesc = WGPU_COMPUTE_PIPELINE_DESCRIPTOR_INIT;
    pdesc.label = view(entry);
    pdesc.compute.module = module;
    pdesc.compute.entryPoint = view(entry);
    WGPUComputePipeline pipe = wgpuDeviceCreateComputePipeline(device().device, &pdesc);
    all_pipelines.push_back(pipe);
    check(device(), "building the pipeline of " + entry);
    return pipe;
  }

  // bindings 0.. of `pipe`, each a whole buffer of the size given
  WGPUBindGroup make_group(WGPUComputePipeline pipe,
                           const std::vector<std::pair<WGPUBuffer, int64_t>>& bufs,
                           const std::string& what) {
    std::vector<WGPUBindGroupEntry> entries(bufs.size());
    for (size_t i = 0; i < entries.size(); ++i) {
      entries[i] = WGPU_BIND_GROUP_ENTRY_INIT;
      entries[i].binding = static_cast<uint32_t>(i);
      entries[i].buffer = bufs[i].first;
      entries[i].offset = 0;
      entries[i].size = bytes_of(bufs[i].second);
    }
    WGPUBindGroupLayout layout = wgpuComputePipelineGetBindGroupLayout(pipe, 0);
    WGPUBindGroupDescriptor gdesc = WGPU_BIND_GROUP_DESCRIPTOR_INIT;
    gdesc.layout = layout;
    gdesc.entryCount = entries.size();
    gdesc.entries = entries.data();
    WGPUBindGroup grp = wgpuDeviceCreateBindGroup(device().device, &gdesc);
    wgpuBindGroupLayoutRelease(layout);
    all_groups.push_back(grp);
    check(device(), "binding the buffers of " + what);
    return grp;
  }

  // out = a + b over n values, with the module's k_util_add_<n>
  void make_add(int64_t n, WGPUBuffer a, WGPUBuffer b, WGPUBuffer out,
                WGPUComputePipeline& pipe, WGPUBindGroup& grp) {
    n = std::max<int64_t>(1, n);
    const std::string k = compiled.util_add_prefix + std::to_string(n);
    pipe = make_pipeline(k);
    grp = make_group(pipe, {{a, n}, {b, n}, {out, n}}, k);
  }

  void write(PlanRt& rt, int buf, const std::vector<double>& values, const std::string& what) {
    const MetalBufferSpec& spec = rt.plan->buffers[static_cast<size_t>(buf)];
    if (values.size() != static_cast<size_t>(spec.numel)) {
      throw std::runtime_error("WebGPU: " + what + " has " + std::to_string(values.size()) +
                               " values, its buffer " + std::to_string(spec.numel));
    }
    std::vector<float> f(values.size());
    for (size_t i = 0; i < values.size(); ++i) f[i] = static_cast<float>(values[i]);
    wgpuQueueWriteBuffer(device().queue, rt.buffers[static_cast<size_t>(buf)], 0, f.data(),
                         f.size() * 4);
  }

  void build(PlanRt& rt, const MetalGraphPlan& plan) {
    rt.plan = &plan;
    for (const MetalBufferSpec& b : plan.buffers) {
      rt.buffers.push_back(make_buffer(b.numel, b.debug_name));
    }
    check(device(), "creating buffers");
    for (const MetalBufferSpec& b : plan.buffers) {
      if (b.is_const) write(rt, b.buf_id, b.const_values, "a constant");
    }
    rt.steps.resize(plan.steps.size());
    for (size_t i = 0; i < plan.steps.size(); ++i) {
      const MetalStep& st = plan.steps[i];
      PlanRt::Step& s = rt.steps[i];
      if (st.kind == MetalStep::Kind::Kernel) {
        s.pipeline = make_pipeline(st.kernel_name);
        std::vector<std::pair<WGPUBuffer, int64_t>> bufs;
        for (int b : st.buffer_args) {
          bufs.push_back({rt.buffers[static_cast<size_t>(b)],
                          plan.buffers[static_cast<size_t>(b)].numel});
        }
        s.group = make_group(s.pipeline, bufs, st.kernel_name);
        continue;
      }
      s.sub = std::make_unique<PlanRt>();
      build(*s.sub, *st.sub_plan);
      const int64_t K = st.scan_lag, D = st.scan_carry_dim, S = st.scan_steps;
      zeros_bytes = std::max(zeros_bytes, bytes_of(K * D));
      if (st.kind == MetalStep::Kind::Scan) {
        s.scratch_carry = make_buffer(K * D, "scan carry scratch");
        continue;
      }
      // the way back: the trajectory, the carry's adjoint, and sums
      s.full_traj = make_buffer((K + S) * D, "scan trajectory");
      s.adj_carry = make_buffer(K * D, "scan adjoint");
      s.next_adj = make_buffer(K * D, "scan adjoint, next");
      s.shifted_adj = make_buffer(K * D, "scan adjoint, shifted");
      WGPUBuffer sub_dy = s.sub->buffers[static_cast<size_t>(st.sub_dy_in_buf)];
      WGPUBuffer sub_d_carry = s.sub->buffers[static_cast<size_t>(st.sub_d_carry_out_buf)];
      // sub_dy = dy_sum + adjoint's last row (both copied into place first)
      s.dy_sum = make_buffer(D, "scan dy");
      WGPUBuffer last_row = make_buffer(D, "scan adjoint, last row");
      s.cap_acc.push_back(last_row);   // kept at index 0 of cap_acc: see encode()
      make_add(D, s.dy_sum, last_row, sub_dy, s.add_d_pipe, s.add_dy);
      make_add(K * D, sub_d_carry, s.shifted_adj, s.next_adj, s.add_kd_pipe, s.add_adj);
      int64_t packed_total = K * D;
      for (size_t m = 0; m < st.outer_seq_bufs.size(); ++m) packed_total += S * st.seq_elem_sizes[m];
      for (size_t c = 0; c < st.outer_cap_bufs.size(); ++c) {
        const int64_t n = st.cap_elem_sizes[c];
        packed_total += n;
        WGPUBuffer acc = make_buffer(n, "scan capture gradient");
        WGPUBuffer sum = make_buffer(n, "scan capture gradient, next");
        s.cap_acc.push_back(acc);
        s.cap_sum.push_back(sum);
        WGPUComputePipeline pipe = nullptr;
        WGPUBindGroup grp = nullptr;
        make_add(n, acc, s.sub->buffers[static_cast<size_t>(st.sub_d_cap_out_bufs[c])], sum, pipe,
                 grp);
        s.add_cap_pipe.push_back(pipe);
        s.add_cap.push_back(grp);
        zeros_bytes = std::max(zeros_bytes, bytes_of(n));
      }
      zeros_bytes = std::max(zeros_bytes, bytes_of(packed_total));
    }
  }

  static void copy(WGPUCommandEncoder enc, WGPUBuffer src, int64_t src_off, WGPUBuffer dst,
                   int64_t dst_off, int64_t n) {
    if (n <= 0 || (src == dst && src_off == dst_off)) return;
    wgpuCommandEncoderCopyBufferToBuffer(enc, src, static_cast<uint64_t>(src_off) * 4, dst,
                                         static_cast<uint64_t>(dst_off) * 4,
                                         static_cast<uint64_t>(n) * 4);
  }

  static void dispatch(WGPUCommandEncoder enc, WGPUComputePipeline pipe, WGPUBindGroup grp,
                       uint32_t gx, uint32_t gy) {
    WGPUComputePassEncoder pass = wgpuCommandEncoderBeginComputePass(enc, nullptr);
    wgpuComputePassEncoderSetPipeline(pass, pipe);
    wgpuComputePassEncoderSetBindGroup(pass, 0, grp, 0, nullptr);
    wgpuComputePassEncoderDispatchWorkgroups(pass, gx, gy, 1);
    wgpuComputePassEncoderEnd(pass);
    wgpuComputePassEncoderRelease(pass);
  }
  static uint32_t groups_for(int64_t n) {
    return static_cast<uint32_t>((std::max<int64_t>(1, n) + 63) / 64);
  }

  // Every step of `rt`, in order, into `enc`. A recurrence is unrolled here:
  // the same copies and the same order as the CUDA runtime's, with its
  // slice-adds done as copy, add, copy.
  void encode(WGPUCommandEncoder enc, PlanRt& rt) {
    const MetalGraphPlan& plan = *rt.plan;
    for (size_t i = 0; i < plan.steps.size(); ++i) {
      const MetalStep& st = plan.steps[i];
      PlanRt::Step& s = rt.steps[i];
      if (st.kind == MetalStep::Kind::Kernel) {
        dispatch(enc, s.pipeline, s.group, st.groups_x, st.groups_y);
        continue;
      }
      PlanRt& sub = *s.sub;
      const int64_t S = st.scan_steps, K = st.scan_lag, D = st.scan_carry_dim;
      auto outer = [&](int b) { return rt.buffers[static_cast<size_t>(b)]; };
      auto inner = [&](int b) { return sub.buffers[static_cast<size_t>(b)]; };
      WGPUBuffer sub_carry = inner(st.sub_carry_in_buf);
      for (size_t c = 0; c < st.outer_cap_bufs.size(); ++c) {
        copy(enc, outer(st.outer_cap_bufs[c]), 0, inner(st.sub_cap_in_bufs[c]), 0,
             st.cap_elem_sizes[c]);
      }
      auto feed_seqs = [&](int64_t step) {
        for (size_t m = 0; m < st.outer_seq_bufs.size(); ++m) {
          const int64_t esz = st.seq_elem_sizes[m];
          copy(enc, outer(st.outer_seq_bufs[m]), step * esz, inner(st.sub_seq_in_bufs[m]), 0, esz);
        }
      };

      if (st.kind == MetalStep::Kind::Scan) {
        WGPUBuffer sub_out = inner(st.sub_step_out_buf);
        copy(enc, outer(st.init_window_buf), 0, sub_carry, 0, K * D);
        for (int64_t step = 0; step < S; ++step) {
          feed_seqs(step);
          encode(enc, sub);
          copy(enc, sub_out, 0, outer(st.ys_buf), step * D, D);
          // the window slides: drop its oldest row, append this step's
          copy(enc, sub_carry, D, s.scratch_carry, 0, (K - 1) * D);
          copy(enc, sub_out, 0, s.scratch_carry, (K - 1) * D, D);
          copy(enc, s.scratch_carry, 0, sub_carry, 0, K * D);
        }
        continue;
      }

      // ScanBwd: the steps again, last to first, carrying the adjoint
      WGPUBuffer packed = outer(st.packed_out_buf);
      WGPUBuffer last_row = s.cap_acc[0];
      int64_t packed_total = K * D;
      std::vector<int64_t> d_seq_off(st.outer_seq_bufs.size()), d_cap_off(st.outer_cap_bufs.size());
      for (size_t m = 0; m < st.outer_seq_bufs.size(); ++m) {
        d_seq_off[m] = packed_total;
        packed_total += S * st.seq_elem_sizes[m];
      }
      for (size_t c = 0; c < st.outer_cap_bufs.size(); ++c) {
        d_cap_off[c] = packed_total;
        packed_total += st.cap_elem_sizes[c];
      }
      copy(enc, zeros, 0, packed, 0, packed_total);
      copy(enc, zeros, 0, s.adj_carry, 0, K * D);
      for (size_t c = 0; c < st.outer_cap_bufs.size(); ++c) {
        copy(enc, zeros, 0, s.cap_acc[c + 1], 0, st.cap_elem_sizes[c]);
      }
      copy(enc, outer(st.init_window_buf), 0, s.full_traj, 0, K * D);
      copy(enc, outer(st.ys_buf), 0, s.full_traj, K * D, S * D);

      for (int64_t step = S - 1; step >= 0; --step) {
        copy(enc, s.full_traj, step * D, sub_carry, 0, K * D);
        // dy for this step: what came from outside plus the adjoint's last row
        copy(enc, outer(st.d_ys_buf), step * D, s.dy_sum, 0, D);
        copy(enc, s.adj_carry, (K - 1) * D, last_row, 0, D);
        dispatch(enc, s.add_d_pipe, s.add_dy, groups_for(D), 1);
        feed_seqs(step);
        encode(enc, sub);
        // adjoint for the step before: d_carry, plus the old one moved down a row
        copy(enc, zeros, 0, s.shifted_adj, 0, D);
        copy(enc, s.adj_carry, 0, s.shifted_adj, D, (K - 1) * D);
        dispatch(enc, s.add_kd_pipe, s.add_adj, groups_for(K * D), 1);
        copy(enc, s.next_adj, 0, s.adj_carry, 0, K * D);
        for (size_t m = 0; m < st.outer_seq_bufs.size(); ++m) {
          const int64_t esz = st.seq_elem_sizes[m];
          copy(enc, inner(st.sub_d_seq_out_bufs[m]), 0, packed, d_seq_off[m] + step * esz, esz);
        }
        for (size_t c = 0; c < st.outer_cap_bufs.size(); ++c) {
          dispatch(enc, s.add_cap_pipe[c], s.add_cap[c], groups_for(st.cap_elem_sizes[c]), 1);
          copy(enc, s.cap_sum[c], 0, s.cap_acc[c + 1], 0, st.cap_elem_sizes[c]);
        }
      }
      copy(enc, s.adj_carry, 0, packed, 0, K * D);
      for (size_t c = 0; c < st.outer_cap_bufs.size(); ++c) {
        copy(enc, s.cap_acc[c + 1], 0, packed, d_cap_off[c], st.cap_elem_sizes[c]);
      }
    }
  }

  ~Impl() {
    for (WGPUBindGroup b : all_groups) if (b) wgpuBindGroupRelease(b);
    for (WGPUComputePipeline p : all_pipelines) if (p) wgpuComputePipelineRelease(p);
    for (WGPUBuffer b : all_buffers) if (b) wgpuBufferRelease(b);
    if (readback) wgpuBufferRelease(readback);
    if (module) wgpuShaderModuleRelease(module);
  }
};

WebGpuCompiledGraph::WebGpuCompiledGraph(const IRGraph& g, const CompiledWGSL& compiled)
    : impl_(std::make_unique<Impl>(g, compiled)) {
  Device& d = device();
  if (!d.device) throw std::runtime_error("WebGPU is unavailable (" + d.unavailable + ")");
  Impl& m = *impl_;

  WGPUShaderSourceWGSL wgsl = WGPU_SHADER_SOURCE_WGSL_INIT;
  wgsl.code = view(m.compiled.wgsl_source);
  WGPUShaderModuleDescriptor mdesc = WGPU_SHADER_MODULE_DESCRIPTOR_INIT;
  mdesc.nextInChain = &wgsl.chain;
  m.module = wgpuDeviceCreateShaderModule(d.device, &mdesc);
  check(d, "compiling the shader module");

  m.build(m.root, m.compiled.root_plan);
  if (m.zeros_bytes > 0) m.zeros = m.make_buffer(static_cast<int64_t>(m.zeros_bytes / 4), "zeros");

  for (int ob : m.root.plan->output_bufs) {
    m.out_offset.push_back(m.readback_bytes);
    m.readback_bytes += bytes_of(m.root.plan->buffers[static_cast<size_t>(ob)].numel);
  }
  WGPUBufferDescriptor rdesc = WGPU_BUFFER_DESCRIPTOR_INIT;
  rdesc.usage = WGPUBufferUsage_MapRead | WGPUBufferUsage_CopyDst;
  rdesc.size = std::max<uint64_t>(4, m.readback_bytes);
  m.readback = wgpuDeviceCreateBuffer(d.device, &rdesc);
  check(d, "creating the readback buffer");
}

WebGpuCompiledGraph::~WebGpuCompiledGraph() = default;

std::vector<std::vector<double>> WebGpuCompiledGraph::run(const ExecutionInputs& in) {
  Device& d = device();
  Impl& m = *impl_;
  const IRGraph& g = m.g;
  const MetalGraphPlan& plan = *m.root.plan;

  if (in.params.size() != g.params.size()) {
    throw std::runtime_error("WebGPU: the graph has " + std::to_string(g.params.size()) +
                             " parameters, " + std::to_string(in.params.size()) + " were given");
  }
  for (size_t p = 0; p < g.params.size(); ++p) {
    m.write(m.root, plan.param_bufs[p], in.params[p], "parameter " + g.params[p].name);
  }
  for (const auto& spec : g.inputs) {
    auto it = in.inputs.find(spec.name);
    m.write(m.root, plan.input_bufs.at(spec.name),
            it != in.inputs.end() ? it->second : spec.default_values, "input " + spec.name);
  }

  WGPUCommandEncoder enc = wgpuDeviceCreateCommandEncoder(d.device, nullptr);
  m.encode(enc, m.root);
  for (size_t o = 0; o < plan.output_bufs.size(); ++o) {
    const int ob = plan.output_bufs[o];
    wgpuCommandEncoderCopyBufferToBuffer(enc, m.root.buffers[static_cast<size_t>(ob)], 0,
                                         m.readback, m.out_offset[o],
                                         bytes_of(plan.buffers[static_cast<size_t>(ob)].numel));
  }
  WGPUCommandBuffer cmd = wgpuCommandEncoderFinish(enc, nullptr);
  wgpuQueueSubmit(d.queue, 1, &cmd);
  wgpuCommandBufferRelease(cmd);
  wgpuCommandEncoderRelease(enc);
  check(d, "running the kernels");

  std::vector<std::vector<double>> outs(plan.output_bufs.size());
  if (m.readback_bytes == 0) return outs;
  bool mapped = false;
  std::string map_error;
  struct MapState { bool* ok; std::string* err; } state{&mapped, &map_error};
  WGPUBufferMapCallbackInfo cb = WGPU_BUFFER_MAP_CALLBACK_INFO_INIT;
  cb.mode = WGPUCallbackMode_WaitAnyOnly;
  cb.userdata1 = &state;
  cb.callback = [](WGPUMapAsyncStatus status, WGPUStringView msg, void* u1, void*) {
    MapState& st = *static_cast<MapState*>(u1);
    *st.ok = status == WGPUMapAsyncStatus_Success;
    if (!*st.ok) *st.err = text(msg);
  };
  wait(d, wgpuBufferMapAsync(m.readback, WGPUMapMode_Read, 0, m.readback_bytes, cb),
       "the outputs");
  check(d, "reading the outputs");
  if (!mapped) throw std::runtime_error("WebGPU: the outputs could not be read: " + map_error);
  const float* f = static_cast<const float*>(
      wgpuBufferGetConstMappedRange(m.readback, 0, m.readback_bytes));
  if (!f) {
    wgpuBufferUnmap(m.readback);
    throw std::runtime_error("WebGPU: the outputs could not be read");
  }
  for (size_t o = 0; o < outs.size(); ++o) {
    const size_t n = static_cast<size_t>(plan.buffers[static_cast<size_t>(plan.output_bufs[o])].numel);
    const float* at = f + m.out_offset[o] / 4;
    outs[o].assign(at, at + n);
  }
  wgpuBufferUnmap(m.readback);
  return outs;
}

std::vector<std::vector<double>> execute_ir_webgpu(const IRGraph& g, const ExecutionInputs& in,
                                                   const CodegenOptions& opts) {
  CodegenOptions cg = opts;
  cg.precision = Precision::F32;
  CompiledWGSL w = compile_wgsl(g, cg);
  validate_wgsl_static(w);
  WebGpuCompiledGraph graph(g, w);
  return graph.run(in);
}

}  // namespace sel2metal
