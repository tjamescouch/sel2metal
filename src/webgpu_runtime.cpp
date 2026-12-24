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

#include <cstring>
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

      WGPUDeviceDescriptor ddesc = WGPU_DEVICE_DESCRIPTOR_INIT;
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

struct WebGpuCompiledGraph::Impl {
  const IRGraph& g;
  MetalGraphPlan plan;
  WGPUShaderModule module = nullptr;
  std::vector<WGPUBuffer> buffers;
  std::vector<WGPUComputePipeline> pipelines;
  std::vector<WGPUBindGroup> groups;
  // the outputs side by side, to be mapped and read
  WGPUBuffer readback = nullptr;
  std::vector<uint64_t> out_offset;
  uint64_t readback_bytes = 0;

  Impl(const IRGraph& graph, const CompiledWGSL& compiled) : g(graph), plan(compiled.root_plan) {}

  static uint64_t bytes_of(const MetalBufferSpec& b) {
    return static_cast<uint64_t>(std::max<int64_t>(1, b.numel)) * 4;
  }

  void write(int buf, const std::vector<double>& values, const std::string& what) {
    const MetalBufferSpec& spec = plan.buffers[static_cast<size_t>(buf)];
    if (values.size() != static_cast<size_t>(spec.numel)) {
      throw std::runtime_error("WebGPU: " + what + " has " + std::to_string(values.size()) +
                               " values, its buffer " + std::to_string(spec.numel));
    }
    std::vector<float> f(values.size());
    for (size_t i = 0; i < values.size(); ++i) f[i] = static_cast<float>(values[i]);
    wgpuQueueWriteBuffer(device().queue, buffers[static_cast<size_t>(buf)], 0, f.data(),
                         f.size() * 4);
  }

  ~Impl() {
    for (WGPUBindGroup b : groups) if (b) wgpuBindGroupRelease(b);
    for (WGPUComputePipeline p : pipelines) if (p) wgpuComputePipelineRelease(p);
    for (WGPUBuffer b : buffers) if (b) wgpuBufferRelease(b);
    if (readback) wgpuBufferRelease(readback);
    if (module) wgpuShaderModuleRelease(module);
  }
};

WebGpuCompiledGraph::WebGpuCompiledGraph(const IRGraph& g, const CompiledWGSL& compiled)
    : impl_(std::make_unique<Impl>(g, compiled)) {
  Device& d = device();
  if (!d.device) throw std::runtime_error("WebGPU is unavailable (" + d.unavailable + ")");
  Impl& m = *impl_;
  for (const MetalStep& st : m.plan.steps) {
    if (st.kind != MetalStep::Kind::Kernel) {
      throw RefuseError("webgpu-f32 does not run recurrences yet");
    }
  }

  WGPUShaderSourceWGSL wgsl = WGPU_SHADER_SOURCE_WGSL_INIT;
  wgsl.code = view(compiled.wgsl_source);
  WGPUShaderModuleDescriptor mdesc = WGPU_SHADER_MODULE_DESCRIPTOR_INIT;
  mdesc.nextInChain = &wgsl.chain;
  m.module = wgpuDeviceCreateShaderModule(d.device, &mdesc);
  check(d, "compiling the shader module");

  for (const MetalBufferSpec& b : m.plan.buffers) {
    WGPUBufferDescriptor bdesc = WGPU_BUFFER_DESCRIPTOR_INIT;
    bdesc.label = view(b.debug_name);
    bdesc.usage = WGPUBufferUsage_Storage | WGPUBufferUsage_CopySrc | WGPUBufferUsage_CopyDst;
    bdesc.size = Impl::bytes_of(b);
    m.buffers.push_back(wgpuDeviceCreateBuffer(d.device, &bdesc));
  }
  check(d, "creating buffers");
  for (const MetalBufferSpec& b : m.plan.buffers) {
    if (b.is_const) m.write(b.buf_id, b.const_values, "a constant");
  }

  for (const MetalStep& st : m.plan.steps) {
    WGPUComputePipelineDescriptor pdesc = WGPU_COMPUTE_PIPELINE_DESCRIPTOR_INIT;
    pdesc.label = view(st.kernel_name);
    pdesc.compute.module = m.module;
    pdesc.compute.entryPoint = view(st.kernel_name);
    WGPUComputePipeline pipe = wgpuDeviceCreateComputePipeline(d.device, &pdesc);
    m.pipelines.push_back(pipe);
    check(d, "building the pipeline of " + st.kernel_name);

    std::vector<WGPUBindGroupEntry> entries(st.buffer_args.size());
    for (size_t i = 0; i < entries.size(); ++i) {
      entries[i] = WGPU_BIND_GROUP_ENTRY_INIT;
      entries[i].binding = static_cast<uint32_t>(i);
      entries[i].buffer = m.buffers[static_cast<size_t>(st.buffer_args[i])];
      entries[i].offset = 0;
      entries[i].size = Impl::bytes_of(m.plan.buffers[static_cast<size_t>(st.buffer_args[i])]);
    }
    WGPUBindGroupLayout layout = wgpuComputePipelineGetBindGroupLayout(pipe, 0);
    WGPUBindGroupDescriptor gdesc = WGPU_BIND_GROUP_DESCRIPTOR_INIT;
    gdesc.layout = layout;
    gdesc.entryCount = entries.size();
    gdesc.entries = entries.data();
    m.groups.push_back(wgpuDeviceCreateBindGroup(d.device, &gdesc));
    wgpuBindGroupLayoutRelease(layout);
    check(d, "binding the buffers of " + st.kernel_name);
  }

  for (int ob : m.plan.output_bufs) {
    m.out_offset.push_back(m.readback_bytes);
    m.readback_bytes += Impl::bytes_of(m.plan.buffers[static_cast<size_t>(ob)]);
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

  if (in.params.size() != g.params.size()) {
    throw std::runtime_error("WebGPU: the graph has " + std::to_string(g.params.size()) +
                             " parameters, " + std::to_string(in.params.size()) + " were given");
  }
  for (size_t p = 0; p < g.params.size(); ++p) {
    m.write(m.plan.param_bufs[p], in.params[p], "parameter " + g.params[p].name);
  }
  for (const auto& spec : g.inputs) {
    auto it = in.inputs.find(spec.name);
    m.write(m.plan.input_bufs.at(spec.name), it != in.inputs.end() ? it->second : spec.default_values,
            "input " + spec.name);
  }

  WGPUCommandEncoder enc = wgpuDeviceCreateCommandEncoder(d.device, nullptr);
  for (size_t s = 0; s < m.plan.steps.size(); ++s) {
    const MetalStep& st = m.plan.steps[s];
    WGPUComputePassEncoder pass = wgpuCommandEncoderBeginComputePass(enc, nullptr);
    wgpuComputePassEncoderSetPipeline(pass, m.pipelines[s]);
    wgpuComputePassEncoderSetBindGroup(pass, 0, m.groups[s], 0, nullptr);
    wgpuComputePassEncoderDispatchWorkgroups(pass, st.groups_x, st.groups_y, st.groups_z);
    wgpuComputePassEncoderEnd(pass);
    wgpuComputePassEncoderRelease(pass);
  }
  for (size_t o = 0; o < m.plan.output_bufs.size(); ++o) {
    const int ob = m.plan.output_bufs[o];
    wgpuCommandEncoderCopyBufferToBuffer(enc, m.buffers[static_cast<size_t>(ob)], 0, m.readback,
                                         m.out_offset[o],
                                         Impl::bytes_of(m.plan.buffers[static_cast<size_t>(ob)]));
  }
  WGPUCommandBuffer cmd = wgpuCommandEncoderFinish(enc, nullptr);
  wgpuQueueSubmit(d.queue, 1, &cmd);
  wgpuCommandBufferRelease(cmd);
  wgpuCommandEncoderRelease(enc);
  check(d, "running the kernels");

  std::vector<std::vector<double>> outs(m.plan.output_bufs.size());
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
    const size_t n = static_cast<size_t>(
        m.plan.buffers[static_cast<size_t>(m.plan.output_bufs[o])].numel);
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
