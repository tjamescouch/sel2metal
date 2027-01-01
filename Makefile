CXX      := clang++
CXXFLAGS := -std=c++20 -O2 -Wall -Wextra -Wno-unused-parameter -DACCELERATE_NEW_LAPACK -Isrc
OBJCXX   := clang++
OBJCXXFLAGS := $(CXXFLAGS) -fobjc-arc
LDFLAGS  := -framework Foundation -framework Metal -framework Accelerate -framework ImageIO -framework CoreGraphics -framework CoreText -lz

BUILD    := build

# make PORTABLE=1 <target>: a build with no Apple framework in it, for a machine
# that has none (it is the default on Linux). The CPU reference is all there
# is: Metal is a stub that reports no GPU (src/metal_stub.cpp), Accelerate and
# dispatch are the stand-ins in portable/, and image files are not decoded.
# BLAS and LAPACK come from OpenBLAS and LAPACK on Linux (libopenblas-dev,
# liblapack-dev, zlib1g-dev) and from Accelerate on a Mac, where PORTABLE=1 is
# only a way to check this build without a Linux machine. Its targets are
# sel2metal, conformance and fuzz; `make PORTABLE=1 portable-check` runs them.
# It builds in build-portable/, which `make clean` does not know about.
UNAME := $(shell uname -s)
ifneq ($(UNAME),Darwin)
PORTABLE := 1
endif
ifeq ($(CUDA),1)
PORTABLE := 1
endif

# make WASM=1 <target>: the portable build compiled to WebAssembly with
# Emscripten (em++ on the PATH), in build-wasm/. The CPU reference in float64
# is all there is, and its witness says `cpu-wasm-f64`. Programs are run with
# Node: `node build-wasm/sel2metal.js run examples/ols.sel`. There is no
# Fortran compiler for WebAssembly and so no LAPACK: the nine BLAS and LAPACK
# routines the reference calls are portable/wasm/lapack_eigen.cpp, on Eigen's
# headers (EIGEN=<dir holding Eigen/Dense>, /usr/include/eigen3 by default).
# `make WASM=1 portable-check` holds it to what the Linux build is held to.
ifeq ($(WASM),1)
PORTABLE := 1
endif

# make FORCE_GPU=1 <target>: a build in which no graph is ever sent to the CPU
# (see built_to_force_gpu in src/solvers.hpp). It has its own build directory,
# and its bench and gallery write to examples-gpu/, not over examples/.
ifeq ($(FORCE_GPU),1)
CXXFLAGS    += -DFORCE_GPU_COMPUTATION
OBJCXXFLAGS += -DFORCE_GPU_COMPUTATION
BUILD       := build-gpu
endif

CORE_CPP := \
	src/lexer.cpp \
	src/parser.cpp \
	src/printer.cpp \
	src/npz.cpp \
	src/lower.cpp \
	src/autodiff.cpp \
	src/rng_split.cpp \
	src/msl_codegen.cpp \
	src/cuda_codegen.cpp \
	src/wgsl_codegen.cpp \
	src/exec_cpu.cpp \
	src/subscripts.cpp \
	src/solvers.cpp

ifeq ($(CUDA),1)
CORE_CPP += src/cuda_runtime.cpp
else
CORE_CPP += src/cuda_stub.cpp
endif

# make WEBGPU=1 DAWN=<dir> <target>: adds the WebGPU backend (webgpu-f32),
# run through Dawn, Chrome's WebGPU implementation. DAWN is an unpacked Dawn
# release (github.com/google/dawn/releases: include/ and lib/libwebgpu_dawn.a).
# It builds into build-webgpu/ and is otherwise the ordinary build, so on a
# Mac it has Metal and Accelerate too. Without WEBGPU=1 the backend is a stub
# that refuses by name, and WGSL is still emitted.
ifeq ($(WEBGPU),1)
ifeq ($(DAWN)$(filter 1,$(WASM)),)
$(error WEBGPU=1 needs DAWN=<an unpacked Dawn release>)
endif
CORE_CPP += src/webgpu_runtime.cpp
else
CORE_CPP += src/webgpu_stub.cpp
endif

CORE_MM  := \
	src/data_loader.mm \
	src/metal_runtime.mm

ifeq ($(PORTABLE),1)
ifeq ($(CUDA),1)
BUILD       := $(if $(filter 1,$(FORCE_GPU)),build-cuda-gpu,build-cuda)
CUDA_HOME   ?= $(if $(wildcard /usr/local/cuda/include/cuda.h),/usr/local/cuda,/usr)
CUDA_INC    := $(if $(wildcard $(CUDA_HOME)/include/cuda.h),-I$(CUDA_HOME)/include,)
CUDA_LIB    := $(if $(wildcard $(CUDA_HOME)/lib64),-L$(CUDA_HOME)/lib64,) \
               $(if $(wildcard $(CUDA_HOME)/lib64/stubs),-L$(CUDA_HOME)/lib64/stubs,) \
               $(if $(wildcard $(CUDA_HOME)/targets/x86_64-linux/lib),-L$(CUDA_HOME)/targets/x86_64-linux/lib,) \
               $(if $(wildcard $(CUDA_HOME)/targets/x86_64-linux/lib/stubs),-L$(CUDA_HOME)/targets/x86_64-linux/lib/stubs,) \
               $(if $(wildcard /usr/lib/x86_64-linux-gnu/stubs),-L/usr/lib/x86_64-linux-gnu/stubs,) \
               $(if $(wildcard /usr/lib/aarch64-linux-gnu/stubs),-L/usr/lib/aarch64-linux-gnu/stubs,)
else
BUILD       := $(if $(filter 1,$(FORCE_GPU)),build-portable-gpu,build-portable)
endif
CXXFLAGS    := $(filter-out -DACCELERATE_NEW_LAPACK,$(CXXFLAGS)) -DSEL2METAL_PORTABLE -Iportable $(CUDA_INC)
CORE_CPP    += src/metal_stub.cpp
CORE_MM     := src/data_loader.mm
ifeq ($(UNAME),Darwin)
LDFLAGS     := -framework Accelerate -lz
else
CXX         := c++
CXXFLAGS    += -DSEL2METAL_CPU_LABEL='"cpu-openblas-f64"'
LDFLAGS     := $(CUDA_LIB) $(if $(filter 1,$(CUDA)),-lcuda -lnvrtc,) -lopenblas -llapack -lz -lpthread
endif
ifeq ($(WASM),1)
BUILD       := build-wasm
EIGEN       ?= /usr/include/eigen3
CXX         := em++
# -fwasm-exceptions: a RefuseError reaches its catch with its message
CXXFLAGS    := $(filter-out -DSEL2METAL_CPU_LABEL=%,$(CXXFLAGS)) -fwasm-exceptions -sUSE_ZLIB=1 \
               -DSEL2METAL_CPU_LABEL='"cpu-wasm-f64"'
# NODERAWFS: under Node the program reads the real disk, as the native one does
LDFLAGS     := -sUSE_ZLIB=1 -sALLOW_MEMORY_GROWTH=1 -sMAXIMUM_MEMORY=4GB -sSTACK_SIZE=8MB -sNODERAWFS=1
EXE         := .js
# make WASM=1 PLANT=1 conformance: the same build with one fault put in (every
# matrix product a thousandth too large), in its own directory. The suite must
# fail on it; CI runs it to show that it does.
ifeq ($(PLANT),1)
BUILD       := build-wasm-fault
CXXFLAGS    += -DSEL2METAL_PLANT_FAULT
endif
# node by its full path: emsdk puts its own directory on the PATH, that
# directory holds a folder called node, and GNU make 4.3 tries to run the folder
NODE        ?= $(shell command -v node)
RUN         := $(NODE) $(empty)
else
RUN         := ./
endif
# .mm files are plain C++ here
OBJCXX      := $(CXX)
OBJCXXFLAGS := $(CXXFLAGS) -x c++
LINK        := $(CXX) $(CXXFLAGS)
else
LINK        := $(OBJCXX) $(OBJCXXFLAGS)
endif

ifeq ($(WEBGPU),1)
BUILD       := $(BUILD)-webgpu
ifeq ($(WASM),1)
# In a browser the device is the browser's own: Emscripten's port of Dawn's
# webgpu.h (fetched by em++, pinned by the Emscripten release) calls the
# page's WebGPU. JSPI lets the solver wait for the device as it does natively.
CXXFLAGS    += --use-port=emdawnwebgpu
OBJCXXFLAGS += --use-port=emdawnwebgpu
LDFLAGS     += --use-port=emdawnwebgpu -sJSPI
WEB_LINK    := --use-port=emdawnwebgpu -sJSPI -sJSPI_EXPORTS=sel2metal_run
else
CXXFLAGS    += -I$(DAWN)/include
OBJCXXFLAGS += -I$(DAWN)/include
LDFLAGS     += $(DAWN)/lib/libwebgpu_dawn.a
endif
ifeq ($(WASM),1)
else ifeq ($(shell uname -s),Darwin)
LDFLAGS     += -framework IOKit -framework IOSurface -framework QuartzCore -framework CoreFoundation
else
LDFLAGS     += -ldl -lpthread
endif
endif

CORE_OBJS := $(patsubst src/%.cpp,$(BUILD)/%.o,$(CORE_CPP)) \
             $(patsubst src/%.mm,$(BUILD)/%.mm.o,$(CORE_MM))
ifeq ($(WASM),1)
CORE_OBJS += $(BUILD)/lapack_eigen.o
# EIGEN_MPL2_ONLY: the build fails if any of Eigen's LGPL files is included
$(BUILD)/lapack_eigen.o: portable/wasm/lapack_eigen.cpp | $(BUILD)
	$(CXX) $(CXXFLAGS) -DEIGEN_MPL2_ONLY -I$(EIGEN) -MMD -MP -c $< -o $@

# make WASM=1 web: the same reference as a module a page can import, with no
# file system and no command line. web/sel2metal.mjs is its JavaScript side.
# make WASM=1 WEBGPU=1 web: a second module, web/sel2metal-webgpu.mjs, that
# has webgpu-f32 as well. It needs a browser with WebGPU and JSPI.
WEB_MODULE := web/sel2metal-$(if $(filter 1,$(WEBGPU)),webgpu,wasm).mjs
$(BUILD)/api.o: portable/wasm/api.cpp | $(BUILD)
	$(CXX) $(CXXFLAGS) -MMD -MP -c $< -o $@

$(WEB_MODULE): $(CORE_OBJS) $(BUILD)/api.o
	$(CXX) $(CXXFLAGS) $^ -sUSE_ZLIB=1 -sALLOW_MEMORY_GROWTH=1 -sMAXIMUM_MEMORY=4GB -sSTACK_SIZE=8MB \
	  -sMODULARIZE=1 -sEXPORT_ES6=1 -sENVIRONMENT=web,worker,node --no-entry \
	  -sEXPORTED_FUNCTIONS=_sel2metal_run,_sel2metal_value,_sel2metal_value_len,_sel2metal_param,_sel2metal_param_len,_sel2metal_data_clear,_sel2metal_data_put,_sel2metal_emit,_sel2metal_definitions,_malloc,_free \
	  -sEXPORTED_RUNTIME_METHODS=ccall,UTF8ToString,HEAPF64,HEAP32,FS -sFORCE_FILESYSTEM=1 $(WEB_LINK) -o $@

.PHONY: web web-check
web: $(WEB_MODULE)

# The module gives what the command line gives, for the same programs
# (and, when web/sel2metal-webgpu.mjs has been built, what Node can check of it)
# --experimental-wasm-jspi: the WebGPU module needs JSPI to load at all, and
# Node before 25 has it only behind this flag
web-check: $(WEB_MODULE) $(BIN)
	$(NODE) --experimental-wasm-jspi web/check.mjs $(BIN)
endif

BIN         := $(BUILD)/sel2metal$(EXE)
TEST_BIN    := $(BUILD)/test_sel2metal
GEN_BIN     := $(BUILD)/gen_example_data
GALLERY_BIN := $(BUILD)/make_gallery

.PHONY: step all data test gallery bench check-closed clean clean-all fuzz conformance adversarial portable-check cuda-test

all: $(BIN)

$(BUILD):
	mkdir -p $(BUILD)

$(BUILD)/%.o: src/%.cpp | $(BUILD)
	$(CXX) $(CXXFLAGS) -MMD -MP -c $< -o $@

$(BUILD)/%.mm.o: src/%.mm | $(BUILD)
	$(OBJCXX) $(OBJCXXFLAGS) -MMD -MP -c $< -o $@

$(BIN): $(CORE_OBJS) $(BUILD)/main.o
	$(LINK) $^ $(LDFLAGS) -o $@

$(BUILD)/gen_example_data.mm.o: tools/gen_example_data.mm | $(BUILD)
	$(OBJCXX) $(OBJCXXFLAGS) -MMD -MP -c $< -o $@

$(GEN_BIN): $(BUILD)/npz.o $(BUILD)/data_loader.mm.o $(BUILD)/gen_example_data.mm.o
ifeq ($(UNAME),Darwin)
	$(OBJCXX) $(OBJCXXFLAGS) $^ -framework Foundation -framework ImageIO -framework CoreGraphics -framework CoreText -lz -o $@
else
	$(OBJCXX) $(OBJCXXFLAGS) $^ -lz -o $@
endif

$(BUILD)/make_gallery.mm.o: tools/make_gallery.mm | $(BUILD)
	$(OBJCXX) $(OBJCXXFLAGS) -MMD -MP -c $< -o $@

$(GALLERY_BIN): $(CORE_OBJS) $(BUILD)/make_gallery.mm.o
	$(OBJCXX) $(OBJCXXFLAGS) $^ $(LDFLAGS) -o $@

FUZZ_BIN    := $(BUILD)/certfuzz$(EXE)

$(BUILD)/certfuzz_main.o: tools/certfuzz_main.cpp tools/certfuzz.hpp tools/numpy_pcg64.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) -MMD -MP -c $< -o $@

$(FUZZ_BIN): $(CORE_OBJS) $(BUILD)/certfuzz_main.o
	$(LINK) $^ $(LDFLAGS) -o $@

# make fuzz FIRST=1000 N=200: N seeds of every family, one JSON line a case
fuzz: $(FUZZ_BIN)
	$(RUN)$(FUZZ_BIN) $(or $(FIRST),0) $(or $(N),40)

# tools/gen_example_data.mm draws PNG fixtures with CoreGraphics. A Linux
# portable build has no ImageIO, so `make data` is a no-op there and the
# suites that need those fixtures skip them.
ifeq ($(UNAME),Darwin)
data: $(GEN_BIN)
	./$(GEN_BIN)
else
data:
	@echo "make data: skipped (example fixtures need macOS CoreGraphics)"
endif

$(BUILD)/test_main.o: tests/test_main.cpp | $(BUILD)
	$(CXX) $(CXXFLAGS) -MMD -MP -c $< -o $@

$(TEST_BIN): $(CORE_OBJS) $(BUILD)/test_main.o
	$(LINK) $^ $(LDFLAGS) -o $@

check-closed:
	sh scripts/check_closed.sh

# make check-wgsl: emit WGSL for the examples and have naga compile it
# (WGSL_REQUIRE_NAGA=1 to fail when naga is not installed)
.PHONY: check-wgsl
check-wgsl: $(BIN)
	BIN=$(BIN) sh scripts/check_wgsl_compile.sh

# make conformance: sel's conformance suite ($$SEL_REPO/conformance/suite.json),
# every case on the CPU reference. tests/conformance_gaps.txt lists what
# sel2metal does not do. make conformance ONLY=root/ runs the cases that match.
CONF_BIN := $(BUILD)/conformance$(EXE)

$(BUILD)/conformance.o: tests/conformance.cpp | $(BUILD)
	$(CXX) $(CXXFLAGS) -MMD -MP -c $< -o $@

$(CONF_BIN): $(CORE_OBJS) $(BUILD)/conformance.o
	$(LINK) $^ $(LDFLAGS) -o $@

# make conformance BACKEND=webgpu-f32 (or metal-f32) runs the cases on that
# backend: a number is held to 1e-5 of its size where the suite asks for more
# than float32 carries, a verdict is held as written, and what differs is in
# tests/conformance_gaps_<backend>.txt.
conformance: $(CONF_BIN)
	$(RUN)$(CONF_BIN) $(if $(BACKEND),--backend $(BACKEND)) $(ONLY)

adversarial: $(CONF_BIN)
	$(RUN)$(CONF_BIN) --suite adversarial $(ONLY)

# The conformance and adversarial suites ask for the CPU reference, which a
# FORCE_GPU build does not have, so they run in the ordinary build only.
ifeq ($(FORCE_GPU),1)
test: $(BIN) $(TEST_BIN) data check-closed
	./$(TEST_BIN)
else
test: $(BIN) $(TEST_BIN) $(CONF_BIN) data check-closed
	./$(TEST_BIN)
	./$(CONF_BIN)
	./$(CONF_BIN) --suite adversarial
endif

# make PORTABLE=1 portable-check: what a portable build can be held to. The
# closed-language check, sel's conformance and adversarial suites on the CPU
# reference (SEL_REPO), and the witness fuzzer's first 40 seeds of every family.
portable-check: $(BIN) $(CONF_BIN) $(FUZZ_BIN) check-closed
	$(RUN)$(CONF_BIN)
	$(RUN)$(CONF_BIN) --suite adversarial
	$(RUN)$(FUZZ_BIN) 0 40 > $(BUILD)/certfuzz.jsonl
	@echo "certfuzz: $$(wc -l < $(BUILD)/certfuzz.jsonl) lines written to $(BUILD)/certfuzz.jsonl"

gallery: $(GALLERY_BIN) data check-closed
	BUILD=$(BUILD) FORCE_GPU=$(FORCE_GPU) sh scripts/make_gallery.sh

bench: $(GALLERY_BIN) data check-closed
	BUILD=$(BUILD) FORCE_GPU=$(FORCE_GPU) sh scripts/run_benchmark.sh

# make step: one training step of sel's stories transformer on Metal, to
# examples/step.json. The pages pick it up at the next make bench or gallery.
step: $(GALLERY_BIN) data
	./$(GALLERY_BIN) step

# make CUDA=1 cuda-test: full verification suite + conformance + adversarial +
# certfuzz on Linux with NVIDIA CUDA Driver + NVRTC (requires build/sel_data or
# portable fixtures; skips macOS CoreGraphics data generator).
cuda-test: $(BIN) $(TEST_BIN) $(CONF_BIN) $(FUZZ_BIN) check-closed
	./$(TEST_BIN)
	./$(CONF_BIN)
	./$(CONF_BIN) --suite adversarial
	./$(FUZZ_BIN) 0 40 > $(BUILD)/certfuzz.jsonl
	@echo "certfuzz: $$(wc -l < $(BUILD)/certfuzz.jsonl) lines written to $(BUILD)/certfuzz.jsonl"

clean:
	rm -rf build build-gpu build-portable build-cuda build-cuda-gpu out

clean-all: clean
	rm -rf examples/files examples/manifest.json examples/benchmark.json

-include $(CORE_OBJS:.o=.d) $(BUILD)/main.d $(BUILD)/test_main.d $(BUILD)/gen_example_data.mm.d $(BUILD)/make_gallery.mm.d

# The compiler writes each object's header dependencies beside it (-MMD). Read
# them, so a changed header rebuilds what includes it.
-include $(wildcard $(BUILD)/*.d)
