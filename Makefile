UNAME_S  := $(shell uname -s)

BUILD    := build

ifeq ($(UNAME_S),Darwin)
CXX      := clang++
CXXFLAGS := -std=c++20 -O2 -Wall -Wextra -Wno-unused-parameter -DACCELERATE_NEW_LAPACK -Isrc
OBJCXX   := clang++
OBJCXXFLAGS := $(CXXFLAGS) -fobjc-arc
LINK     := $(OBJCXX)
LINKFLAGS := $(OBJCXXFLAGS)
LDFLAGS  := -framework Foundation -framework Metal -framework Accelerate -framework ImageIO -framework CoreGraphics -framework CoreText -lz
else
CXX      ?= c++
CXXFLAGS := -std=c++20 -O2 -Wall -Wextra -Wno-unused-parameter -Isrc
LINK     := $(CXX)
LINKFLAGS := $(CXXFLAGS)
LDFLAGS  := -lopenblas -llapack -lz -lpthread
endif

# make FORCE_GPU=1 <target>: a build in which no graph is ever sent to the CPU
# (see built_to_force_gpu in src/solvers.hpp). It has its own build directory,
# and its bench and gallery write to examples-gpu/, not over examples/.
ifeq ($(FORCE_GPU),1)
CXXFLAGS    += -DFORCE_GPU_COMPUTATION
ifeq ($(UNAME_S),Darwin)
OBJCXXFLAGS += -DFORCE_GPU_COMPUTATION
LINKFLAGS   += -DFORCE_GPU_COMPUTATION
endif
BUILD       := build-gpu
endif

CORE_CPP := \
	src/lexer.cpp \
	src/parser.cpp \
	src/printer.cpp \
	src/npz.cpp \
	src/data_loader.cpp \
	src/lower.cpp \
	src/autodiff.cpp \
	src/msl_codegen.cpp \
	src/cuda_codegen.cpp \
	src/exec_cpu.cpp \
	src/solvers.cpp

ifeq ($(UNAME_S),Darwin)
CORE_MM  := \
	src/data_loader_images_apple.mm \
	src/metal_runtime.mm
else
CORE_CPP += \
	src/data_loader_images_linux.cpp \
	src/metal_runtime_stub.cpp
CORE_MM  :=
endif

CORE_OBJS := $(patsubst src/%.cpp,$(BUILD)/%.o,$(CORE_CPP)) \
             $(patsubst src/%.mm,$(BUILD)/%.mm.o,$(CORE_MM))

BIN         := $(BUILD)/sel2metal
TEST_BIN    := $(BUILD)/test_sel2metal
GEN_BIN     := $(BUILD)/gen_example_data
GALLERY_BIN := $(BUILD)/make_gallery
FUZZ_BIN    := $(BUILD)/certfuzz
CONF_BIN    := $(BUILD)/conformance

.PHONY: step all data test gallery bench check-closed clean clean-all fuzz conformance

all: $(BIN)

$(BUILD):
	mkdir -p $(BUILD)

$(BUILD)/%.o: src/%.cpp | $(BUILD)
	$(CXX) $(CXXFLAGS) -MMD -MP -c $< -o $@

ifeq ($(UNAME_S),Darwin)
$(BUILD)/%.mm.o: src/%.mm | $(BUILD)
	$(OBJCXX) $(OBJCXXFLAGS) -MMD -MP -c $< -o $@
endif

$(BIN): $(CORE_OBJS) $(BUILD)/main.o
	$(LINK) $(LINKFLAGS) $^ $(LDFLAGS) -o $@

ifeq ($(UNAME_S),Darwin)
$(BUILD)/gen_example_data.mm.o: tools/gen_example_data.mm | $(BUILD)
	$(OBJCXX) $(OBJCXXFLAGS) -MMD -MP -c $< -o $@

$(GEN_BIN): $(BUILD)/npz.o $(BUILD)/data_loader.o $(BUILD)/data_loader_images_apple.mm.o $(BUILD)/gen_example_data.mm.o
	$(OBJCXX) $(OBJCXXFLAGS) $^ -framework Foundation -framework ImageIO -framework CoreGraphics -framework CoreText -lz -o $@

$(BUILD)/make_gallery.mm.o: tools/make_gallery.mm | $(BUILD)
	$(OBJCXX) $(OBJCXXFLAGS) -MMD -MP -c $< -o $@

$(GALLERY_BIN): $(CORE_OBJS) $(BUILD)/make_gallery.mm.o
	$(OBJCXX) $(OBJCXXFLAGS) $^ $(LDFLAGS) -o $@

data: $(GEN_BIN)
	./$(GEN_BIN)
else
data:
	@echo "note: synthetic image fixture generator (tools/gen_example_data.mm) requires macOS CoreGraphics/CoreText; skipping on $(UNAME_S)"
endif

$(BUILD)/certfuzz_main.o: tools/certfuzz_main.cpp tools/certfuzz.hpp tools/numpy_pcg64.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) -MMD -MP -c $< -o $@

$(FUZZ_BIN): $(CORE_OBJS) $(BUILD)/certfuzz_main.o
	$(LINK) $(LINKFLAGS) $^ $(LDFLAGS) -o $@

# make fuzz FIRST=1000 N=200: N seeds of every family, one JSON line a case
fuzz: $(FUZZ_BIN)
	./$(FUZZ_BIN) $(or $(FIRST),0) $(or $(N),40)

$(BUILD)/test_main.o: tests/test_main.cpp | $(BUILD)
	$(CXX) $(CXXFLAGS) -MMD -MP -c $< -o $@

$(TEST_BIN): $(CORE_OBJS) $(BUILD)/test_main.o
	$(LINK) $(LINKFLAGS) $^ $(LDFLAGS) -o $@

check-closed:
	sh scripts/check_closed.sh

# make conformance: sel's conformance suite ($$SEL_REPO/conformance/suite.json),
# every case on the CPU reference. tests/conformance_gaps.txt lists what
# sel2metal does not do. make conformance ONLY=root/ runs the cases that match.
$(BUILD)/conformance.o: tests/conformance.cpp | $(BUILD)
	$(CXX) $(CXXFLAGS) -MMD -MP -c $< -o $@

$(CONF_BIN): $(CORE_OBJS) $(BUILD)/conformance.o
	$(LINK) $(LINKFLAGS) $^ $(LDFLAGS) -o $@

conformance: $(CONF_BIN)
	./$(CONF_BIN) $(ONLY)

# The conformance suite asks for the CPU reference, which a FORCE_GPU build
# does not have, so it runs in the ordinary build only.
ifeq ($(FORCE_GPU),1)
test: $(BIN) $(TEST_BIN) data check-closed
	./$(TEST_BIN)
else
test: $(BIN) $(TEST_BIN) $(CONF_BIN) data check-closed
	./$(TEST_BIN)
	./$(CONF_BIN)
endif

gallery: $(GALLERY_BIN) data check-closed
	BUILD=$(BUILD) FORCE_GPU=$(FORCE_GPU) sh scripts/make_gallery.sh

bench: $(GALLERY_BIN) data check-closed
	BUILD=$(BUILD) FORCE_GPU=$(FORCE_GPU) sh scripts/run_benchmark.sh

# make step: one training step of sel's stories transformer on Metal, to
# examples/step.json. The pages pick it up at the next make bench or gallery.
step: $(GALLERY_BIN) data
	./$(GALLERY_BIN) step

clean:
	rm -rf build build-gpu out

clean-all: clean
	rm -rf examples/files examples/manifest.json examples/benchmark.json

-include $(CORE_OBJS:.o=.d) $(BUILD)/main.d $(BUILD)/test_main.d $(BUILD)/conformance.d $(BUILD)/certfuzz_main.d
ifeq ($(UNAME_S),Darwin)
-include $(BUILD)/gen_example_data.mm.d $(BUILD)/make_gallery.mm.d
endif

# The compiler writes each object's header dependencies beside it (-MMD). Read
# them, so a changed header rebuilds what includes it.
-include $(wildcard $(BUILD)/*.d)
