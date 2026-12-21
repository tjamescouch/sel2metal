CXX      := clang++
CXXFLAGS := -std=c++20 -O2 -Wall -Wextra -Wno-unused-parameter -DACCELERATE_NEW_LAPACK -Isrc
OBJCXX   := clang++
OBJCXXFLAGS := $(CXXFLAGS) -fobjc-arc
LDFLAGS  := -framework Foundation -framework Metal -framework Accelerate -lz

BUILD    := build

CORE_CPP := \
	src/lexer.cpp \
	src/parser.cpp \
	src/printer.cpp \
	src/npz.cpp \
	src/lower.cpp \
	src/autodiff.cpp \
	src/msl_codegen.cpp \
	src/exec_cpu.cpp \
	src/solvers.cpp

CORE_MM  := \
	src/metal_runtime.mm

CORE_OBJS := $(patsubst src/%.cpp,$(BUILD)/%.o,$(CORE_CPP)) \
             $(patsubst src/%.mm,$(BUILD)/%.mm.o,$(CORE_MM))

BIN      := $(BUILD)/sel2metal
TEST_BIN := $(BUILD)/test_sel2metal

.PHONY: all test check-closed clean

all: $(BIN)

$(BUILD):
	mkdir -p $(BUILD)

$(BUILD)/%.o: src/%.cpp | $(BUILD)
	$(CXX) $(CXXFLAGS) -MMD -MP -c $< -o $@

$(BUILD)/%.mm.o: src/%.mm | $(BUILD)
	$(OBJCXX) $(OBJCXXFLAGS) -MMD -MP -c $< -o $@

$(BIN): $(CORE_OBJS) $(BUILD)/main.o
	$(OBJCXX) $(OBJCXXFLAGS) $^ $(LDFLAGS) -o $@

$(BUILD)/test_main.o: tests/test_main.cpp | $(BUILD)
	$(CXX) $(CXXFLAGS) -MMD -MP -c $< -o $@

$(TEST_BIN): $(CORE_OBJS) $(BUILD)/test_main.o
	$(OBJCXX) $(OBJCXXFLAGS) $^ $(LDFLAGS) -o $@

check-closed:
	sh scripts/check_closed.sh

test: $(BIN) $(TEST_BIN) check-closed
	./$(TEST_BIN)

clean:
	rm -rf $(BUILD) out

-include $(CORE_OBJS:.o=.d) $(BUILD)/main.d $(BUILD)/test_main.d
