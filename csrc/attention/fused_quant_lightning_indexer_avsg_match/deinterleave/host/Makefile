# SPDX-License-Identifier: Apache-2.0
# Standalone Host archive. The default G build never enters this directory.
BUILD_DIR ?= build

# Recompile the requested target on every invocation. A different HIXL
# checkout can have older timestamps and must not reuse a previous ABI check.
.PHONY: all metadata check-headers queue
all: check-headers
	$(CXX) -iquote "$(HIXL_SOURCE_DIR)/include" -iquote "$(HIXL_SOURCE_DIR)/src" \
		$(CXXFLAGS) -std=c++17 -fPIC -Wall -Wextra -Werror -MMD -MF "$(BUILD_DIR)/bridge.d" \
		-c avsg_hixl_bridge.cpp -o "$(BUILD_DIR)/bridge.o"
	$(AR) rcs "$(BUILD_DIR)/libavsg_hixl_bridge.a" "$(BUILD_DIR)/bridge.o"

# Optional initialization helper. No HIXL runtime, Torch or CANN dependencies.
metadata: check-headers
	$(CXX) -iquote "$(HIXL_SOURCE_DIR)/include" -iquote "$(HIXL_SOURCE_DIR)/src" \
		$(CXXFLAGS) -std=c++17 -fPIC -Wall -Wextra -Werror -MMD -MF "$(BUILD_DIR)/metadata.d" \
		-shared avsg_kidx_metadata.cpp -o "$(BUILD_DIR)/libavsg_kidx_metadata.so"

# Optional Q1 queue, built separately from G. Use the same Torch ABI as the runtime.
queue: all
	@test -f "$(TORCH_DIR)/include/ATen/ATen.h" && test -f "$(TORCH_NPU_DIR)/include/torch_npu/csrc/framework/OpCommand.h" \
		&& test -f "$(CANN_DIR)/include/acl/acl.h" || { echo "Pass TORCH_DIR, TORCH_NPU_DIR and CANN_DIR" >&2; exit 1; }
	$(CXX) -iquote "$(HIXL_SOURCE_DIR)/include" -iquote "$(HIXL_SOURCE_DIR)/src" \
		$(CXXFLAGS) -std=c++17 -fPIC -O2 -c avsg_kidx_metadata.cpp -o "$(BUILD_DIR)/metadata.o"
	$(CXX) -I"$(TORCH_DIR)/include" -I"$(TORCH_DIR)/include/torch/csrc/api/include" \
		-I"$(TORCH_NPU_DIR)/include" -I"$(CANN_DIR)/include" \
		$(CXXFLAGS) -std=c++17 -fPIC -O2 -c avsg_kidx_queue.cpp -o "$(BUILD_DIR)/queue.o"
	bisheng --npu-arch=dav-3510 -O2 -fPIC -c ../avsg_kidx_launch.asc -o "$(BUILD_DIR)/launch.o"
	bisheng -shared -fPIC "$(BUILD_DIR)/queue.o" "$(BUILD_DIR)/launch.o" \
		"$(BUILD_DIR)/bridge.o" "$(BUILD_DIR)/metadata.o" -L"$(TORCH_DIR)/lib" \
		-L"$(TORCH_NPU_DIR)/lib" -L"$(CANN_DIR)/lib64" -ltorch -ltorch_cpu -lc10 -ltorch_npu \
		-lascendcl -ldl -o "$(BUILD_DIR)/libavsg_kidx_queue.so"

check-headers:
	@test -n "$(HIXL_SOURCE_DIR)" || { echo "Pass HIXL_SOURCE_DIR=<checkout>" >&2; exit 1; }
	@for header in include/hixl/aiv/hixl_aiv_xlat.h include/hixl/aiv/hixl_aiv_op_param.h \
		src/ops/hixl_kernel/aiv/hixl_aiv_launch.h; do \
		test -f "$(HIXL_SOURCE_DIR)/$$header" || { echo "Missing HIXL header: $$header" >&2; exit 1; }; \
	done
	mkdir -p "$(BUILD_DIR)"
