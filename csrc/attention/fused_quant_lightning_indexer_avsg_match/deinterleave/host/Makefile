# SPDX-License-Identifier: Apache-2.0
# Standalone Host archive. The default G build never enters this directory.
BUILD_DIR ?= build

# Recompile this single translation unit on every invocation. A different HIXL
# checkout can have older timestamps and must not reuse a previous ABI check.
.PHONY: all
all:
	@test -n "$(HIXL_SOURCE_DIR)" || { echo "Pass HIXL_SOURCE_DIR=<checkout>" >&2; exit 1; }
	@for header in include/hixl/aiv/hixl_aiv_xlat.h include/hixl/aiv/hixl_aiv_op_param.h \
		src/ops/hixl_kernel/aiv/hixl_aiv_launch.h; do \
		test -f "$(HIXL_SOURCE_DIR)/$$header" || { echo "Missing HIXL header: $$header" >&2; exit 1; }; \
	done
	mkdir -p "$(BUILD_DIR)"
	$(CXX) -iquote "$(HIXL_SOURCE_DIR)/include" -iquote "$(HIXL_SOURCE_DIR)/src" \
		$(CXXFLAGS) -std=c++17 -fPIC -Wall -Wextra -Werror -MMD -MF "$(BUILD_DIR)/bridge.d" \
		-c avsg_hixl_bridge.cpp -o "$(BUILD_DIR)/bridge.o"
	$(AR) rcs "$(BUILD_DIR)/libavsg_hixl_bridge.a" "$(BUILD_DIR)/bridge.o"
