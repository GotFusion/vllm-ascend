# SPDX-License-Identifier: Apache-2.0
if (NOT "ascend950" IN_LIST ASCEND_COMPUTE_UNIT)
    return()
endif()

add_op_to_compiled_list()
if (BUILD_OPEN_PROJECT)
    target_sources(op_host_aclnn PRIVATE vllm_ascend_avsg_match_def.cpp)
endif()
add_ops_compile_options(
    OP_NAME VllmAscendAvsgMatch
    OPTIONS --cce-auto-sync=off
            -Wno-deprecated-declarations
            -mllvm -cce-vf-remove-membar=false
            -mllvm -cce-aicore-hoist-movemask=false
)
if (NOT BUILD_OPS_RTY_KERNEL)
    add_modules_sources(OPTYPE vllm_ascend_avsg_match ACLNNTYPE aclnn)
    # add_modules_sources only discovers *_infershape*.cpp automatically.
    target_sources(${OPHOST_NAME}_infer_obj PRIVATE avsg_match_proto.cpp)
endif()
