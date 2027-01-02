# SPDX-License-Identifier: Apache-2.0
if (NOT "ascend950" IN_LIST ASCEND_COMPUTE_UNIT)
    return()
endif()

# Build the FP8 Q1 candidate in a separate package. Keep the production default.
set(AVSG_STRIPE_POLICY "default" CACHE STRING "AVSG scheduler policy")
set_property(CACHE AVSG_STRIPE_POLICY PROPERTY STRINGS default b4)
set(AVSG_STRIPE_POLICY_DEFINE "")
if (AVSG_STRIPE_POLICY STREQUAL "b4")
    add_compile_definitions(AVSG_STRIPE_DECISION_B4=1)
    set(AVSG_STRIPE_POLICY_DEFINE "-DAVSG_STRIPE_DECISION_B4=1")
elseif (NOT AVSG_STRIPE_POLICY STREQUAL "default")
    message(FATAL_ERROR "Invalid AVSG_STRIPE_POLICY: ${AVSG_STRIPE_POLICY}")
endif()

add_op_to_compiled_list()
if (BUILD_OPEN_PROJECT)
    target_sources(op_host_aclnn PRIVATE fused_quant_lightning_indexer_avsg_match_def.cpp)
endif()
add_ops_compile_options(
    OP_NAME FusedQuantLightningIndexerAvsgMatch
    OPTIONS --cce-auto-sync=off -Wno-deprecated-declarations ${AVSG_STRIPE_POLICY_DEFINE}
            -mllvm -cce-vf-remove-membar=false
            -mllvm -cce-aicore-hoist-movemask=false
)
if (NOT BUILD_OPS_RTY_KERNEL)
    add_modules_sources(OPTYPE fused_quant_lightning_indexer_avsg_match ACLNNTYPE aclnn)
endif()
