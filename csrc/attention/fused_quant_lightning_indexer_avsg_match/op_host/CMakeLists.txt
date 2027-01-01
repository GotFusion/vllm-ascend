# SPDX-License-Identifier: Apache-2.0
if (NOT "ascend950" IN_LIST ASCEND_COMPUTE_UNIT)
    return()
endif()

# Package-level scheduler policy selection. The default keeps the production
# profile. Relax and dynamic are explicit candidate package variants and do
# not depend on a runtime environment variable.
set(AVSG_STRIPE_POLICY "default" CACHE STRING "AVSG Stripe policy: default, relax, or dynamic")
set_property(CACHE AVSG_STRIPE_POLICY PROPERTY STRINGS default relax dynamic)
if (AVSG_STRIPE_POLICY STREQUAL "relax")
    add_compile_definitions(AVSG_STRIPE_DECISION_RELAX)
    set(AVSG_STRIPE_POLICY_DEFINE "-DAVSG_STRIPE_DECISION_RELAX=1")
elseif (AVSG_STRIPE_POLICY STREQUAL "dynamic")
    add_compile_definitions(AVSG_STRIPE_DECISION_DYNAMIC)
    set(AVSG_STRIPE_POLICY_DEFINE "-DAVSG_STRIPE_DECISION_DYNAMIC=1")
elseif (NOT AVSG_STRIPE_POLICY STREQUAL "default")
    message(FATAL_ERROR "AVSG_STRIPE_POLICY must be default, relax, or dynamic")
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
