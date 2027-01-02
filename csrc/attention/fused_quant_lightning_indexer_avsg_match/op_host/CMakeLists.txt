# SPDX-License-Identifier: Apache-2.0
if (NOT "ascend950" IN_LIST ASCEND_COMPUTE_UNIT)
    return()
endif()

# Package-level scheduler policy selection. The default keeps the production
# profile. Relax and dynamic are explicit candidate package variants and do
# not depend on a runtime environment variable.
set(AVSG_STRIPE_POLICY "default" CACHE STRING "AVSG scheduler policy (force_* variants are for tests only)")
set_property(CACHE AVSG_STRIPE_POLICY PROPERTY STRINGS default relax dynamic force_ld force_stripe)
if (AVSG_STRIPE_POLICY STREQUAL "relax")
    add_compile_definitions(AVSG_STRIPE_DECISION_RELAX)
    set(AVSG_STRIPE_POLICY_DEFINE "-DAVSG_STRIPE_DECISION_RELAX=1")
elseif (AVSG_STRIPE_POLICY STREQUAL "dynamic")
    add_compile_definitions(AVSG_STRIPE_DECISION_DYNAMIC)
    set(AVSG_STRIPE_POLICY_DEFINE "-DAVSG_STRIPE_DECISION_DYNAMIC=1")
elseif (AVSG_STRIPE_POLICY STREQUAL "force_ld" OR AVSG_STRIPE_POLICY STREQUAL "force_stripe")
    # Diagnostic packages only. The multiplier overrides all modes in the package.
    # Limit comparisons to eligible FP8 H32/Q1 shapes and check the chosen tier.
    if (AVSG_STRIPE_POLICY STREQUAL "force_ld")
        set(_avsg_multiplier 0)
    else()
        set(_avsg_multiplier 32)
    endif()
    add_compile_definitions(AVSG_TEST_STRIPE_TOPK_MULTIPLIER=${_avsg_multiplier})
    set(AVSG_STRIPE_POLICY_DEFINE "-DAVSG_TEST_STRIPE_TOPK_MULTIPLIER=${_avsg_multiplier}")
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
