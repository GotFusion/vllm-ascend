"""Host-only integration test for the outer configure and prepare_build caches."""

import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from audit_policy_builds import FORCED_POLICIES, POLICIES, audit, val

CSRC = Path(__file__).resolve().parents[2] / "csrc"

# Exercise the actual config.cmake and prepare.sh without CANN or a device.
PROJECT = """
cmake_minimum_required(VERSION 3.16)
project(policy_test NONE)
set(BUILD_OPEN_PROJECT ON)
set(ASCEND_COMPUTE_UNIT ascend950)
set(ASCEND_OP_NAME fused_quant_lightning_indexer_avsg_match)
set(CANN_3RD_LIB_PATH "${CMAKE_CURRENT_SOURCE_DIR}")
set(BUILD_TYPE Release)
set(VERSION 1)
foreach(flag ENABLE_CCACHE BUILD_OPS_RTY_KERNEL ENABLE_BUILT_IN ENABLE_STATIC ENABLE_EXPERIMENTAL ENABLE_OOM)
    set(${flag} OFF)
endforeach()
include(cmake/config.cmake)
# Record the real operator's compile flags without loading CANN targets.
set(BUILD_OPEN_PROJECT OFF)
function(add_op_to_compiled_list)
endfunction()
function(add_modules_sources)
endfunction()
function(add_ops_compile_options)
    file(WRITE "${CMAKE_BINARY_DIR}/op-options.txt" "${ARGN}")
endfunction()
include(op-host.cmake)
add_custom_target(prepare_build)
"""


class PolicyBuildTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.src = self.root / "src"
        (self.src / "cmake/scripts").mkdir(parents=True)
        for name in ("cmake/config.cmake", "cmake/scripts/prepare.sh"):
            shutil.copyfile(CSRC / name, self.src / name)
        op = CSRC / "attention/fused_quant_lightning_indexer_avsg_match/op_host/CMakeLists.txt"
        shutil.copyfile(op, self.src / "op-host.cmake")
        (self.src / "CMakeLists.txt").write_text(PROJECT)

    def configure(self, name):
        build = self.root / name / "csrc/build"
        cmd = ["cmake", "-G", "Unix Makefiles", "-S", str(self.src), "-B", str(build)]
        if name != "unset":
            cmd.append(f"-DAVSG_STRIPE_POLICY={name}")
        return subprocess.run(cmd, env=dict(os.environ, MAX_JOBS="2"), capture_output=True, text=True)

    def test_nested_policy(self):
        for name in (*POLICIES, *FORCED_POLICIES, "unset"):
            with self.subTest(name=name):
                result = self.configure(name)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                build = self.root / name / "csrc/build"
                for folder in (build, build / "prepare_build"):
                    self.assertEqual(
                        val(folder / "CMakeCache.txt", "AVSG_STRIPE_POLICY"), "default" if name == "unset" else name
                    )

                    expected = {"force_ld": "0", "force_stripe": "32"}.get(name)
                    flags = (folder / "op-options.txt").read_text().split(";")
                    forced = [flag for flag in flags if flag.startswith("-DAVSG_TEST_STRIPE_TOPK_MULTIPLIER=")]
                    self.assertEqual(
                        forced, [] if expected is None else [f"-DAVSG_TEST_STRIPE_TOPK_MULTIPLIER={expected}"]
                    )

    def test_forced_pair_has_a_separate_inventory(self):
        for name in FORCED_POLICIES:
            src = self.root / name
            build = src / "csrc/build"
            kernels = build / "_CPack_Packages/ascend950"
            kernels.mkdir(parents=True)
            (build / "prepare_build").mkdir()
            (src / "build-invocation.txt").write_text("build_status=PASS\n")
            (src / "test.run").write_text(name)
            for folder in (build, build / "prepare_build"):
                (folder / "CMakeCache.txt").write_text(f"AVSG_STRIPE_POLICY:STRING={name}\n")
            for index in range(3):
                (kernels / f"FusedQuantLightningIndexerAvsgMatch_{index}.o").write_text(f"{name}-{index}")
            result = audit(self.root)
            self.assertEqual([row["policy"] for row in result["policies"]], list(FORCED_POLICIES))
            self.assertEqual(result["complete_artifacts"], name == "force_stripe")
            self.assertFalse(result["collision_detected"])
        (self.root / "force_ld/test.run").write_text("force_stripe")
        self.assertTrue(audit(self.root)["collision_detected"])
        (self.root / "default").mkdir()
        with self.assertRaisesRegex(ValueError, "separate build roots"):
            audit(self.root)

    def test_unknown_policy_rejected_before_subbuild(self):
        result = self.configure("other")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Invalid AVSG_STRIPE_POLICY", result.stderr)

    def test_outer_success_does_not_hide_inner_fallback(self):
        for name in POLICIES:
            src = self.root / name
            build = src / "csrc/build"
            (build / "prepare_build").mkdir(parents=True)
            (src / "build-invocation.txt").write_text("build_status=PASS\n")
            (build / "CMakeCache.txt").write_text(f"AVSG_STRIPE_POLICY:STRING={name}\n")
            (build / "prepare_build/CMakeCache.txt").write_text("AVSG_STRIPE_POLICY:STRING=default\n")
        report = audit(self.root)
        self.assertEqual([row["policy_verified"] for row in report["policies"]], [True, False, False])
        self.assertFalse(report["complete_artifacts"])


if __name__ == "__main__":
    unittest.main()
