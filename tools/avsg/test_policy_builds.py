"""Host-only integration test for the outer configure and prepare_build caches."""

import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from audit_policy_builds import POLICIES, audit, val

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
set(AVSG_STRIPE_POLICY default CACHE STRING "AVSG policy")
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
        (self.src / "CMakeLists.txt").write_text(PROJECT)

    def configure(self, name):
        build = self.root / name / "csrc/build"
        cmd = ["cmake", "-G", "Unix Makefiles", "-S", str(self.src), "-B", str(build)]
        if name != "unset":
            cmd.append(f"-DAVSG_STRIPE_POLICY={name}")
        return subprocess.run(cmd, env=dict(os.environ, MAX_JOBS="2"), capture_output=True, text=True)

    def test_nested_policy(self):
        for name in (*POLICIES, "unset"):
            with self.subTest(name=name):
                result = self.configure(name)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                build = self.root / name / "csrc/build"
                for folder in (build, build / "prepare_build"):
                    self.assertEqual(
                        val(folder / "CMakeCache.txt", "AVSG_STRIPE_POLICY"), "default" if name == "unset" else name
                    )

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
