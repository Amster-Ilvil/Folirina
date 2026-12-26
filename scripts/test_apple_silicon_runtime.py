#!/usr/bin/env python3
"""Apple Silicon chip parsing and GPU scheduling, including M6."""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from manga_hd_transfer.accelerator_policy import (
    AppleHardwareInfo,
    _chip_generation,
    chip_generation_rank,
    modern_apple_schedule,
    recommended_mps_memory_fraction,
)
from manga_hd_transfer.m6_runtime_plan import (
    _accelerator_auto_enabled,
    build_m6_runtime_plan,
    effective_model_size,
    should_auto_decode_prefetch,
)
from manga_hd_transfer.onnx_coreml import coreml_compute_units, coreml_provider_options


def _hw(**overrides) -> AppleHardwareInfo:
    values = dict(
        platform="Darwin",
        architecture="arm64",
        chip="Apple M6 Pro",
        generation="M6",
        memory_gb=24.0,
        cpu_cores=12,
        macos="26.0",
        is_apple_silicon=True,
        is_m6=True,
        available_memory_gb=12.0,
        accelerator_backend="mps",
        accelerator_name="Apple M6 Pro",
        mps_available=True,
        unified_memory=True,
    )
    values.update(overrides)
    return AppleHardwareInfo(**values)


class AppleSiliconRuntimeTests(unittest.TestCase):
    def test_chip_generation_accepts_m6_variants_and_virtual_labels(self):
        self.assertEqual(_chip_generation("Apple M6"), "M6")
        self.assertEqual(_chip_generation("Apple M6 Pro"), "M6")
        self.assertEqual(_chip_generation("Apple M6 Max"), "M6")
        self.assertEqual(_chip_generation("Apple M6 Ultra"), "M6")
        self.assertEqual(_chip_generation("Apple M5 Pro (Virtual)"), "M5")
        self.assertEqual(_chip_generation("Apple M10"), "M10")
        self.assertEqual(_chip_generation("Apple M1"), "M1")
        self.assertEqual(chip_generation_rank("M6"), 6)
        self.assertGreater(chip_generation_rank("M7"), chip_generation_rank("M6"))

    def test_m6_and_later_use_modern_schedule(self):
        self.assertTrue(modern_apple_schedule(_hw()))
        self.assertTrue(modern_apple_schedule(_hw(chip="Apple M7", generation="M7", is_m6=False)))
        self.assertFalse(modern_apple_schedule(_hw(chip="Apple M5 Pro", generation="M5", is_m6=False)))

    def test_packaged_apple_gpu_enables_plan_without_torch(self):
        packaged = _hw(
            chip="Apple M5", generation="M5", is_m6=False,
            accelerator_backend="apple_gpu", mps_available=False,
        )
        self.assertTrue(_accelerator_auto_enabled(None, packaged))
        self.assertTrue(should_auto_decode_prefetch(None, hw=packaged))

    def test_m6_detector_defaults_follow_memory_tier(self):
        conservative = _hw(memory_gb=16.0, available_memory_gb=8.0)
        performance = _hw(memory_gb=32.0, available_memory_gb=20.0)
        self.assertEqual(effective_model_size("mangalens", 1600, hw=conservative), 1152)
        self.assertEqual(effective_model_size("mangalens", 1600, hw=performance), 1536)
        plan = build_m6_runtime_plan(None, hw=performance)
        self.assertTrue(plan.enabled)
        self.assertEqual(plan.koharu_shape, 1536)
        self.assertEqual(plan.profile, "m6_performance")

    def test_m5_keeps_shipped_detector_defaults(self):
        m5 = _hw(chip="Apple M5 Pro", generation="M5", is_m6=False, memory_gb=24.0, available_memory_gb=12.0)
        self.assertEqual(effective_model_size("mangalens", 1600, hw=m5), 1600)

    def test_unprobed_apple_silicon_uses_memory_tier_fraction(self):
        hw = _hw(accelerator_backend="apple_gpu", mps_available=False, memory_gb=16.0)
        self.assertEqual(recommended_mps_memory_fraction(hw), 0.75)

    def test_coreml_gpu_option_maps_to_cpu_and_gpu(self):
        self.assertEqual(coreml_compute_units("gpu"), "CPUAndGPU")
        self.assertEqual(coreml_compute_units("auto"), "ALL")
        options = coreml_provider_options(compute_units="gpu", cache_dir="/tmp/folirina-coreml", static_shapes=True)
        self.assertEqual(options["MLComputeUnits"], "CPUAndGPU")
        self.assertEqual(options["ModelFormat"], "MLProgram")
        self.assertEqual(options["RequireStaticInputShapes"], "1")

    def test_live_chip_override_recognizes_m6(self):
        from manga_hd_transfer import accelerator_policy as policy
        policy._STABLE = None
        with patch.dict(os.environ, {"MHD_TEST_APPLE_CHIP": "Apple M6 Max"}, clear=False):
            apple, chip, generation, is_m6 = policy._apple_identity()
        if apple:
            self.assertEqual(chip, "Apple M6 Max")
            self.assertEqual(generation, "M6")
            self.assertTrue(is_m6)


if __name__ == "__main__":
    unittest.main()
