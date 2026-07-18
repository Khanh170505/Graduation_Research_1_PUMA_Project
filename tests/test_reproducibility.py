import os
import random
import unittest

import numpy as np
import torch

from puma_research.reproducibility import (
    RunMonitor,
    make_torch_generator,
    seed_everything,
    seed_worker,
)


class ReproducibilityTests(unittest.TestCase):
    def test_seed_repeats_python_numpy_and_torch(self):
        seed_everything(2026, deterministic=True)
        first = (random.random(), float(np.random.rand()), float(torch.rand(1).item()))
        seed_everything(2026, deterministic=True)
        second = (random.random(), float(np.random.rand()), float(torch.rand(1).item()))

        self.assertEqual(first, second)
        self.assertEqual(os.environ["PYTHONHASHSEED"], "2026")
        self.assertTrue(torch.are_deterministic_algorithms_enabled())

    def test_worker_seed_repeats_python_and_numpy_from_torch_seed(self):
        torch.manual_seed(41)
        seed_worker(worker_id=0)
        first = (random.random(), float(np.random.rand()))
        torch.manual_seed(41)
        seed_worker(worker_id=0)
        second = (random.random(), float(np.random.rand()))

        self.assertEqual(first, second)

    def test_torch_generator_repeats_random_sequence(self):
        first = torch.rand(4, generator=make_torch_generator(73))
        second = torch.rand(4, generator=make_torch_generator(73))

        self.assertTrue(torch.equal(first, second))

    def test_cpu_monitor_reports_runtime_and_zero_cuda_memory(self):
        with RunMonitor(device="cpu") as monitor:
            sum(range(100))

        self.assertGreaterEqual(monitor.stats.runtime_seconds, 0.0)
        self.assertEqual(monitor.stats.peak_cuda_allocated_mb, 0.0)
        self.assertEqual(monitor.stats.peak_cuda_reserved_mb, 0.0)
        self.assertEqual(monitor.stats.gpu_name, "cpu")


if __name__ == "__main__":
    unittest.main()
