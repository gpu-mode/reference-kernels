"""Exercise the PMPP v3 profile entry point without a CUDA installation."""

import base64
import importlib.util
import multiprocessing
import os
import sys
import tempfile
import unittest
from contextlib import contextmanager
from multiprocessing.pool import ThreadPool
from pathlib import Path
from types import SimpleNamespace
from unittest import mock


class FakeTensor:
    def __init__(self, value, events):
        self.value = value
        self.events = events

    def clone(self):
        self.events.append("clone")
        return FakeTensor(self.value, self.events)


class ProfileDispatchTest(unittest.TestCase):
    def setUp(self):
        self.events = []
        self.calls = []
        self.inputs = []
        self.profiler = mock.MagicMock()
        prof = self.profiler.return_value.__enter__.return_value
        prof.key_averages.return_value.table.return_value = "torch profile report?"

        cuda = SimpleNamespace(
            nvtx=SimpleNamespace(range=self.nvtx_range),
            synchronize=lambda: self.events.append("sync"),
        )
        profiler = SimpleNamespace(
            profile=self.profiler,
            record_function=mock.MagicMock(),
            ProfilerActivity=SimpleNamespace(CPU="cpu", CUDA="cuda"),
        )
        self.submission = SimpleNamespace(custom_kernel=self.kernel)
        modules = {
            "torch": SimpleNamespace(Tensor=FakeTensor, cuda=cuda, profiler=profiler),
            "torch.cuda": cuda,
            "torch.cuda.nvtx": cuda.nvtx,
            "torch.profiler": profiler,
            "task": SimpleNamespace(TestSpec=dict),
            "utils": SimpleNamespace(set_seed=lambda seed: None, clear_l2_cache=None),
            "reference": SimpleNamespace(
                generate_input=self.generate, check_implementation=self.check
            ),
            "submission": self.submission,
        }
        self.enterContext(mock.patch.dict(sys.modules, modules))
        path = Path(__file__).resolve().parents[2] / "problems" / "pmpp_v3" / "eval.py"
        spec = importlib.util.spec_from_file_location("pmpp_v3_eval", path)
        self.evaluator = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = self.evaluator
        spec.loader.exec_module(self.evaluator)
        context = multiprocessing.get_context("spawn")
        self.enterContext(mock.patch.object(context, "Pool", ThreadPool))

    @contextmanager
    def nvtx_range(self, name):
        self.events.append(("push", name))
        try:
            yield
        finally:
            self.events.append(("pop", name))

    def generate(self, size, seed):
        self.events.append(("generate", size, seed))
        data = (FakeTensor(size, self.events), FakeTensor(0, self.events))
        self.inputs.append(data)
        return data

    def kernel(self, data):
        source, output = data
        self.calls.append(data)
        self.events.append(("call", source.value, output.value))
        output.value = source.value + 1
        source.value = -1
        return output

    def check(self, data, output):
        self.events.append("check")
        return (True, "") if output.value == data[0].value + 1 else (False, "mismatch")

    def run_profile(self, flag, specs=("size: 4; seed: 7",)):
        with tempfile.TemporaryDirectory() as folder, mock.patch.dict(os.environ):
            cases = Path(folder) / "benchmarks.txt"
            cases.write_text("\n".join(specs))
            os.environ.pop("POPCORN_SEED", None)
            if flag is None:
                os.environ.pop("POPCORN_NCU", None)
            else:
                os.environ["POPCORN_NCU"] = flag
            with tempfile.TemporaryFile("w+") as log:
                os.environ["POPCORN_FD"] = str(os.dup(log.fileno()))
                with mock.patch.object(sys, "argv", ["eval.py", "profile", str(cases)]):
                    status = self.evaluator.main()
                log.seek(0)
                return status, dict(line.rstrip().split(": ", 1) for line in log)

    def test_ncu_warms_up_then_captures_one_fresh_call(self):
        status, log = self.run_profile("1")
        self.profiler.assert_not_called()
        self.assertEqual(status, 0)
        self.assertEqual(
            log,
            {
                "benchmark-count": "1",
                "benchmark.0.spec": "size: 4; seed: 7",
                "benchmark.0.status": "pass",
                "check": "pass",
            },
        )
        self.assertEqual(
            self.events,
            [
                ("push", "generate input"),
                ("generate", 4, 7),
                "sync",
                ("pop", "generate input"),
                "clone",
                "clone",
                ("call", 4, 0),
                "sync",
                "clone",
                "clone",
                "sync",
                ("push", "custom_kernel"),
                ("call", 4, 0),
                "sync",
                ("pop", "custom_kernel"),
                "check",
            ],
        )
        warmup, captured = self.calls
        for original, first, second in zip(self.inputs[0], warmup, captured):
            self.assertIsNot(first, second)
            self.assertIsNot(first, original)
            self.assertIsNot(second, original)
        self.assertEqual([x.value for x in self.inputs[0]], [4, 0])

    def test_failed_capture_followed_by_pass_still_returns_112(self):
        def faulty_kernel(data):
            result = self.kernel(data)
            if len(self.calls) == 2:  # Only the first measured output is wrong.
                result.value = 0
            return result

        self.submission.custom_kernel = faulty_kernel
        status, log = self.run_profile("1", ["size: 4; seed: 7", "size: 8; seed: 9"])
        self.assertEqual(status, 112)
        self.assertEqual(log["benchmark.0.status"], "fail")
        self.assertEqual(log["benchmark.0.error"], "mismatch")
        self.assertEqual(log["benchmark.1.status"], "pass")
        self.assertEqual(log["check"], "fail")

    def test_capture_exception_unwinds_the_range(self):
        def raising_kernel(data):
            if self.calls:
                raise RuntimeError("kernel failed")
            return self.kernel(data)

        self.submission.custom_kernel = raising_kernel
        with self.assertRaisesRegex(RuntimeError, "kernel failed"):
            self.run_profile("1")
        self.assertEqual(self.events[-1], ("pop", "custom_kernel"))
        self.assertNotIn("check", self.events)

    def test_only_exact_one_selects_ncu(self):
        for value in (None, "", "0", "true", "01"):
            with self.subTest(value=value):
                self.calls.clear()
                self.events.clear()
                self.profiler.reset_mock()
                status, log = self.run_profile(value)
                self.assertIn(
                    status, (None, 0)
                )  # Both exit successfully under sys.exit.
                self.assertEqual(log["check"], "pass")
                encoded = base64.b64encode(b"torch profile report?", altchars=b"+*")
                self.assertEqual(log["benchmark.0.report"], encoded.decode())
                self.assertNotIn("benchmark.0.status", log)
                self.assertEqual(len(self.calls), 1)
                self.profiler.assert_called_once()


if __name__ == "__main__":
    unittest.main()
