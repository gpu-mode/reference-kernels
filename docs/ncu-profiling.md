# Adding Nsight Compute support to a problem

> **Note:** Hosted Nsight Compute (NCU) profiling on Modal GPUs (`T4`, `L4`, `L4x4`, `A100`, `H100`, `B200`) is currently disabled in KernelBot. This guide still applies to non-Modal NVIDIA runners (such as GitHub NVIDIA runners via `--mode profile`), explicit Brev profiling (`--profile-brev`), and local `ncu` runs.

Nsight Compute (NCU) collects NVIDIA GPU hardware counters. To support it, a
problem's evaluator must implement `profile` mode and launch the submitted
kernel inside an NVTX push/pop range named exactly `custom_kernel`. Merely
accepting `profile` and running `torch.profiler` is insufficient.

This guide describes the Python evaluator contract used by KernelBot's non-Modal
NVIDIA runners and [popcorn-cli](https://github.com/gpu-mode/popcorn-cli). It
applies to a single NVIDIA GPU; AMD profiling uses `rocprofv3`, and NCU does
not support multi-GPU tasks.

## Choose an evaluator and benchmark shapes

Start with a working example:

- [QR v2 evaluator](../problems/linalg/qr_v2/eval.py): a dedicated NCU-compatible
  profile path, with correctness checking outside the captured range.
- [Shared NVIDIA evaluator](../problems/nvidia/eval.py): separate NCU and
  PyTorch profiler paths. Inspect the evaluator actually selected by your
  `task.yml`; a task-specific evaluator can differ from the shared one.

In `task.yml`, include the evaluator, input generator, submission, and their
imports in `files`, set `config.main` to the evaluator entry point, and provide
at least one representative entry under `benchmarks`. See the
[QR v2 task definition](../problems/linalg/qr_v2/task.yml).

KernelBot profiles `benchmarks`, not `tests`: it launches a separate evaluator
run for each benchmark entry. With `--profile-brev`, `--benchmark-index N`
selects the zero-based `benchmarks[N]`; omitting it profiles every benchmark
entry. The evaluator reads the benchmark specification file supplied by the
runner. Do not hardcode a shape or import a separate shape list for profiling.

Register the problem's leaderboard name, directory, and supported GPU names in
its competition YAML (for example, [linalg.yaml](../problems/linalg.yaml)).
KernelBot syncs that mapping into its leaderboard configuration and rejects
unsupported GPUs.

## Mark the submitted work

Adapt this worker to the task's existing `TestCase`, input cloning, and checking
helpers. `_clone_data` below is the task's cloning helper, not a library API;
use the same input-preservation semantics as your correctness/benchmark paths.
The `check_implementation` signature here follows the QR v2 evaluator.

```python
import torch
from torch.cuda.nvtx import range as nvtx_range

from reference import check_implementation, generate_input


def _run_single_profile_ncu(test):
    from submission import custom_kernel

    data = generate_input(**test.args)
    cloned = _clone_data(data)
    # Finish setup and cloning before entering the captured range.
    torch.cuda.synchronize()

    with nvtx_range("custom_kernel"):
        output = custom_kernel(cloned)
        torch.cuda.synchronize()

    # Keep reference work and correctness checking outside the captured range.
    return check_implementation(data, output)
```

The runner filters with `--nvtx --nvtx-include 'custom_kernel/'`. The trailing
slash selects a push/pop range; the range name in Python has no slash.
`torch.profiler.record_function("custom_kernel")` alone does not satisfy this
contract. A native CUDA evaluator needs the equivalent NVTX push/pop range,
with the NVTX headers and linking appropriate to its build.

Capture one call to the submitted implementation, rather than the benchmark's
repeated timing loop. That call may launch multiple CUDA kernels. NCU performs
its own replay to collect counters. If the implementation requires warmup or
JIT compilation before capture, do it outside the range, restore any mutated
inputs, and synchronize before entering the range.

If the evaluator uses worker processes, define the worker at module scope and
use the existing pool. The runner must use `--target-processes all` to capture
kernels launched in those children; KernelBot's NCU runner already does this.

## Dispatch and report profile results

Retain the evaluator's normal argument parsing, seeding, worker setup, and
`POPCORN_FD` logging protocol. For an evaluator with the QR-style checker, the
profile dispatcher can be:

```python
def run_profiling(logger, pool, tests):
    logger.log("benchmark-count", len(tests))
    passed = True
    for idx, test in enumerate(tests):
        logger.log(f"benchmark.{idx}.spec", test.spec)
        good, message = pool.apply(_run_single_profile_ncu, (test,))
        logger.log(f"benchmark.{idx}.status", "pass" if good else "fail")
        if not good:
            logger.log(f"benchmark.{idx}.error", message)
            passed = False
    logger.log("check", "pass" if passed else "fail")
    return 0 if passed else 112
```

In the existing `main`, handle `mode == "profile"` by returning
`run_profiling(logger, pool, tests)`. Preserve `sys.exit(main())` so the exit
status reaches the runner. Here `tests` is the evaluator's parsed input list;
for profile mode its contents come from the runner's benchmark file.

Do not invoke `ncu` or write `.ncu-rep` files from the evaluator. The runner
wraps the evaluator in NCU, applies capture options, and packages the reports.

If you keep a PyTorch profiler path, select the NCU worker explicitly:

```python
if os.environ.get("POPCORN_NCU") == "1":
    return pool.apply(_run_single_profile_ncu, (test,))
return pool.apply(_run_single_profile_torch, (test,))
```

This snippet assumes `import os` and both workers exist. Avoid
`bool(os.getenv("POPCORN_NCU", "0"))`: the string `"0"` is truthy. Do not run
`torch.profiler` inside the NCU path; both profilers can compete for profiling
resources. An NCU-only profile path, like QR v2's, can call its worker directly.

## Validate on a real GPU

Hosted Modal NCU profiling is currently disabled in KernelBot. Validate a new
problem's NCU path on a non-Modal NVIDIA GPU using one of:

- **GitHub NVIDIA runner (`--mode profile`)** for leaderboards configured on a
  non-Modal NVIDIA GPU (for example `B200_Nebius`):

  ```bash
  popcorn submit submission.py --leaderboard YOUR_LEADERBOARD \
    --gpu B200_Nebius --mode profile --no-tui
  ```

- **Explicit Brev profiler (`--profile-brev`)** when a Brev profiler endpoint is
  configured (`POPCORN_BREV_PROFILER_URL` or `BREV_PROFILER_URL`; see the
  [CLI profiling guide](https://github.com/gpu-mode/popcorn-cli/blob/main/docs/profiling.md)):

  ```bash
  popcorn submit submission.py --leaderboard YOUR_LEADERBOARD \
    --profile-brev --benchmark-index 0 --no-tui
  ```

- **Local `ncu`** on an NVIDIA GPU machine with `POPCORN_NCU=1` and a
  `POPCORN_FD` pipe/fd (evaluators exit with code 111 if `POPCORN_FD` is unset):

  ```bash
  POPCORN_NCU=1 POPCORN_FD=3 ncu --set full --target-processes all \
    --nvtx --nvtx-include 'custom_kernel/' --import-source 1 \
    --launch-count 10 --cache-control all --clock-control none \
    --replay-mode kernel --force-overwrite --export profile.ncu-rep \
    -- python3 eval.py profile benchmarks.txt 3>&1
  ncu --import profile.ncu-rep --page details > ncu-details.txt
  ncu --import profile.ncu-rep --page details --csv > ncu-details.csv
  ```

Check all of the following before claiming the new problem supports NCU:

1. The run resolves the intended problem directory and benchmark specification.
2. A nonempty `.ncu-rep` is saved and can be reopened by NCU (`--mode profile`
   saves a `profile_*.zip` archive containing `profile.ncu-rep`,
   `ncu-details.txt`, and `ncu-details.csv`; `--profile-brev` extracts them).
3. `ncu-details.txt` or `ncu-details.csv` names the intended submitted kernel and
   contains actual counter values. A successful process exit or an empty zip is
   not proof of capture.
4. A second, different benchmark shape captures cleanly. Check the remaining
   shapes as appropriate for the task; one small shape does not establish
   coverage for all workloads.
5. Normal `test` and `benchmark` modes still work after evaluator changes.

The default capture limit is 10 kernel launches per benchmark. With
`--profile-brev` (against a Brev endpoint advertising request capture options),
target a specific kernel or raise the launch count with `--ncu-kernel-name`,
`--ncu-kernel-name-base`, and `--ncu-launch-count`. For local `ncu` runs, pass
native `--kernel-name`, `--kernel-name-base`, and `--launch-count` flags
directly.

A filter that matches no launched kernels cannot produce a useful profile.
`--set full` requests a broad metric set but does not guarantee that every
metric exists or has data on every GPU. NCU leaves GPU clocks unchanged with
`--clock-control none`, so use the normal benchmark path for latency
comparisons.

## Record source provenance

Remote runners execute their synced `reference-kernels` revision, not your local
checkout. Publish the problem revision and have an operator sync it before
validating on a remote runner (Brev uses its own deployed checkout and must be
refreshed separately).

In the problem PR, record the resolved problem directory, `reference-kernels`
commit, GPU, benchmark indices tested, kernel filter/launch limit, and observed
artifacts.

## Troubleshooting

| Symptom | Check |
| --- | --- |
| `profile` mode is rejected | Confirm the target GPU is not a Modal GPU (Modal NCU profiling is disabled) and add real profile dispatch in the evaluator selected by `task.yml`. |
| No kernels captured | Check the exact NVTX push/pop range name, matching kernel filter, and child-process capture. |
| Only setup kernels appear | Move generation, cloning, and reference work outside the range; select the intended kernel or expand the launch limit. |
| Profiling initialization fails | Ensure the NCU path does not also start PyTorch's profiler; inspect the NCU version and driver/runtime errors. |
| Wrong shape or missing recent evaluator changes | Verify the synced `reference-kernels` revision on the runner; local edits are not automatically uploaded. |
| Timeout | Start with one shape and a bounded kernel capture; NCU replay can be much slower than a normal benchmark. |
