# PMPP v3 practice problems

PMPP v3 starts eight fresh leaderboards with the current hardened evaluations
from reference-kernels commit `4c06b025c9193d80f6748e3139d6e5e17423ad7a`.
The v2 leaderboard results remain available as an archive.

Use the names in [pmpp_v3.yaml](../pmpp_v3.yaml): `conv2d_v3`, `grayscale_v3`,
`histogram_v3`, `matmul_v3`, `prefixsum_v3`, `sort_v3`, `vectoradd_v3`, and
`vectorsum_v3`. All eight support B200, H100, A100, and L4.

```sh
popcorn submit --leaderboard grayscale_v3 --gpu B200 --mode leaderboard submission.py
```

The checks require plain, materialized tensors with the expected shape, dtype,
device, and finite values. Sorting checks the exact sorted input; prefix sum uses
a tolerance based on input magnitude. Ranked runs regenerate inputs and check
every timed output. V3 preserves those checks, test cases, and benchmark shapes
in an independent directory so later changes can be versioned separately.
