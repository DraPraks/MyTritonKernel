"""Compare Triton and PyTorch softmax on the same input."""

import argparse
import csv
from datetime import datetime, timezone
from pathlib import Path

import torch
import triton
import triton.language as tl
from triton.testing import do_bench_proton, do_bench

# --vary selects which dimension changes. --fixed sets the other dimension.

# Hypothesis 1: my triton has higher memory bandwidth than PyTorch for row-wise softmax on small to medium matrices, converging for larger ones.
# Proof: ex_mytriton_pytorch\results_20261223_093134_326191Z.csv

# Hypothesis 2: pytorch softmax has higher register pressure than my triton, leading to lower memory bandwidth.
# This is a weaker candidate because cache pressure happens when we have more work per thread. 
# Here we keep the number of columns fixed across 2 methods.
# Experiment 1: vary rows, fixed columns. Power of 2^i | i [0, 14] rows
#
# python compare_mytriton_torch.py --vary rows --fixed 1024 
# Time in microseconds (lower is better). Bandwidth in GB/s (higher is better).
#     Rows     Cols   Triton us   Torch us   Triton GB/s   Torch GB/s
#        1    1,024       2.016      3.040          4.06         2.69
#        2    1,024       1.841      2.880          8.90         5.69
#        4    1,024       1.887      2.880         17.37        11.38
#        8    1,024       1.920      2.944         34.13        22.26
#       16    1,024       2.080      3.087         63.02        42.45
#       32    1,024       2.624      3.616         99.90        72.50
#       64    1,024       3.008      3.937        174.30       133.17
#      128    1,024       3.680      4.736        284.94       221.41
#      256    1,024       5.071      6.143        413.52       341.39
#      512    1,024       9.361      9.024        448.09       464.79
#    1,024    1,024      22.238     24.159        377.22       347.22
#    2,048    1,024      45.025     47.199        372.62       355.46
#    4,096    1,024      98.090     97.350        342.08       344.68
#    8,192    1,024     200.814    199.065        334.19       337.12
#   16,384    1,024     404.800    401.535        331.57       334.26
#
# Experiment 2: vary columns, fixed rows.
#     Rows     Cols   Triton us   Torch us   Triton GB/s   Torch GB/s
#      512        1       2.592      1.696          1.58         2.42
#      512        2       2.368      1.697          3.46         4.83
#      512        4       2.464      1.792          6.65         9.14
#      512        8       2.592      1.856         12.64        17.66
#      512       16       2.752      1.921         23.81        34.12
#      512       32       2.880      2.016         45.51        65.02
#      512       64       3.231      2.560         81.13       102.40
#      512      128       3.520      3.072        148.95       170.67
#      512      256       4.064      3.840        258.02       273.07
#      512      512       5.104      5.599        410.88       374.52
#      512    1,024       9.344      9.185        448.88       456.65
#      512    2,048      23.103     25.922        363.10       323.61
#      512    4,096      44.834     57.376        374.21       292.41
#      512    8,192      95.718     99.553        350.56       337.05
#      512   16,384     211.867    217.345        316.75       308.77
# Interestingly, when we vary columns (number of elements per row), torch outperforms my triton until 128 columns at which point is converges.
# Bandwidth peaks at 512 rows when we keep columns fixed at 1024. This is interesting.
# Even if I 

# why does Triton's advantage diminish as rows increase?
# why does PyTorch's advantage diminish as columns increase?

# Hypothesis 3: convergence of the 2 methods are due to L2 cache filling up



@triton.jit
def _unified_softmax(input_ptr, output_ptr, n_cols, BLOCK_SIZE: tl.constexpr):

    # 1. Locate this row in the flattened input.
    row = tl.program_id(0)
    columns = tl.arange(0, BLOCK_SIZE)
    offsets = row * n_cols + columns

    # 2. Ignore padding. Negative infinity never raises the maximum,
    #    and exp(-inf) contributes zero to the sum.
    valid = columns < n_cols
    values = tl.load(input_ptr + offsets, mask=valid, other=float("-inf"))

    # 3. Subtract the largest value so exp() cannot overflow.
    row_max = tl.max(values, axis=0)
    weights = tl.exp(values - row_max)
    row_sum = tl.sum(weights, axis=0)
    probabilities = weights / row_sum

    # 4. Write only the real columns.
    tl.store(output_ptr + offsets, probabilities, mask=valid)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--vary", choices=["rows", "columns"], default="rows")
    parser.add_argument("--fixed", type=int, default=1024, help="Size of the other dimension (default 1024)")
    parser.add_argument("--sizes", type=int, nargs="+", help="Sizes to test, separated by spaces")
    args = parser.parse_args()

    if args.sizes is None:
        args.sizes = [2 ** power for power in range(15)]
    if args.fixed < 1 or min(args.sizes) < 1:
        parser.error("All dimensions must be positive.")

    torch.manual_seed(42)
    results = []
    print("Time in microseconds (lower is better). Bandwidth in GB/s (higher is better).")
    print("    Rows     Cols   Triton us   Torch us   Triton GB/s   Torch GB/s")

    for size in args.sizes:
        if args.vary == "columns":
            rows = args.fixed
            cols = size
        else:
            rows = size
            cols = args.fixed

        # Triton needs a power of two. The kernel masks slots beyond the real columns.
        block_size = triton.next_power_of_2(cols)

        # Both kernels read the same matrix and write to separate outputs.
        x = torch.randn(rows, cols, device="cuda", dtype=torch.float32)
        triton_output = torch.empty_like(x)
        torch_output = torch.empty_like(x)

        # Proton needs a function it can call repeatedly.
        def run_triton():
            grid = (rows,)  # One program per row.
            _unified_softmax[grid](x, triton_output, cols, BLOCK_SIZE=block_size, num_warps=4)

        def run_torch():
            torch.softmax(x, dim=1, out=torch_output)

        # Check the answers before timing.
        run_triton()
        run_torch()
        torch.testing.assert_close(triton_output, torch_output, rtol=1e-5, atol=1e-7)

        # Proton returns milliseconds. Multiply by 1,000 to get microseconds.
        triton_us = do_bench_proton(run_triton, return_mode="median") * 1000
        torch_us = do_bench_proton(run_torch, return_mode="median") * 1000

        # Each float takes 4 bytes. Read it once and write it once.
        bytes_moved = rows * cols * 4 * 2
        triton_gbps = bytes_moved / triton_us / 1000
        torch_gbps = bytes_moved / torch_us / 1000

        print(f"{rows:8,} {cols:8,} {triton_us:11.3f} {torch_us:10.3f} {triton_gbps:13.2f} {torch_gbps:12.2f}")
        results.append([rows, cols, triton_us, torch_us, triton_gbps, torch_gbps])

    # Save the same table next to this script.
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    path = Path(__file__).with_name(f"results_{args.vary}_{timestamp}Z.csv")
    with path.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["rows", "columns", "triton_us", "torch_us", "triton_GB_s", "torch_GB_s"])
        writer.writerows(results)

    print(f"All shapes matched PyTorch. Saved {path.name}")
