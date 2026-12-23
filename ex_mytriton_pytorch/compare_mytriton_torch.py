"""Compare Triton and PyTorch softmax on the same input."""

import argparse
import csv
import multiprocessing
import os
from tempfile import TemporaryDirectory
from datetime import datetime, timezone
from pathlib import Path

import torch
import triton
import triton.language as tl
from triton.testing import do_bench_proton, do_bench

# --vary selects which dimension changes. --fixed sets the other dimension.

# Hypothesis 1: my triton has higher memory bandwidth than PyTorch for row-wise softmax on small to medium matrices, converging for larger ones.
# See Experiment 1 below.

# Hypothesis 2: pytorch softmax has higher register pressure than my triton, leading to lower memory bandwidth.
# This is a weaker candidate because cache pressure happens when we have more work per thread. 
# Here we keep the number of columns fixed across 2 methods.
# RTX 5060 Laptop GPU, FP32. Times in microseconds, bandwidth in GB/s.
# The last two columns show free VRAM in GiB after each benchmark.
#
# Experiment 1: vary rows, fixed columns. Rows = 2^i for i from 0 to 14.
#
# python compare_mytriton_torch.py --vary rows --fixed 1024
# results_rows_20261223_202726Z.csv
#     Rows     Cols   Triton us   Torch us   Triton GB/s   Torch GB/s   After Triton   After Torch
#        1    1,024       1.888      3.040          4.34         2.69          6.614         6.614
#        2    1,024       1.888      2.945          8.68         5.56          6.614         6.614
#        4    1,024       1.920      3.072         17.07        10.67          6.614         6.614
#        8    1,024       1.953      2.976         33.57        22.02          6.614         6.614
#       16    1,024       2.016      3.040         65.02        43.12          6.614         6.614
#       32    1,024       2.688      3.648         97.52        71.86          6.614         6.614
#       64    1,024       3.040      4.000        172.46       131.07          6.614         6.614
#      128    1,024       3.744      4.896        280.11       214.17          6.614         6.614
#      256    1,024       5.152      6.431        407.06       326.10          6.614         6.614
#      512    1,024      10.719      9.455        391.30       443.61          6.597         6.597
#    1,024    1,024      21.633     23.248        387.77       360.82          6.597         6.597
#    2,048    1,024      47.584     47.452        352.58       353.56          6.597         6.597
#    4,096    1,024     101.709    101.406        329.91       330.89          6.585         6.585
#    8,192    1,024     200.569    200.143        334.59       335.30          6.554         6.554
#   16,384    1,024     402.628    402.744        333.35       333.26          6.491         6.491
#
# Interestingly, with 1,024 columns, my Triton peaked at 256 rows and PyTorch at 512.
# From 2,048 rows onwards, their bandwidth was within 0.3% in this run.
#
# Experiment 2: vary columns, fixed rows.
#
# python compare_mytriton_torch.py --vary columns --fixed 512
# results_columns_20261223_202850Z.csv
#     Rows     Cols   Triton us   Torch us   Triton GB/s   Torch GB/s   After Triton   After Torch
#      512        1       2.464      1.696          1.66         2.42          6.614         6.614
#      512        2       2.624      1.760          3.12         4.65          6.614         6.614
#      512        4       2.720      1.920          6.02         8.53          6.614         6.614
#      512        8       3.136      2.080         10.45        15.75          6.614         6.614
#      512       16       2.944      2.015         22.26        32.52          6.614         6.614
#      512       32       3.007      2.096         43.58        62.55          6.614         6.614
#      512       64       3.296      2.783         79.53        94.19          6.614         6.614
#      512      128       3.840      3.232        136.53       162.22          6.614         6.614
#      512      256       4.319      3.968        242.78       264.26          6.614         6.614
#      512      512       5.183      5.984        404.62       350.46          6.614         6.614
#      512    1,024      10.992      9.091        381.58       461.37          6.597         6.597
#      512    2,048      20.639     25.680        406.45       326.67          6.597         6.597
#      512    4,096      45.791     59.360        366.39       282.64          6.597         6.597
#      512    8,192      97.791    112.414        343.12       298.49          6.585         6.585
#      512   16,384     197.664    204.696        339.51       327.85          6.554         6.554
#
# When I vary columns (number of elements per row), PyTorch wins through 256 columns.
# My Triton wins at 512, PyTorch wins again at 1,024, then my Triton wins from 2,048 onwards.
#
# Why does Triton's advantage diminish as rows increase?
# Why does PyTorch's advantage diminish as columns increase?

# Finding: I couldn't reproduce PyTorch's earlier slowdown at 16k x 16k in isolation.
# Both commands test the same shape. PyTorch reached about 326 GB/s in both runs.
# I still don't know if execution history caused the earlier slowdown.

# python compare_mytriton_torch.py --vary rows --fixed 16384 --sizes 16384
# results_rows_20261223_202915Z.csv
#     Rows     Cols   Triton us   Torch us   Triton GB/s   Torch GB/s   After Triton   After Torch
#   16,384   16,384    6519.146   6586.870        329.41       326.02          4.616         4.616

# python compare_mytriton_torch.py --vary columns --fixed 16384 --sizes 16384
# results_columns_20261223_202954Z.csv
#     Rows     Cols   Triton us   Torch us   Triton GB/s   Torch GB/s   After Triton   After Torch
#   16,384   16,384    6496.568   6583.797        330.56       326.18          4.616         4.616

# This leads us to execution history. My other concerns were also 1) row-col pairs aren't independent 2) triton-torch comparison aren't indepdendent. 
# Solution: 
# The execution order is now:

# For each (rows, columns):

#     Start fresh process
#     ├── Allocate input and output
#     ├── Benchmark Triton
#     ├── Measure free VRAM
#     └── Exit and release GPU memory

#     Start fresh process
#     ├── Allocate input and output
#     ├── Benchmark PyTorch
#     ├── Measure free VRAM
#     └── Exit and release GPU memory

#     Compare results on CPU
#     Move to next shape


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


def benchmark(method, rows, cols, result_path):
    # A fresh process and the same seed give both kernels identical inputs.
    torch.manual_seed(42)
    assert torch.cuda.memory_allocated() == 0
    x = torch.randn(rows, cols, device="cuda", dtype=torch.float32)
    output = torch.empty_like(x)

    if method == "triton":
        grid = (rows,)  # One program per row.
        block_size = triton.next_power_of_2(cols)

        def run():
            _unified_softmax[grid](x, output, cols, BLOCK_SIZE=block_size, num_warps=4)
    else:
        def run():
            torch.softmax(x, dim=1, out=output)

    run()  # Warm up before timing.
    time_us = do_bench_proton(run, return_mode="median") * 1000
    torch.cuda.synchronize()
    free_bytes, _ = torch.cuda.mem_get_info()

    # Save the answer on the CPU so the GPU process can exit completely.
    torch.save((time_us, free_bytes / 1024**3, output.cpu()), result_path)


def run_independently(method, rows, cols):
    with TemporaryDirectory() as folder:
        path = Path(folder) / "result.pt"
        process = multiprocessing.get_context("spawn").Process(
            target=benchmark, args=(method, rows, cols, path)
        )
        process.start()
        process.join()  # Wait for this process to release its GPU memory.
        if process.exitcode != 0:
            raise RuntimeError(f"{method} failed for {rows} x {cols}")
        return torch.load(path, map_location="cpu", weights_only=True)


if __name__ == "__main__":
    # Child processes inherit this setting before they import Triton.
    os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")

    parser = argparse.ArgumentParser()
    parser.add_argument("--vary", choices=["rows", "columns"], default="rows")
    parser.add_argument("--fixed", type=int, default=1024, help="Size of the other dimension (default 1024)")
    parser.add_argument("--sizes", type=int, nargs="+", help="Sizes to test, separated by spaces")
    args = parser.parse_args()

    if args.sizes is None:
        args.sizes = [2 ** power for power in range(15)]
    if args.fixed < 1 or min(args.sizes) < 1:
        parser.error("All dimensions must be positive.")

    results = []
    print("Time in microseconds (lower is better). Bandwidth in GB/s (higher is better).")
    print("Free VRAM in GiB across the whole GPU after each benchmark.")
    print("    Rows     Cols   Triton us   Torch us   Triton GB/s   Torch GB/s   After Triton   After Torch")

    for size in args.sizes:
        if args.vary == "columns":
            rows = args.fixed
            cols = size
        else:
            rows = size
            cols = args.fixed

        triton_us, free_after_triton, triton_output = run_independently("triton", rows, cols)
        torch_us, free_after_torch, torch_output = run_independently("torch", rows, cols)

        # Both GPU processes have exited. Compare their answers on the CPU.
        torch.testing.assert_close(triton_output, torch_output, rtol=1e-5, atol=1e-7)
        del triton_output, torch_output

        # Each float takes 4 bytes. Read it once and write it once.
        bytes_moved = rows * cols * 4 * 2
        triton_gbps = bytes_moved / triton_us / 1000
        torch_gbps = bytes_moved / torch_us / 1000

        print(
            f"{rows:8,} {cols:8,} {triton_us:11.3f} {torch_us:10.3f}"
            f" {triton_gbps:13.2f} {torch_gbps:12.2f}"
            f" {free_after_triton:14.3f} {free_after_torch:13.3f}"
        )
        results.append([
            rows, cols, triton_us, torch_us, triton_gbps, torch_gbps,
            free_after_triton, free_after_torch,
        ])

    # Save the same table next to this script.
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    path = Path(__file__).with_name(f"results_{args.vary}_{timestamp}Z.csv")
    with path.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow([
            "rows", "columns", "triton_us", "torch_us", "triton_GB_s", "torch_GB_s",
            "free_after_triton_GiB", "free_after_torch_GiB",
        ])
        writer.writerows(results)

    print(f"All shapes matched PyTorch. Saved {path.name}")
