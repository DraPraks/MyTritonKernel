"""Benchmark FP32 row softmax. Speedup above 1 favors partitioning."""

import argparse
import csv
import statistics
import sys

import torch
from triton.testing import do_bench_proton

from unified_softmax import UnifiedSoftmax
from partitioned_unified_softmax import PartitionedUnifiedSoftmax


def measure_microseconds(kernel, x):
    # Give Proton a function it can run repeatedly on the same input.
    def run_once():
        return kernel.softmax(x)

    milliseconds = do_bench_proton(run_once, return_mode="median")
    return milliseconds * 1000


def compare(rows, cols, warps, rounds):
    x = torch.randn(rows, cols, device="cuda", dtype=torch.float32)
    original = UnifiedSoftmax(rows, cols, warps)
    partitioned = PartitionedUnifiedSoftmax(rows, cols, warps)

    # Check the answers before measuring speed. dim=1 means across columns.
    expected = torch.softmax(x, dim=1)
    torch.testing.assert_close(original.softmax(x), expected, rtol=1e-5, atol=1e-7)
    torch.testing.assert_close(partitioned.softmax(x), expected, rtol=1e-5, atol=1e-7)

    # Alternate which kernel runs first to keep the comparison fair.
    original_times = []
    partitioned_times = []
    for trial in range(rounds):
        if trial % 2 == 0:
            original_times.append(measure_microseconds(original, x))
            partitioned_times.append(measure_microseconds(partitioned, x))
        else:
            partitioned_times.append(measure_microseconds(partitioned, x))
            original_times.append(measure_microseconds(original, x))

    original_us = statistics.median(original_times)
    partitioned_us = statistics.median(partitioned_times)
    speedup = original_us / partitioned_us

    return (
        rows, cols, warps,
        round(original_us, 4),
        round(partitioned_us, 4),
        round(speedup, 4),
    )


def print_result(result):
    rows, cols, warps, original, partitioned, speedup = result
    # Compare the time saved against the slower kernel's time.
    difference = abs(original - partitioned) / max(original, partitioned)
    if difference < 0.01:
        summary = "Within 1%"
    elif partitioned < original:
        summary = f"Partitioned by {difference:.1%}"
    else:
        summary = f"Original by {difference:.1%}"

    print(
        f"{rows:>8,} {cols:>8,} {warps:>6} {original:>11,.3f} {partitioned:>12,.3f}"
        f" {speedup:>7.3f}x  {summary}",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", nargs="+", type=int, default=[2**i for i in range(15)])
    parser.add_argument("--cols", nargs="+", type=int, default=[1024])
    parser.add_argument("--warps", nargs="+", type=int, default=[4])
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--csv", action="store_true", help="Print raw CSV for spreadsheets")
    args = parser.parse_args()
    if min(*args.rows, *args.cols, args.rounds) < 1:
        parser.error("rows, cols and rounds must be positive")
    torch.manual_seed(42)
    if args.csv:
        writer = csv.writer(sys.stdout, lineterminator="\n")
        writer.writerow(["rows", "cols", "warps", "current_us", "partitioned_us", "speedup"])
    else:
        print(f"Unified softmax on {torch.cuda.get_device_name()} (FP32)")
        print(f"Median GPU time in microseconds (us). Lower is better. Rounds per test = {args.rounds}")
        print("Speedup = original time / partitioned time. Above 1x favors partitioning.\n")
        print("    Rows     Cols  Warps    Original  Partitioned  Speedup  Less time")
        print("-" * 79, flush=True)

    completed = 0
    for cols in args.cols:
        for rows in args.rows:
            for warps in args.warps:
                result = compare(rows, cols, warps, args.rounds)
                if args.csv:
                    writer.writerow(result)
                    sys.stdout.flush()
                else:
                    print_result(result)
                completed += 1

    if not args.csv:
        print(f"\nBoth kernels matched PyTorch in {completed} of {completed} tests.")
