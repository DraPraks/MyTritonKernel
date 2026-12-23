# compare naive and unified softmax
import torch
from triton.testing import do_bench_proton
from naive_softmax import NaiveSoftmax
from unified_softmax import UnifiedSoftmax

if __name__ == "__main__":
    n_cols = 1024
    dtype = torch.float32
    sizes = [2**i for i in range(10, 25)]
    print(f"Softmax on {torch.cuda.get_device_name()} (FP32, {n_cols:,} columns)")
    print("Time in microseconds (us)     Lower is better")
    print("Effective bandwidth in GB/s   Higher is better\n")
    print("     Rows     Elements        Naive             Unified            PyTorch")
    print("                              us    GB/s         us    GB/s         us    GB/s")
    print("-" * 78, flush=True)

    for size in sizes:
        n_rows = size // n_cols
        x = torch.randn(n_rows, n_cols, device="cuda", dtype=dtype)
        naive = NaiveSoftmax(n_rows, n_cols)
        unified = UnifiedSoftmax(n_rows, n_cols)

        def bench(fn):
            ms = 0
            for _ in range(3):
                ms += do_bench_proton(fn, return_mode="median")
            return ms / 3

        naive_ms = bench(lambda: naive.softmax(x))
        unified_ms = bench(lambda: unified.softmax(x))
        pytorch_ms = bench(lambda: torch.softmax(x, dim=1))

        bytes_moved = 2 * size * dtype.itemsize
        naive_bandwidth = bytes_moved / (naive_ms * 1e-3) / 1e9
        unified_bandwidth = bytes_moved / (unified_ms * 1e-3) / 1e9
        pytorch_bandwidth = bytes_moved / (pytorch_ms * 1e-3) / 1e9
        print(
            f"{n_rows:>9,} {size:>12,}"
            f" {naive_ms * 1000:>10,.2f} {naive_bandwidth:>7.1f}"
            f" {unified_ms * 1000:>10,.2f} {unified_bandwidth:>7.1f}"
            f" {pytorch_ms * 1000:>10,.2f} {pytorch_bandwidth:>7.1f}",
            flush=True,
        )
