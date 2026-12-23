"""Keep the original demo and imports working for the other comparisons."""

import torch
import triton

from ex_mytriton_pytorch.compare_mytriton_torch import _unified_softmax


class UnifiedSoftmax:
    def __init__(self, n_rows, n_cols, num_warps=4):
        self.n_rows = n_rows
        self.n_cols = n_cols
        self.num_warps = num_warps
        self.grid = (n_rows,)  # One program per row.

        # tl.arange needs a power of two. A 10-column row gets 16 slots.
        self.block_size = triton.next_power_of_2(n_cols)

    def softmax(self, x):
        self.y = torch.empty_like(x)
        _unified_softmax[self.grid](
            x, self.y, self.n_cols,
            BLOCK_SIZE=self.block_size,
            num_warps=self.num_warps,
        )
        return self.y


if __name__ == "__main__":
    from softmax_demo import show_example

    kernel = UnifiedSoftmax(n_rows=1, n_cols=10, num_warps=4)
    print("Original softmax | 1 row, 10 columns, 4 warps")
    print("Triton decides how to distribute the row across the warps.")
    print(f"The block has {kernel.block_size} slots. We ignore the last {kernel.block_size - 10}.")
    show_example(kernel)
