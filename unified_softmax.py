"""Version 1. One Triton program handles one contiguous row."""

import torch
import triton
import triton.language as tl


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
