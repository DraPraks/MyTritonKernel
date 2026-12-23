"""Version 2. Each warp handles a contiguous piece of the same row.

For 10 columns and 4 warps, ceil(10 / 4) gives 3 columns per warp.
Gluon needs a power of two for arange, so each warp gets 4 slots.

          slot 0   slot 1   slot 2   slot 3
warp 0       0        1        2       -
warp 1       3        4        5       -
warp 2       6        7        8       -
warp 3       9        -        -       -

Numbers are column indices. A dash means we skip that slot.
"""

import torch
import triton
from triton.experimental import gluon
import triton.experimental.gluon.language as gl


@gluon.jit
def _partitioned_softmax(
    input_ptr,
    output_ptr,
    n_cols,
    COLS_PER_WARP: gl.constexpr,
    SLOTS_PER_WARP: gl.constexpr,
    VALUES_PER_THREAD: gl.constexpr,
):
    # 1. Build the table above. Axis 0 selects a warp, axis 1 selects a slot.
    # Gluon lets us specify how the GPU distributes this table across threads.
    NUM_WARPS: gl.constexpr = gl.num_warps()
    layout: gl.constexpr = gl.BlockedLayout(
        size_per_thread=[1, VALUES_PER_THREAD],
        threads_per_warp=[1, 32],       # All 32 threads work along the slots.
        warps_per_cta=[NUM_WARPS, 1],   # CTA means thread block.
        order=[1, 0],                   # Fill adjacent slots first.
    )

    # SliceLayout removes one axis to create a 1D list of indices.
    warp_ids = gl.arange(0, NUM_WARPS, layout=gl.SliceLayout(1, layout))
    slots = gl.arange(0, SLOTS_PER_WARP, layout=gl.SliceLayout(0, layout))

    # Adding a column vector to a row vector builds the full 2D table.
    first_columns = warp_ids * COLS_PER_WARP
    columns = first_columns[:, None] + slots[None, :]
    row = gl.program_id(0)
    offsets = row * n_cols + columns

    # 2. Skip both kinds of padding. Warp 0 must leave column 3 to warp 1,
    #    and warp 3 must stop after column 9.
    inside_partition = slots[None, :] < COLS_PER_WARP
    inside_row = columns < n_cols
    valid = inside_partition & inside_row
    values = gl.load(input_ptr + offsets, mask=valid, other=float("-inf"))

    # 3. Find one maximum per warp, then one maximum for the entire row.
    warp_maxima = gl.max(values, axis=1)
    row_max = gl.max(warp_maxima, axis=0)
    weights = gl.exp(values - row_max)

    # Every warp divides by the same total so the whole row sums to 1.
    warp_sums = gl.sum(weights, axis=1)
    row_sum = gl.sum(warp_sums, axis=0)
    probabilities = weights / row_sum

    # 4. Write only the real columns.
    gl.store(output_ptr + offsets, probabilities, mask=valid)


class PartitionedUnifiedSoftmax:
    def __init__(self, n_rows, n_cols, num_warps=4):
        if num_warps not in (1, 2, 4, 8, 16, 32):
            raise ValueError("num_warps must be a power of two from 1 to 32")

        self.n_cols = n_cols
        self.num_warps = num_warps
        self.grid = (n_rows,)

        # cdiv means divide and round up. For the example above we get 3, then 4.
        self.cols_per_warp = triton.cdiv(n_cols, num_warps)
        self.slots_per_warp = triton.next_power_of_2(self.cols_per_warp)

        # Optional speed optimization. Group four neighboring values per thread
        # when rows and partitions line up and there are enough slots for 32 threads.
        self.values_per_thread = 1
        aligned = n_cols % 4 == 0 and self.cols_per_warp % 4 == 0
        if aligned and self.slots_per_warp >= 32 * 4:
            self.values_per_thread = 4

    def softmax(self, x):
        self.y = torch.empty_like(x)
        _partitioned_softmax[self.grid](
            x, self.y, self.n_cols,
            COLS_PER_WARP=self.cols_per_warp,
            SLOTS_PER_WARP=self.slots_per_warp,
            VALUES_PER_THREAD=self.values_per_thread,
            num_warps=self.num_warps,
        )
        return self.y


if __name__ == "__main__":
    from softmax_demo import show_example

    kernel = PartitionedUnifiedSoftmax(n_rows=1, n_cols=10, num_warps=4)
    print("Partitioned softmax | 1 row, 10 columns, 4 warps")
    print("10 / 4 rounds up to 3 columns per warp. A dash marks an unused slot.\n")
    for warp in range(kernel.num_warps):
        first = warp * kernel.cols_per_warp
        slots = []
        for slot in range(kernel.slots_per_warp):
            column = first + slot
            if slot < kernel.cols_per_warp and column < kernel.n_cols:
                slots.append(str(column))
            else:
                slots.append("-")
        print(f"Warp {warp}    " + "  ".join(slots))
    show_example(kernel)
