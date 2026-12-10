# find GPU memory bandwidth limit
import torch
import triton
import triton.language as tl
from triton.testing import do_bench_proton, do_bench

@triton.jit
def vector_add_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    n,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offsets = pid * BLOCK + tl.arange(0, BLOCK)
    # bool mask prevent out of bounds access
    valid = offsets < n
    a = tl.load(a_ptr + offsets, mask=valid, other=0)
    b = tl.load(b_ptr + offsets, mask=valid, other=0)

    c = a + b

    tl.store(c_ptr + offsets, c, mask=valid)

def vector_add(a, b, c, block_size=4, num_warps=4):

    n = a.numel()

    grid = (triton.cdiv(n, block_size),)

    vector_add_kernel[grid](
        a, b, c, n,
        BLOCK=block_size,
        num_warps=num_warps
    )

    return c


if __name__ == "__main__":
    # a = torch.arange(1, 1000000, device="cuda", dtype=torch.float32)
    # b = a * 10

    block_size = 1024
    num_warps = 4
    dtype = torch.float32

    sizes = [2**i for i in range(10, 25)]

    for size in sizes: 
        a = torch.randn(size, device="cuda", dtype=dtype)
        b = torch.randn(size, device="cuda", dtype=dtype)
        c = torch.zeros(size, device="cuda", dtype=dtype)
        # repeated 3 times to reduce variability
        ms = 0
        for i in range(3):
            ms += do_bench_proton(
                lambda: vector_add(a, b, c, block_size, num_warps),
                return_mode="median"
            )
        ms /= 3

        bytes_moved = 3 * size * dtype.itemsize
        bandwidth = bytes_moved / (ms * 1e-3) / 1e9
        print(f"Size: {size}, Time: {ms:.6f} ms, Bandwidth: {bandwidth:.2f} GB/s")