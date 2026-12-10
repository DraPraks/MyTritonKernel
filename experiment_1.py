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

    cases = [
    (4096, 256, 4),
    (4096, 1024, 4),
    (2**24, 256, 4),
    (2**24, 1024, 4),
    ]


    fn = lambda: vector_add(
        torch.rand(4096, device="cuda", dtype=torch.float32), 
        torch.rand(4096, device="cuda", dtype=torch.float32), 
        torch.empty(4096, device="cuda", dtype=torch.float32), 
        256, 4
        )

    event_ms = do_bench(fn, return_mode="median")
    proton_ms = do_bench_proton(fn, return_mode="median")
    print(f"Event: {event_ms:.6f} ms, Proton: {proton_ms:.6f} ms")

    for numel, block_size, num_warps in cases: 
        a = torch.rand(numel, device="cuda", dtype=torch.float32)
        b = torch.rand(numel, device="cuda", dtype=torch.float32)
        c = torch.empty_like(a)
        ms = do_bench_proton(
            lambda: vector_add(a, b, c, block_size, num_warps),
            return_mode="median"
        )
        bytes_moved = 3 * numel * 4
        bandwidth = bytes_moved / (ms * 1e-3) / 1e9
        print(f"numel: {numel}, block_size: {block_size}, num_warps: {num_warps}, time: {ms:.6f} ms, bandwidth: {bandwidth:.2f} GB/s")
    # result = vector_add(a, b)
    # expected = a + b

    # print("Triton:", result)
    # print("PyTorch:", expected)

    # torch.testing.assert_close(result, expected)
    # print("Correctness test passed!")

