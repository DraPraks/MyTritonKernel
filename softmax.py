import torch
import triton
import triton.language as tl

@triton.jit
def softmax_kernel(
    x_ptr,
    y_ptr,
    n_cols, 
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    valid = cols < n_cols

    output_ptr = y_ptr + pid * n_cols + cols

    # input pointer
    input_ptr = x_ptr + pid * n_cols # single pointer
    row_pointers = input_ptr + cols # broadcasted

    col_values = tl.load(row_pointers, mask=valid, other=float("-inf"))
    max_val = tl.max(col_values, axis=0)
    exp_val = tl.exp(col_values - max_val) # numerator
    sum_val = tl.sum(exp_val, axis=0) # denominator

    softmax_val = exp_val / sum_val
    
    tl.store(output_ptr, softmax_val, mask=valid)

def softmax(x):
    n_rows, n_cols = x.shape
    block_size = triton.next_power_of_2(n_cols)

    grid = (n_rows,)

    # how to define y?
    y = torch.empty_like(x)

    softmax_kernel[grid](
        x, y, n_cols,
        BLOCK_SIZE=block_size
    )

    return y

if __name__ == "__main__":
    n_rows = 128
    n_cols = 1000
    x = torch.randn(n_rows, n_cols, device="cuda", dtype=torch.float32)
    triton_softmax = softmax(x)
    actual_softmax = torch.softmax(x, dim=1)
    print(triton_softmax)
    print(actual_softmax)
    torch.testing.assert_close(triton_softmax, actual_softmax)