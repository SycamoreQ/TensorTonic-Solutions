import torch
import triton
import triton.language as tl


@triton.jit
def transpose_kernel(
    a_ptr, out_ptr,
    M, N,
    stride_am, stride_an,
    stride_om, stride_on,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
):

    row = tl.program_id(0)
    col = tl.program_id(1)

    row_off = row * BLOCK_M + tl.arange(0, BLOCK_M)
    col_off = col * BLOCK_N + tl.arange(0, BLOCK_N)

    a_ptrs = a_ptr + row_off[:, None] * stride_am + col_off[None, :] * stride_an

    a_mask = (row_off[:, None] < M) & (col_off[None, :] < N)
    tile = tl.load(a_ptrs, mask=a_mask)

    tile_t = tl.trans(tile)

    out_row_off = col * BLOCK_N + tl.arange(0, BLOCK_N)
    out_col_off = row * BLOCK_M + tl.arange(0, BLOCK_M)
    out_ptrs = out_ptr + out_row_off[:, None] * stride_om + out_col_off[None, :] * stride_on
    out_mask = (out_row_off[:, None] < N) & (out_col_off[None, :] < M)
    tl.store(out_ptrs, tile_t, mask=out_mask)

    
    
    
    

    

    
    

def solve(A: torch.Tensor, out: torch.Tensor) -> None:
    """Launch transpose_kernel: out[j, i] = A[i, j]."""
    M, N = A.shape
    BLOCK_M = 32
    BLOCK_N = 32
    grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
    transpose_kernel[grid](
        A, out,
        M, N,
        A.stride(0), A.stride(1),
        out.stride(0), out.stride(1),
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
    )