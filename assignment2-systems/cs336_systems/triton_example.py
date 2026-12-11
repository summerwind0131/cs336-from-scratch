import torch 

import triton
import triton.language as tl
from triton.runtime import driver

DEVICE=triton.runtime.driver.active.get_active_torch_device()

@triton.jit
def add_kernel(x_ptr,y_ptr,output_ptr,
               n_elements,
               BLOCK_SIZE:tl.constexpr, #Number of elements each program should process
               ):
    pid=tl.program_id(axis=0)
    block_start=pid*BLOCK_SIZE
    offsets=block_start+tl.arange(0,BLOCK_SIZE)

    # guard memory operations against out of bounds accesses
    mask=offsets<n_elements

    # load x,y from DRAM
    x=tl.load(x_ptr+offsets,mask=mask)
    y=tl.load(y_ptr+offsets,mask=mask)
    output=x+y

    tl.store(output_ptr+offsets,output,mask=mask)

def add(x:torch.Tensor,y:torch.Tensor):
    output=torch.empty_like(x)
    assert x.device==DEVICE and y.device==DEVICE and output.device==DEVICE
    n_elements=output.numel()

    grid=lambda meta:(triton.cdiv(n_elements,meta['BLOCK_SIZE']),)

    add_kernel[grid](x,y,output,n_elements,BLOCK_SIZE=1024)

    return output

@triton.jit
def softmax_kernel(output_ptr,input_ptr,
                   input_row_stride,output_row_stride,
                   n_rows,n_cols,BLOCK_SIZE: tl.constexpr,
                   num_stages:tl.constexpr):
    row_start=tl.program_id(0)
    row_step=tl.num_programs(0)
    for row_idx in tl.range(row_start,n_rows,row_step,num_stages=num_stages):
        row_start_ptr=input_ptr+row_idx*input_row_stride
torch.manual_seed(0)
size = 98432
x = torch.rand(size, device=DEVICE)
y = torch.rand(size, device=DEVICE)
output_torch = x + y
output_triton = add(x, y)
print(output_torch)
print(output_triton)
print(f'The maximum difference between torch and triton is '
      f'{torch.max(torch.abs(output_torch - output_triton))}')



@triton.testing.perf_report(
    triton.testing.Benchmark(
        x_names=['size'],  # Argument names to use as an x-axis for the plot.
        x_vals=[2**i for i in range(12, 28, 1)],  # Different possible values for `x_name`.
        x_log=True,  # x axis is logarithmic.
        line_arg='provider',  # Argument name whose value corresponds to a different line in the plot.
        line_vals=['triton', 'torch'],  # Possible values for `line_arg`.
        line_names=['Triton', 'Torch'],  # Label name for the lines.
        styles=[('blue', '-'), ('green', '-')],  # Line styles.
        ylabel='GB/s',  # Label name for the y-axis.
        plot_name='vector-add-performance',  # Name for the plot. Used also as a file name for saving the plot.
        args={},  # Values for function arguments not in `x_names` and `y_name`.
    ))
def benchmark(size, provider):
    x = torch.rand(size, device=DEVICE, dtype=torch.float32)
    y = torch.rand(size, device=DEVICE, dtype=torch.float32)
    quantiles = [0.5, 0.2, 0.8]
    if provider == 'torch':
        ms, min_ms, max_ms = triton.testing.do_bench(lambda: x + y, quantiles=quantiles)
    if provider == 'triton':
        ms, min_ms, max_ms = triton.testing.do_bench(lambda: add(x, y), quantiles=quantiles)
    gbps = lambda ms: 3 * x.numel() * x.element_size() * 1e-9 / (ms * 1e-3)
    return gbps(ms), gbps(max_ms), gbps(min_ms)


benchmark.run(print_data=True, show_plots=True)