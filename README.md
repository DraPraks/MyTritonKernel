# GPU Kernel Optimization

## Setup (WSL)

Create the virtual environment on the Linux filesystem, then install PyTorch from the repo directory. Triton is installed with PyTorch.

```bash
sudo apt update
sudo apt install python3-venv
python3 -m venv ~/venvs/gpu
source ~/venvs/gpu/bin/activate
cd /mnt/c/Users/prako/Documents/GitHub/GPUKernelOptimization
pip install torch
```

In a new terminal, activate the same environment before running code:

```bash
source ~/venvs/gpu/bin/activate
```

## Experiment — Triton vs PyTorch softmax

From the repository root in WSL, activate the environment above and run

```bash
export TRITON_DEFAULT_FP_FUSION=1
python ex_mytriton_pytorch/compare_mytriton_torch.py --vary rows
python ex_mytriton_pytorch/compare_mytriton_torch.py --vary columns
```

The first test varies rows with 1,024 columns. The second varies columns
with 1,024 rows. Both double the varying dimension from 1 to 16,384.

Use `--fixed` for the dimension that stays constant and `--sizes` for the
values to test. For example, to test three widths with 128 rows, run

```bash
python ex_mytriton_pytorch/compare_mytriton_torch.py --vary columns --fixed 128 --sizes 1023 1024 1025
```

Each test checks the answers, prints the median Proton time and effective
bandwidth, and saves the table as a new CSV beside the script.

## Compare unified softmax kernels

Run `python unified_softmax.py` and `python partitioned_unified_softmax.py`
to see the same ten inputs turned into probabilities. The partitioned
example also shows which columns each warp handles.

Both comparison scripts print tables by default. Run
`python compare_naive_unified.py` to include PyTorch and effective bandwidth.
Use `python compare_unified.py --csv > results.csv` to save raw timings.
The table labels differences below 1% as "Within 1%" for readability.
This is a display threshold, not a statistical test.

With the WSL environment active, run the original 1,024-column size sweep
or reproduce the RTX 5060 Laptop GPU sweep in `unified_results.csv`.

```bash
python compare_unified.py
python compare_unified.py --rows 128 4096 16384 --cols 1024 1025 4096 --warps 2 4 8
```

Both kernels use one block per contiguous FP32 row. The original lets
Triton choose the layout. The partitioned version uses Triton Gluon
(tested with Triton 3.9.0) to assign warp `w` columns starting at
`w * ceil(cols / warps)`. It masks padding and combines warp maxima and
sums across the block so the entire row shares one normalization.

Each configuration checks both outputs against PyTorch before timing.
Times are GPU kernel durations in microseconds, reported as the median
of three Proton medians by default. Use `--rounds` to change this.
Speedup is current time divided by partitioned time. Values above 1
favor partitioning.
