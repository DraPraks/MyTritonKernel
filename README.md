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
