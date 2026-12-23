import torch

class NaiveSoftmax:
    def __init__(self, n_rows, n_cols):
        self.n_rows = n_rows
        self.n_cols = n_cols

    def softmax(self, x: torch.Tensor):
        max_val = x.amax(dim=1, keepdim=True)
        exp_val = torch.exp(x - max_val)
        sum_val = exp_val.sum(dim=1, keepdim=True)
        return exp_val / sum_val
