"""A shared example for running either unified softmax file directly."""

import torch


def show_example(kernel):
    x = torch.tensor([[1, 2, 3, 1, 0, 2, 4, 1, 2, 3]], device="cuda", dtype=torch.float32)
    probabilities = kernel.softmax(x)
    torch.testing.assert_close(probabilities, torch.softmax(x, dim=1))

    print("\n   Column     Input     Probability")
    print("-" * 35)
    for column, probability in enumerate(probabilities[0].tolist()):
        value = x[0, column].item()
        print(f"{column:>9} {value:>9.0f} {probability:>15.2%}")

    print(f"\nTotal probability across the row = {probabilities.sum().item():.2%}")
    print("All 10 probabilities match PyTorch within tolerance.")
