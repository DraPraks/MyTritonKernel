"""Black-box checks for a scalar summary merge or a row softmax callable."""
import argparse
import importlib
import math
import random


def summary(values):
    """Independent reference from the original elements, never from two summaries."""
    m = max(values)
    return m, math.fsum(math.exp(x - m) for x in values)


def check_merge(merge):
    rng = random.Random(42)
    cases = [
        [[0], [0]],
        [[-2, 1], [3, 3]],
        [[1000], [-1000, -999]],
        [[-8, -7], [-4], [-8, -5, -1], [-1]],
    ]
    cases += [[[rng.uniform(-20, 20) for _ in range(rng.randint(1, 8))]
               for _ in range(4)] for _ in range(32)]
    count = 0
    for parts in cases:
        expected = summary(sum(parts, []))
        for order in (parts, parts[::-1]):
            pairs = list(map(summary, order))
            for tree in ("left", "balanced"):
                if tree == "left":
                    result = pairs[0]
                    for pair in pairs[1:]:
                        result = merge(*result, *pair)
                else:
                    level = pairs
                    while len(level) > 1:
                        level = [merge(*a, *b) for a, b in zip(level[::2], level[1::2])]
                    result = level[0]
                m, d = result
                if m != expected[0] or not math.isclose(d, expected[1], rel_tol=1e-9):
                    raise AssertionError(f"{tree} merge failed for {order}\n"
                                         f"expected {expected}, got {(m, d)}")
                count += 1
    print(f"PASS: {count} scalar merge checks")


def check_rows(fn, device):
    import torch
    if device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable. See STUDY.md for interpreter mode.")
    torch.manual_seed(42)
    count = 0
    for n in (1, 31, 32, 33, 255, 256, 257, 1000, 1024, 1025, 4096):
        x = torch.randn(5, n, dtype=torch.float32, device=device)
        x[1].fill_(-1000)
        x[2].mul_(100).add_(1000)
        x[3, -1] = 80
        x[4] = x[0] + 10
        original = x.clone()
        expected = torch.softmax(x.double(), dim=1).float()
        actual = fn(x)
        try:
            torch.testing.assert_close(x, original, rtol=0, atol=0)
            torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-6)
            torch.testing.assert_close(actual.sum(1), torch.ones_like(x[:, 0]),
                                       rtol=0, atol=1e-5)
        except AssertionError as error:
            raise AssertionError(f"Failed at width {n}: {error}") from error
        count += len(x)
    print(f"PASS: {count} rows across 11 widths on {device}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["merge", "rows"])
    p.add_argument("target", help="module:function")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    args = p.parse_args()
    module, sep, name = args.target.partition(":")
    if not (module and sep and name):
        p.error("Use module:function, for example softmax:softmax")
    fn = importlib.import_module(module)
    for attr in name.split("."):
        fn = getattr(fn, attr)
    if args.mode == "merge":
        check_merge(fn)
    else:
        check_rows(fn, args.device)
