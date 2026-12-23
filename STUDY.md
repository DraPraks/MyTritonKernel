# Softmax implementation lab

Keep softmax.py as the control. Work in your own module. Put any timing loop behind an import guard so a correctness check never launches a benchmark.

## 1. Can two numbers summarize a partition?

Write `merge(ma, da, mb, db) -> (m, d)` in merge.py using Python floats. Each input pair contains the partition maximum and the sum of exponentials shifted by that maximum. Return the same summary for the union. You only get the four scalars. Assume nonempty partitions and finite inputs.

Before running, invent a case where adding the two denominators works and another where it fails. Write down both expected outputs. Keep your first failing example as a regression test.

```bash
python check_softmax.py merge merge:merge
```

Done when you can explain why changing the order of partitions should preserve the answer within rounding error, and your function passes both merge orders and tree shapes.

## 2. Can you make the failure visible on a GPU?

Check the existing implementation first. Then write your own Triton version using the merge operation. Use a callable that takes a contiguous 2D FP32 tensor and returns a new tensor of row probabilities. Keep the input unchanged.

```bash
python check_softmax.py rows softmax:softmax
python check_softmax.py rows compare_unified:online
```

Replace the second target with your actual module and callable. For a CPU logic check with PyTorch and Triton installed, run `TRITON_INTERPRET=1 python check_softmax.py rows softmax:softmax --device cpu`. This cannot establish GPU performance or synchronization correctness.

Before running, predict what could go wrong at width 1,025 if two masked positions merge. Add a sixth input row that catches a bug the existing cases miss. Demonstrate that your test fails on a deliberately broken copy and passes after you revert the bug.

## 3. Which dependency did you remove, and what did it cost?

Write a prediction before measuring. Compare the two kernels at four warps with identical contiguous FP32 inputs, preallocated outputs and the same timing method. Warm up, alternate order, and retain raw trials. Check correctness at every shape.

- Hold width at 1,024 and vary rows. Does the crossover repeat?
- Hold the element count at 2²⁰ and vary width from 256 to 4,096 in powers of two. Record registers per thread for each compiled variant. What else changed with width?

Record one surprising result, one competing explanation, and one measurement that would distinguish them. Timing alone cannot identify a cache miss or count barriers.
