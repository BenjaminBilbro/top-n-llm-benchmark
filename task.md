# Task: Top-N Sequence Prediction by Combined Probability

## Problem Summary

You are given per-position probability distributions (already filtered to the top-K candidates per position). Your job is to find the **top-N highest-probability full sequences** without brute-forcing every possible combination.

## Function Signature

```python
def solution(values: np.ndarray, indices: np.ndarray, top_n: int = 5) -> list[tuple[str, float]]:
```

## Environment

You are working within the `tensor_bench` dir with a uv venv pre-installed. If your solution requires tensorflow or numpy, they are already pre-installed into this venv. Run any python code with `uv run python mycode.py`. If you need to install more python modules use `uv add module`.

### Inputs

- **values**: Array of shape `(positions, K)` or `(positions, 1, K)` — the top-K probabilities at each position, sorted descending (i.e. `values[p][0]` is always the highest probability at position `p`).
- **indices**: Array of the same shape — the class ID corresponding to each probability. `indices[p][r]` is the class for `values[p][r]`.
- **top_n**: How many top sequences to return.

### Interpretation

- A **sequence** is formed by picking exactly one candidate per position.
- The **confidence of a sequence** is the product of the chosen probabilities across all positions.
- `values[p][r]` is the probability of picking rank-`r` at position `p`; `indices[p][r]` is its class label.
- The output sequence string is built by concatenating the class IDs (as plain integers) in position order.

## Worked Example

```python
values = np.array([
    [0.9, 0.1],
    [0.8, 0.2],
    [0.7, 0.3]
])

indices = np.array([
    [4, 7],
    [2, 9],
    [5, 1]
])

top_n = 3
```

- Position 0: class 4 @ 0.9, class 7 @ 0.1
- Position 1: class 2 @ 0.8, class 9 @ 0.2
- Position 2: class 5 @ 0.7, class 1 @ 0.3

All 2³ = 8 possible sequences (exhaustive only because K=2, positions=3 is tiny here):

| Sequence | Confidence |
|----------|------------|
| "425"    | 0.9 × 0.8 × 0.7 = **0.504** |
| "421"    | 0.9 × 0.8 × 0.3 = 0.216 |
| "495"    | 0.9 × 0.2 × 0.7 = 0.126 |
| "491"    | 0.9 × 0.2 × 0.3 = 0.054 |
| "725"    | 0.1 × 0.8 × 0.7 = 0.056 |
| "721"    | 0.1 × 0.8 × 0.3 = 0.024 |
| "795"    | 0.1 × 0.2 × 0.7 = 0.014 |
| "791"    | 0.1 × 0.2 × 0.3 = 0.006 |

Expected return value:
```python
[
    ("425", 0.504),
    ("421", 0.216),
    ("495", 0.126)
]
```

## Output Format

Return a **list of `(str, float)` tuples**, ordered by descending confidence:

```python
[
    ("305108874", 0.8368366307903411),
    ("305108871", 0.7201234567890123),
    ...
]
```

- The string is the concatenation of integer class IDs, one per position.
- The float is a plain Python `float` (not numpy float).
- Exactly `top_n` entries (assuming enough candidates exist).

## Requirements

1. **Handle both array shapes**: `(positions, K)` and `(positions, 1, K)` — squeeze the middle dimension if present before processing.
2. **Exact results** — not approximate. The grader does an exact match on rounded values.
3. **Do not hardcode** anything from the sample inputs.
4. **Must be efficient** — realistic inputs have ~14 positions and K=5, meaning brute force over K^positions ≈ 5^14 ≈ 6 billion combinations is completely infeasible. You need a smarter approach.
5. Confidence values must be plain Python `float`, not `np.float32`/`np.float64`.

## Testing Your Solution

The grader script is provided as a binary. Use it like so:

**Generate a sample input/output pair to develop against:**
```bash
./grader --sample
```

This writes three files into `./samples/`:
- `sample_confidences.npy` — the `values` array your function receives
- `sample_indices.npy` — the `indices` array your function receives
- `sample_solution.json` — the expected output your function should return

**Load and inspect the sample in Python:**
```python
import numpy as np, json

values  = np.load('samples/sample_confidences.npy')
indices = np.load('samples/sample_indices.npy')

with open('samples/sample_solution.json') as f:
    expected = json.load(f)

print("values shape:", values.shape)   # e.g. (14, 5)
print("indices shape:", indices.shape) # e.g. (14, 5)
print("expected[:3]:", expected[:3])
```

**Run the grader against your submission file** (must define `solution`):
```bash
./grader solution.py
```

The grader runs 200 randomly generated test cases and reports mismatches and timing. A passing run looks like:
```
{"cases": 200, "mismatches": [], "heap-t": {...}, "user-t": {...}}
```

If you fail cases, the first failing case is printed with the expected and actual outputs so you can debug.

You can also include the `--seed` command line flag with `grader` to change the random seed. By default it is `123`.

## Solution File Template

Your submission must be a `.py` file that defines a top-level `solution` function:

```python
import numpy as np

def solution(values: np.ndarray, indices: np.ndarray, top_n: int = 5) -> list[tuple[str, float]]:
    # squeeze middle dim if present: (pos, 1, K) -> (pos, K)
    # your implementation here
    ...

When you have verified that your solution works please use the `telegram_send` tool to notify the test proctor, who will review your code.