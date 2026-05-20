# tensor_bench

A benchmark suite for testing LLM-generated solutions to a sequence probability optimization problem. LLMs are given `task.md` and asked to write a `solution.py` — the grader evaluates correctness and performance against a reference implementation.

## Repo Structure

```
tensor_bench/
├── benchmark.py       # Runs the full benchmark across multiple LLM solutions
├── task.md            # The problem description given to LLMs
├── solution.py        # Your current candidate solution
├── pyproject.toml
└── uv.lock
```

> **`grader` is not committed** — it's a ~500MB PyInstaller binary. Build it locally (see below).

## Setup

```bash
uv sync
```

## Building the Grader

The grader is compiled into a self-contained binary so the source (and reference solution) stays opaque.

```bash
uv run pyinstaller --onefile --name grader benchmark.py
cp dist/grader ./grader
```

You only need to rebuild if `benchmark.py` changes.

## Usage

**Generate a sample input/output pair to develop against:**
```bash
./grader --sample
# writes samples/ with .npy inputs and expected JSON output
```

**Test a solution:**
```bash
./grader solution.py
```

**Options:**
```bash
./grader solution.py --cases 200 --seed 123
```

## Writing a Solution

See `task.md` for the full problem description. Your file must define a top-level `solution` function:

```python
import numpy as np

def solution(values: np.ndarray, indices: np.ndarray, top_n: int = 5) -> list[tuple[str, float]]:
    ...
```
