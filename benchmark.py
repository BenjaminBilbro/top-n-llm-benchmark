from __future__ import annotations
import argparse
import functools
import heapq
import importlib.util
import itertools
import json
import statistics
import time
from pathlib import Path

import numpy as np
import tensorflow as tf


def gen_input(rng, pos=14, cls=11, am=28.0, aa=2.4, noise=0.015):
    """Generates synthetic sequence predictions using a Dirichlet distribution."""
    out = []
    for _ in range(pos):
        target_class = int(rng.integers(0, cls))
        alpha = np.full(cls, noise, dtype=np.float64)
        alpha[target_class] = am
        
        # Select random classes to inject uniform noise into
        pool = [i for i in range(cls) if i != target_class]
        max_choices = min(5, cls) + 1
        num_choices = int(rng.integers(2, max_choices))
        chosen_indices = rng.choice(pool, size=num_choices, replace=False)
        
        for idx in chosen_indices:
            alpha[target_class] += float(rng.uniform(0.25, aa))
            
        dirichlet_sample = rng.dirichlet(alpha).astype(np.float32)
        out.append(dirichlet_sample.reshape(1, cls))
        
    return np.stack(out)


def heap_sol(values, indices, top_n=5):
    """
    Finds the exact top-n full-sequence predictions using a priority queue.
    Avoids brute-forcing by exploring transitions in log-probability space.
    """
    v_arr = np.asarray(values, dtype=np.float64)
    i_arr = np.asarray(indices, dtype=np.int64)
    
    # Strip batch dimensions if the arrays are 3D (positions, 1, K)
    if v_arr.ndim == 3:
        v_arr = v_arr[:, 0, :]
        i_arr = i_arr[:, 0, :]
        
    # Prevent log(0) using a tiny floor value
    log_values = np.log(np.clip(v_arr, 1e-300, None))
    
    # Initial state: index 0 (highest probability) for all positions
    start_state = (0,) * v_arr.shape[0]

    def calculate_score(state):
        """Helper to calculate the sum of log probabilities for a given state tuple."""
        return float(sum(log_values[pos, rank] for pos, rank in enumerate(state)))

    # min_heap elements format: (-log_probability, state_tuple)
    # Using negative log-probability lets us use Python's min-heap as a max-heap
    initial_score = calculate_score(start_state)
    min_heap = [(-initial_score, start_state)]
    seen_states = {start_state}
    results = []

    while min_heap and len(results) < top_n:
        neg_log_prob, current_state = heapq.heappop(min_heap)
        
        # Reconstruct the string sequence prediction
        prediction_string = "".join(
            str(int(i_arr[pos, rank])) for pos, rank in enumerate(current_state)
        )
        actual_probability = float(np.exp(-neg_log_prob))
        results.append((prediction_string, actual_probability))
        
        # Explore neighbor states by incrementing the rank index at each position sequentially
        for pos in range(len(current_state)):
            if current_state[pos] + 1 >= v_arr.shape[1]:
                continue
                
            # Create next candidate state tuple
            next_state = (
                current_state[:pos] 
                + (current_state[pos] + 1,) 
                + current_state[pos + 1:]
            )
            
            if next_state not in seen_states:
                seen_states.add(next_state)
                next_score = calculate_score(next_state)
                heapq.heappush(min_heap, (-next_score, next_state))
                
    return results


def load_sol(path):
    """Dynamically loads the user's python file and retrieves the 'solution' function."""
    spec = importlib.util.spec_from_file_location("sub", Path(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    
    if not hasattr(mod, "solution"):
        raise AttributeError("Submission must define solution(values, indices, top_n=5)")
        
    return mod.solution


def canon(predictions):
    """Normalizes prediction lists for exact match comparisons."""
    return [(str(pred_str), round(float(conf), 12)) for pred_str, conf in predictions]


def summarize_times(times):
    """Computes basic performance and benchmarking metrics for tracking runs."""
    return {
        "total": float(sum(times)),
        "mean": float(statistics.mean(times)),
        "median": float(statistics.median(times)),
        "min": float(min(times)),
        "max": float(max(times))
    }


def run(path, cases=200, seed=123, pos=14, cls=11, K=5, top_n=5, sample=False):
    """Runs verification tests against the reference heap solution."""
    user_solution = load_sol(path) if path is not None else None
    rng = np.random.default_rng(seed)
    
    user_times = []
    heap_times = []
    mismatches = []
    
    for n in range(cases):
        inputs = gen_input(rng, pos, cls)
        top_k_tensor = tf.nn.top_k(tf.convert_to_tensor(inputs), k=K, sorted=True)
        vals = top_k_tensor.values.numpy()
        inds = top_k_tensor.indices.numpy()
        
        if sample:
            samples_dir = Path('samples')
            samples_dir.mkdir(exist_ok=True)
            
            np.save(samples_dir / 'sample_confidences.npy', vals)
            np.save(samples_dir / 'sample_indices.npy', inds)
            
            ground_truth = heap_sol(vals, inds, top_n)
            with open(samples_dir / 'sample_solution.json', 'w') as f:
                json.dump(ground_truth, f, indent=2)
                
            print('Wrote sample input and output to ./samples directory.')
            return {}

        # Benchmark Ground Truth Reference Solution
        start_time = time.perf_counter()
        heap_res = heap_sol(vals, inds, top_n)
        heap_times.append(time.perf_counter() - start_time)
        
        # Benchmark User Solution
        start_time = time.perf_counter()
        user_res = user_solution(vals, inds, top_n)
        user_times.append(time.perf_counter() - start_time)
        
        # Integrity verification
        if canon(heap_res) != canon(user_res): 
            mismatches.append({
                "case": n, 
                "vals": vals.tolist(), 
                "inds": inds.tolist(), 
                "heap": heap_res, 
                "user": user_res
            })
            
    return {
        "cases": cases, 
        "mismatches": mismatches, 
        "heap-t": summarize_times(heap_times), 
        "user-t": summarize_times(user_times)
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("submission", nargs='?')
    parser.add_argument("--cases", type=int, default=200)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--sample", action='store_true')

    args = parser.parse_args()

    # Enforce clear execution modes
    if not args.sample and args.submission is None:
        parser.error("the following arguments are required: submission (unless --sample is specified)")
        
    if args.sample and args.submission:
        parser.error("Both `--sample` and submission were supplied, choose one or the other.")

    output_results = run(args.submission, args.cases, args.seed, sample=args.sample)
    
    # Process reporting output
    if output_results and len(output_results.get('mismatches', [])) != 0:
        failed_cases = output_results['mismatches']
        print(f"Failed {len(failed_cases)} test cases!")
        
        first_fail = failed_cases[0]
        print(f"\n--- First Failed Case Details (Case #{first_fail['case']}) ---")
        print(f"Values shape: {np.array(first_fail['vals']).shape}")
        print(f"Expected (Ground Truth): {first_fail['heap']}")
        print(f"Got (User):              {first_fail['user']}")
    elif output_results and len(output_results.get('mismatches', [])) == 0:
        print('All tests pass.')


if __name__ == "__main__":
    main()
