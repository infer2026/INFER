#!/usr/bin/env python
"""
Optimization Benchmark for DatasetBasedAttributes

This script compares the performance of the original and optimized versions
of the getDatasetBasedFeatures method in the DatasetBasedAttributes class.

Usage:
    python OptimizationBenchmark.py [options]               # Benchmark mode
    python OptimizationBenchmark.py --validate [options]    # Validation mode

Benchmark Options:
    --datasets LIST       List of dataset filenames to benchmark
    --base-folder PATH    Base folder containing the datasets
    --iterations NUM      Number of iterations for benchmarking (default: 3)
    --output FILE         Output file to save benchmark results (CSV format)

Validation Options:
    --validate            Run validation mode to compare output correctness
    --datasets LIST       List of dataset filenames to validate
    --base-folder PATH    Base folder containing the datasets
    --tolerance FLOAT     Tolerance for floating-point comparison (default: 1e-6)
    --output FILE         Output file to save validation results (CSV format)
"""

import time
import pandas as pd
import numpy as np
import sys
import os
from tabulate import tabulate
import argparse

# Add the project root directory to the Python path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from Utils.Loader import Loader
from Evaluation.DatasetBasedAttributes import DatasetBasedAttributes
# from Evaluation.DatasetBasedAttributes_optimized import DatasetBasedAttributes as DatasetBasedAttributes_optimized
from Evaluation.DatasetBasedAttributes_numba import DatasetBasedAttributes as DatasetBasedAttributes_numba
from Properties import Properties

def benchmark_function(func, run_once_before: bool, iterations=3, *args, **kwargs):
    """
    Benchmark a function by running it multiple times and measuring execution time.
    
    Args:
        func: The function to benchmark
        iterations: Number of iterations to run
        *args, **kwargs: Arguments to pass to the function
        
    Returns:
        dict: Dictionary with execution times (min, max, avg, std)
    """
    execution_times = []

    if run_once_before:
        result = func(*args, **kwargs)

    for i in range(iterations):
        start_time = time.time()
        result = func(*args, **kwargs)
        end_time = time.time()
        execution_time = end_time - start_time
        execution_times.append(execution_time)
        print(f"Iteration {i+1}/{iterations}: {execution_time:.4f} seconds")
    
    execution_times = np.array(execution_times)
    return {
        'min': execution_times.min(),
        'max': execution_times.max(),
        'avg': execution_times.mean(),
        'std': execution_times.std(),
        'result': result
    }

def compare_implementations(dataset_path, iterations=3):
    """
    Compare the original and optimized implementations of getDatasetBasedFeatures.
    
    Args:
        dataset_path: Path to the dataset file
        iterations: Number of iterations to run
        
    Returns:
        dict: Comparison results
    """
    print(f"\nComparing implementations on {dataset_path}")
    print("-" * 80)
    
    # Load the dataset
    loader = Loader()
    random_seed = 42
    dataset = loader.readArff(dataset_path, random_seed, None, None, 0.66)

    # Benchmark optimized implementation
    print("\nOptimized Implementation:")
    dba_numba = DatasetBasedAttributes_numba()
    optimized_results = benchmark_function(
        dba_numba.getDatasetBasedFeatures,
        True,
        iterations,
        dataset,
        Properties.classifier
    )

    # Benchmark original implementation
    print("\nOriginal Implementation:")
    dba_original = DatasetBasedAttributes()
    original_results = benchmark_function(
        dba_original.getDatasetBasedFeatures,
        False,
        iterations, 
        dataset, 
        Properties.classifier
    )
    
    # Calculate improvement
    speedup = original_results['avg'] / optimized_results['avg']
    
    # Print comparison
    print("\nComparison Results:")
    print("-" * 80)
    table_data = [
        ["Implementation", "Min Time (s)", "Max Time (s)", "Avg Time (s)", "Std Dev (s)"],
        ["Original", f"{original_results['min']:.4f}", f"{original_results['max']:.4f}", 
         f"{original_results['avg']:.4f}", f"{original_results['std']:.4f}"],
        ["Optimized", f"{optimized_results['min']:.4f}", f"{optimized_results['max']:.4f}", 
         f"{optimized_results['avg']:.4f}", f"{optimized_results['std']:.4f}"],
        ["Speedup", f"{original_results['min']/optimized_results['min']:.2f}x", 
         f"{original_results['max']/optimized_results['max']:.2f}x", 
         f"{speedup:.2f}x", ""]
    ]
    print(tabulate(table_data, headers="firstrow", tablefmt="grid"))
    
    return {
        'dataset': os.path.basename(dataset_path),
        'original': original_results,
        'optimized': optimized_results,
        'speedup': speedup
    }

def validate_output_correctness(dataset_path, tolerance=1e-4):
    """
    Compare the outputs of original and optimized DatasetBasedAttributes implementations
    to ensure they produce relatively close results.

    Args:
        dataset_path: Path to the dataset file
        tolerance: Tolerance for floating-point comparison

    Returns:
        dict: Validation results with differences and status
    """
    print(f"\nValidating output correctness on {dataset_path}")
    print("-" * 80)

    # Load the dataset
    loader = Loader()
    random_seed = 42
    dataset = loader.readArff(dataset_path, random_seed, None, None, 0.66)

    # Get outputs from both implementations
    print("Running original implementation...")
    dba_original = DatasetBasedAttributes()
    original_output = dba_original.getDatasetBasedFeatures(dataset, Properties.classifier)

    print("Running optimized implementation...")
    dba_numba = DatasetBasedAttributes_numba()
    optimized_output = dba_numba.getDatasetBasedFeatures(dataset, Properties.classifier)

    # Compare outputs
    differences = []
    max_relative_diff = 0.0
    total_attributes = 0
    matching_attributes = 0

    print("\nComparing outputs...")
    print("-" * 80)

    for key in original_output.keys():
        if key in optimized_output:
            original_attr = original_output[key]
            optimized_attr = optimized_output[key]

            original_val = original_attr.value
            optimized_val = optimized_attr.value

            # Handle None values
            if original_val is None and optimized_val is None:
                matching_attributes += 1
                total_attributes += 1
                continue
            elif original_val is None or optimized_val is None:
                differences.append({
                    'attribute': original_attr.attributeName,
                    'original': original_val,
                    'optimized': optimized_val,
                    'diff': 'None mismatch',
                    'relative_diff': float('inf')
                })
                total_attributes += 1
                continue

            # Calculate absolute and relative differences
            abs_diff = abs(float(original_val) - float(optimized_val))

            # Calculate relative difference (avoid division by zero)
            if abs(float(original_val)) > 1e-15:
                relative_diff = abs_diff / abs(float(original_val))
            else:
                relative_diff = abs_diff

            max_relative_diff = max(max_relative_diff, relative_diff)

            # Check if within tolerance
            if abs_diff <= tolerance and relative_diff <= tolerance:
                matching_attributes += 1
            else:
                differences.append({
                    'attribute': original_attr.attributeName,
                    'original': float(original_val),
                    'optimized': float(optimized_val),
                    'abs_diff': abs_diff,
                    'relative_diff': relative_diff
                })

            total_attributes += 1
        else:
            differences.append({
                'attribute': f"Key {key}",
                'original': "Present",
                'optimized': "Missing",
                'diff': 'Key missing in optimized',
                'relative_diff': float('inf')
            })
            total_attributes += 1

    # Check for extra keys in optimized output
    for key in optimized_output.keys():
        if key not in original_output:
            differences.append({
                'attribute': f"Key {key}",
                'original': "Missing",
                'optimized': "Present", 
                'diff': 'Extra key in optimized',
                'relative_diff': float('inf')
            })
            total_attributes += 1

    # Print results
    accuracy = (matching_attributes / total_attributes * 100) if total_attributes > 0 else 0

    print(f"Total attributes compared: {total_attributes}")
    print(f"Matching attributes: {matching_attributes}")
    print(f"Accuracy: {accuracy:.2f}%")
    print(f"Maximum relative difference: {max_relative_diff:.2e}")

    if differences:
        print(f"\nFound {len(differences)} differences:")
        print("-" * 80)

        # Show first 10 differences
        for i, diff in enumerate(differences):
            if 'abs_diff' in diff:
                print(f"{diff['attribute']}: Original={diff['original']:.6e}, "
                      f"Optimized={diff['optimized']:.6e}, "
                      f"AbsDiff={diff['abs_diff']:.6e}, "
                      f"RelDiff={diff['relative_diff']:.6e}")
            else:
                print(f"{diff['attribute']}: Original={diff['original']}, "
                      f"Optimized={diff['optimized']}, Issue={diff['diff']}")

        # if len(differences) > 10:
        #     print(f"... and {len(differences) - 10} more differences")
    else:
        print("\n✓ All outputs match within tolerance!")

    return {
        'dataset': os.path.basename(dataset_path),
        'total_attributes': total_attributes,
        'matching_attributes': matching_attributes,
        'accuracy': accuracy,
        'max_relative_diff': max_relative_diff,
        'differences': differences,
        'passed': len(differences) == 0
    }

def validate_implementations():
    """
    Main function for validating the correctness of optimized implementation
    """
    base_folder = '../ML_Background/Datasets/'
    Properties.classifier = 'RandomForest'
    datasets = ['german_credit.arff']

    all_results = []

    # Run validation for each dataset
    for dataset in datasets:
        dataset_path = base_folder + dataset
        try:
            results =  validate_output_correctness(dataset_path)
            all_results.append(results)
        except Exception as e:
            print(f"Error validating {dataset}: {e}")
            all_results.append({
                'dataset': dataset,
                'total_attributes': 0,
                'matching_attributes': 0,
                'accuracy': 0,
                'max_relative_diff': float('inf'),
                'differences': [],
                'passed': False,
                'error': str(e)
            })

    # Print overall summary
    if len(datasets) > 1:
        print("\nValidation Summary:")
        print("-" * 80)
        summary_data = [["Dataset", "Total Attrs", "Matching", "Accuracy (%)", "Max Rel Diff", "Status"]]

        overall_passed = 0
        for result in all_results:
            status = "✓ PASS" if result['passed'] else "✗ FAIL"
            if result['passed']:
                overall_passed += 1

            summary_data.append([
                result['dataset'],
                str(result['total_attributes']),
                str(result['matching_attributes']),
                f"{result['accuracy']:.2f}",
                f"{result['max_relative_diff']:.2e}",
                status
            ])

        print(tabulate(summary_data, headers="firstrow", tablefmt="grid"))
        print(f"\nOverall: {overall_passed}/{len(datasets)} datasets passed validation")

def main():
    base_folder = '../ML_Background/Datasets/'
    Properties.classifier = 'RandomForest'

    # Parse command line arguments
    parser = argparse.ArgumentParser(description='Compare original and optimized DatasetBasedAttributes implementations')
    parser.add_argument('--datasets', nargs='+', default=["german_credit.arff"], 
                        help='List of dataset filenames to benchmark')
    parser.add_argument('--base-folder', default=base_folder,
                        help='Base folder containing the datasets')
    parser.add_argument('--iterations', type=int, default=3, 
                        help='Number of iterations for benchmarking')
    parser.add_argument('--output', default=None, 
                        help='Output file to save benchmark results (CSV format)')
    
    args = parser.parse_args()
    
    # Use provided datasets or default ones
    if not args.datasets or len(args.datasets) == 0:
        datasets = [
            "german_credit.arff",
            "diabetes_old.arff",
            "heart.arff",
        ]
    else:
        datasets = args.datasets
    
    all_results = []
    
    # Run benchmarks for each dataset
    for dataset in datasets:
        dataset_path = args.base_folder + dataset
        results = compare_implementations(dataset_path, args.iterations)
        all_results.append(results)
    
    # Compare results across datasets if multiple datasets were used
    if len(datasets) > 1:
        print("\nSummary Across Datasets:")
        print("-" * 80)
        summary_data = [["Dataset", "Original Avg (s)", "Optimized Avg (s)", "Speedup"]]
        for result in all_results:
            summary_data.append([
                result['dataset'],
                f"{result['original']['avg']:.4f}",
                f"{result['optimized']['avg']:.4f}",
                f"{result['speedup']:.2f}x"
            ])
        print(tabulate(summary_data, headers="firstrow", tablefmt="grid"))
    
    # Save results to CSV if output file is specified
    if args.output:
        try:
            import csv
            with open(args.output, 'w', newline='') as csvfile:
                writer = csv.writer(csvfile)
                writer.writerow(["Dataset", "Original Min (s)", "Original Max (s)", "Original Avg (s)", 
                                "Optimized Min (s)", "Optimized Max (s)", "Optimized Avg (s)", "Speedup"])
                for result in all_results:
                    writer.writerow([
                        result['dataset'],
                        f"{result['original']['min']:.4f}",
                        f"{result['original']['max']:.4f}",
                        f"{result['original']['avg']:.4f}",
                        f"{result['optimized']['min']:.4f}",
                        f"{result['optimized']['max']:.4f}",
                        f"{result['optimized']['avg']:.4f}",
                        f"{result['speedup']:.2f}"
                    ])
            print(f"\nResults saved to {args.output}")
        except Exception as e:
            print(f"Error saving results to {args.output}: {e}")

if __name__ == '__main__':
    # Check if validation mode is requested
    # if len(sys.argv) > 1 and '--validate' in sys.argv:
        # Remove --validate from args so argparse doesn't complain
        # sys.argv.remove('--validate')
        # print("Running validation mode...")
    # validate_implementations()
    # else:
    #     print("Running benchmark mode...")
    main()