#!/usr/bin/env python
"""
DatasetBasedAttributes Benchmark

This script benchmarks the performance of the getDatasetBasedFeatures method
of the DatasetBasedAttributes class. It measures execution time across multiple
iterations and datasets, and can optionally profile the code to identify bottlenecks.

Usage:
    python DatasetBasedAttributesBenchmark.py [options]

Options:
    --datasets LIST       List of dataset filenames to benchmark
    --base-folder PATH    Base folder containing the datasets
    --iterations NUM      Number of iterations for benchmarking (default: 3)
    --profile             Enable profiling to identify bottlenecks
    --components          Benchmark individual components of getDatasetBasedFeatures
    --output FILE         Output file to save benchmark results (CSV format)

Examples:
    # Basic benchmark with default dataset
    python DatasetBasedAttributesBenchmark.py
    
    # Benchmark multiple datasets with 5 iterations
    python DatasetBasedAttributesBenchmark.py --datasets german_credit.arff heart.arff --iterations 5
    
    # Profile the code to identify bottlenecks
    python DatasetBasedAttributesBenchmark.py --profile
    
    # Benchmark individual components to find which parts are slowest
    python DatasetBasedAttributesBenchmark.py --components
    
    # Full analysis with all options
    python DatasetBasedAttributesBenchmark.py --datasets german_credit.arff --iterations 3 --profile --components --output results.csv
"""

import time
import pandas as pd
import numpy as np
import sys
import os
from tabulate import tabulate

# Add the project root directory to the Python path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from Utils.Loader import Loader
from Evaluation.DatasetBasedAttributes import DatasetBasedAttributes
from Properties import Properties

def benchmark_function(func, iterations=5, *args, **kwargs):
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

def benchmark_dataset_based_features(dataset_path, iterations=5):
    """
    Benchmark the getDatasetBasedFeatures function on a specific dataset.
    
    Args:
        dataset_path: Path to the dataset file
        iterations: Number of iterations to run
        
    Returns:
        dict: Benchmark results
    """
    print(f"\nBenchmarking getDatasetBasedFeatures on {dataset_path}")
    print("-" * 80)
    
    # Load the dataset
    loader = Loader()
    dataset = loader.read_arff2(dataset_path)
    
    # Create DatasetBasedAttributes instance
    dba = DatasetBasedAttributes()
    
    # Benchmark the function
    results = benchmark_function(dba.getDatasetBasedFeatures, iterations, dataset, Properties.classifier)
    
    # Print results
    print("\nBenchmark Results:")
    print("-" * 80)
    table_data = [
        ["Minimum Time (s)", f"{results['min']:.4f}"],
        ["Maximum Time (s)", f"{results['max']:.4f}"],
        ["Average Time (s)", f"{results['avg']:.4f}"],
        ["Standard Deviation (s)", f"{results['std']:.4f}"]
    ]
    print(tabulate(table_data, tablefmt="grid"))
    
    return results

def benchmark_components(dataset_path, iterations=3):
    """
    Benchmark individual components of the getDatasetBasedFeatures method.
    
    This function helps identify which specific component of the getDatasetBasedFeatures
    method takes the most time to execute.
    
    Args:
        dataset_path: Path to the dataset file
        iterations: Number of iterations to run
        
    Returns:
        dict: Dictionary with execution times for each component
    """
    print(f"\nBenchmarking individual components on {dataset_path}")
    print("-" * 80)
    
    # Load the dataset
    loader = Loader()
    dataset = loader.read_arff2(dataset_path)
    
    # Create DatasetBasedAttributes instance
    dba = DatasetBasedAttributes()
    
    # Benchmark each component
    components = {
        "processGeneralDatasetInfo": lambda: dba.processGeneralDatasetInfo(dataset),
        "processInitialEvaluationInformation": lambda: dba.processInitialEvaluationInformation(dataset, Properties.classifier),
        "processEntropyBasedMeasures": lambda: dba.processEntropyBasedMeasures(dataset),
        "processAttributesStatisticalTests": lambda: dba.processAttributesStatisticalTests(dataset),
        "generateDatasetAttributesMap": lambda: dba.generateDatasetAttributesMap()
    }
    
    results = {}
    
    for component_name, component_func in components.items():
        print(f"Benchmarking {component_name}...")
        execution_times = []
        
        for i in range(iterations):
            # Create a fresh instance for each iteration to avoid caching effects
            dba_fresh = DatasetBasedAttributes()
            
            # Run prerequisite components if needed
            if component_name == "processInitialEvaluationInformation":
                dba_fresh.processGeneralDatasetInfo(dataset)
            elif component_name == "processEntropyBasedMeasures":
                dba_fresh.processGeneralDatasetInfo(dataset)
                dba_fresh.processInitialEvaluationInformation(dataset, Properties.classifier)
            elif component_name == "processAttributesStatisticalTests":
                dba_fresh.processGeneralDatasetInfo(dataset)
                dba_fresh.processInitialEvaluationInformation(dataset, Properties.classifier)
                dba_fresh.processEntropyBasedMeasures(dataset)
            elif component_name == "generateDatasetAttributesMap":
                dba_fresh.processGeneralDatasetInfo(dataset)
                dba_fresh.processInitialEvaluationInformation(dataset, Properties.classifier)
                dba_fresh.processEntropyBasedMeasures(dataset)
                dba_fresh.processAttributesStatisticalTests(dataset)
            
            # Time the component
            start_time = time.time()
            if component_name == "processGeneralDatasetInfo":
                dba_fresh.processGeneralDatasetInfo(dataset)
            elif component_name == "processInitialEvaluationInformation":
                dba_fresh.processInitialEvaluationInformation(dataset, Properties.classifier)
            elif component_name == "processEntropyBasedMeasures":
                dba_fresh.processEntropyBasedMeasures(dataset)
            elif component_name == "processAttributesStatisticalTests":
                dba_fresh.processAttributesStatisticalTests(dataset)
            elif component_name == "generateDatasetAttributesMap":
                dba_fresh.generateDatasetAttributesMap()
            end_time = time.time()
            
            execution_time = end_time - start_time
            execution_times.append(execution_time)
            print(f"  Iteration {i+1}/{iterations}: {execution_time:.4f} seconds")
        
        execution_times = np.array(execution_times)
        results[component_name] = {
            'min': execution_times.min(),
            'max': execution_times.max(),
            'avg': execution_times.mean(),
            'std': execution_times.std()
        }
    
    # Print results
    print("\nComponent Benchmark Results:")
    print("-" * 80)
    table_data = []
    for component_name, metrics in results.items():
        table_data.append([
            component_name,
            f"{metrics['min']:.4f}",
            f"{metrics['max']:.4f}",
            f"{metrics['avg']:.4f}",
            f"{metrics['std']:.4f}"
        ])
    headers = ["Component", "Min Time (s)", "Max Time (s)", "Avg Time (s)", "Std Dev (s)"]
    print(tabulate(table_data, headers=headers, tablefmt="grid"))
    
    return results

def profile_dataset_based_features(dataset_path, iterations=1):
    """
    Profile the getDatasetBasedFeatures function to identify bottlenecks.
    
    Args:
        dataset_path: Path to the dataset file
        iterations: Number of iterations to run
    """
    try:
        import cProfile
        import pstats
        from pstats import SortKey
    except ImportError:
        print("cProfile or pstats module not available. Skipping profiling.")
        return
    
    print(f"\nProfiling getDatasetBasedFeatures on {dataset_path}")
    print("-" * 80)
    
    # Load the dataset
    loader = Loader()
    random_seed = 42
    dataset = loader.read_arff2(dataset_path)
    
    # Create DatasetBasedAttributes instance
    dba = DatasetBasedAttributes()
    
    # Profile the function
    profile_output = "dataset_based_features_profile.prof"
    cProfile.runctx('dba.getDatasetBasedFeatures(dataset, Properties.classifier)', 
                   globals(), locals(), profile_output)
    
    # Print profile results
    stats = pstats.Stats(profile_output)
    stats.strip_dirs().sort_stats(SortKey.CUMULATIVE).print_stats(20)
    
    print(f"Profile data saved to {profile_output}")
    return stats

def main():
    import argparse

    base_folder = '../ML_Background/Datasets/'
    Properties.classifier = 'XGBoost'

    # Parse command line arguments
    parser = argparse.ArgumentParser(description='Benchmark DatasetBasedAttributes.getDatasetBasedFeatures')
    parser.add_argument('--datasets', nargs='+', default=["german_credit.arff"], 
                        help='List of dataset filenames to benchmark')
    parser.add_argument('--base-folder', default=base_folder,
                        help='Base folder containing the datasets')
    parser.add_argument('--iterations', type=int, default=3, 
                        help='Number of iterations for benchmarking')
    parser.add_argument('--profile', action='store_true', 
                        help='Enable profiling to identify bottlenecks')
    parser.add_argument('--components', action='store_true',
                        help='Benchmark individual components of getDatasetBasedFeatures')
    parser.add_argument('--output', default=None, 
                        help='Output file to save benchmark results (CSV format)')
    
    args = parser.parse_args()
    
    # Use provided datasets or default ones
    # if not args.datasets or len(args.datasets) == 0:
    datasets = [
        "german_credit.arff",
        "diabetes_old.arff",
        "heart.arff",
        "cancer.arff",
    ]
    # else:
    #     datasets = args.datasets
    
    all_results = {}
    
    # Run benchmarks for each dataset
    for dataset in datasets:
        dataset_path = args.base_folder + dataset
        
        # Run profiling if requested
        if args.profile:
            profile_dataset_based_features(dataset_path)
        
        # Run component benchmarks if requested
        if args.components:
            component_results = benchmark_components(dataset_path, args.iterations)
            # Store component results if needed for later analysis
        
        # Run full benchmark
        results = benchmark_dataset_based_features(dataset_path, args.iterations)
        all_results[dataset] = results
    
    # Compare results across datasets if multiple datasets were used
    if len(datasets) > 1:
        print("\nComparison Across Datasets:")
        print("-" * 80)
        comparison_data = []
        for dataset, results in all_results.items():
            comparison_data.append([
                dataset,
                f"{results['min']:.4f}",
                f"{results['max']:.4f}",
                f"{results['avg']:.4f}",
                f"{results['std']:.4f}"
            ])
        headers = ["Dataset", "Min Time (s)", "Max Time (s)", "Avg Time (s)", "Std Dev (s)"]
        print(tabulate(comparison_data, headers=headers, tablefmt="grid"))
    
    # Save results to CSV if output file is specified
    if args.output:
        try:
            import csv
            with open(args.output, 'w', newline='') as csvfile:
                writer = csv.writer(csvfile)
                writer.writerow(["Dataset", "Min Time (s)", "Max Time (s)", "Avg Time (s)", "Std Dev (s)"])
                for dataset, results in all_results.items():
                    writer.writerow([
                        dataset,
                        f"{results['min']:.4f}",
                        f"{results['max']:.4f}",
                        f"{results['avg']:.4f}",
                        f"{results['std']:.4f}"
                    ])
            print(f"\nResults saved to {args.output}")
        except Exception as e:
            print(f"Error saving results to {args.output}: {e}")

if __name__ == '__main__':
    main()