import time

import numpy as np
from tabulate import tabulate

from Evaluation.InformationGainFilterEvaluator import InformationGainFilterEvaluator

from RL.config import dataset_folders
from Utils.Loader import Loader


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
        print(f"Iteration {i + 1}/{iterations}: {execution_time:.4f} seconds")

    execution_times = np.array(execution_times)
    return {
        'min': execution_times.min(),
        'max': execution_times.max(),
        'avg': execution_times.mean(),
        'std': execution_times.std(),
        'result': result
    }


def main():

    base_folder = '../ML_Background/Datasets/'
    ds_name = 'german_credit.arff'
    loader = Loader()
    dataset = loader.readArff(base_folder + ds_name, 42, None, None, 0.66)

    igfe = InformationGainFilterEvaluator()
    igfe.initFilterEvaluator([dataset.df.iloc[:,0]])

    v1 = igfe.produceScore(dataset, None, None, None, None)
    v2 = igfe.produceScore2(dataset, None, None, None, None)

    print(f'{v1=}, {v2=}')
    if v1 - v2 < 0.1:
        print('the new method (no loop) brings close enough results')

def main_benchmark():
    ITERATIONS = 10
    base_folder = '../ML_Background/Datasets/'
    ds_name = 'german_credit.arff'
    loader = Loader()
    all_results: dict[str, dict] = {}

    dataset = loader.readArff(base_folder + ds_name, 42, None, None, 0.66)
    igfe = InformationGainFilterEvaluator()
    igfe.initFilterEvaluator([dataset.df.iloc[:, 0]])
    all_results[dataset.name] = benchmark_function(igfe.produceScore, ITERATIONS, dataset, None, None, None, None)

    dataset = loader.readArff(base_folder + ds_name, 42, None, None, 0.66)
    igfe2 = InformationGainFilterEvaluator()
    igfe2.initFilterEvaluator([dataset.df.iloc[:, 0]])
    all_results[dataset.name+'_optimized'] = benchmark_function(igfe2.produceScore2, ITERATIONS,dataset, None, None, None, None)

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

if __name__ == '__main__':
    # main()
    main_benchmark()