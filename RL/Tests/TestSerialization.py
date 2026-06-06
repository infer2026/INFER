# Environment setup:
# pip install uv
# uv python list
# uv venv RL/Tests/.venv
# source RL/Tests/.venv/bin/activate
# python --version
# uv pip pickle-mixin intsall orjson msgspec serpy srsly
# Note: cPickle is part of the built-in pickle module in Python 3.x

import pickle
import time
import json
import orjson
import msgspec
import serpy
import srsly
from typing import Dict, List
import random
import msgpack
import msgpack_numpy as m
m.patch()


from Utils.Serializer import Serializer


def print_header():
    print("\n" + "-" * 80)
    print(f"{'Library':<15} {'Serialize (s)':<15} {'Deserialize (s)':<15} {'Size (bytes)':<15}")
    print("-" * 80)

def print_result(lib: str, serialize_time: float, deserialize_time: float, size: int):
    print(f"{lib:<15} {serialize_time:<15.6f} {deserialize_time:<15.6f} {size:<15}")

def benchmark_serialization(data, iterations: int):
    print_header()
    
    # Pickle
    # start_time = time.time()
    # for _ in range(iterations):
    #     serialized = pickle.dumps(data)
    # pickle_serialize_time = (time.time() - start_time) / iterations
    #
    # start_time = time.time()
    # for _ in range(iterations):
    #     _ = pickle.loads(serialized)
    # pickle_deserialize_time = (time.time() - start_time) / iterations
    #
    # print_result('pickle', pickle_serialize_time, pickle_deserialize_time, len(serialized))

    # orjson
    # start_time = time.time()
    # for _ in range(iterations):
    #     serialized = orjson.dumps(data, option=orjson.OPT_NON_STR_KEYS)
    # orjson_serialize_time = (time.time() - start_time) / iterations
    #
    # start_time = time.time()
    # for _ in range(iterations):
    #     _ = orjson.loads(serialized)
    # orjson_deserialize_time = (time.time() - start_time) / iterations
    #
    # print_result('orjson', orjson_serialize_time, orjson_deserialize_time, len(serialized))

    # msgspec
    # start_time = time.time()
    # for _ in range(iterations):
    #     serialized = msgspec.json.encode(data)
    # msgspec_serialize_time = (time.time() - start_time) / iterations
    #
    # start_time = time.time()
    # for _ in range(iterations):
    #     _ = msgspec.json.decode(serialized)
    # msgspec_deserialize_time = (time.time() - start_time) / iterations
    #
    # print_result('msgspec',msgspec_serialize_time, msgspec_deserialize_time, len(serialized))

    # srsly
    start_time = time.time()
    for _ in range(iterations):
        serialized = srsly.msgpack_dumps(data)
    srsly_serialize_time = (time.time() - start_time) / iterations
    
    start_time = time.time()
    for _ in range(iterations):
        _ = srsly.msgpack_loads(serialized, use_list=False)
    srsly_deserialize_time = (time.time() - start_time) / iterations
    
    print_result('srsly', srsly_serialize_time, srsly_deserialize_time,len(serialized))

    # msgpack_numpy
    start_time = time.time()
    for _ in range(iterations):
        serialized = msgpack.packb(data, default=m.encode)
    srsly_serialize_time = (time.time() - start_time) / iterations

    start_time = time.time()
    for _ in range(iterations):
        _ = msgpack.unpackb(serialized, object_hook=m.decode, use_list=False, strict_map_key=False)
    srsly_deserialize_time = (time.time() - start_time) / iterations

    print_result('msgpack_numpy', srsly_serialize_time, srsly_deserialize_time, len(serialized))

def print_results(results: Dict):
    print("\nBenchmark Results:")
    print("-" * 80)
    print(f"{'Library':<15} {'Serialize (s)':<15} {'Deserialize (s)':<15} {'Size (bytes)':<15}")
    print("-" * 80)
    
    for lib, metrics in results.items():
        print(f"{lib:<15} {metrics['serialize']:<15.6f} {metrics['deserialize']:<15.6f} {metrics['size']:<15}")

def main():
    # Generate test data
    print("Loading data...")
    # data = generate_test_data(size=10000)

    (exists, data) = Serializer.binary_deserialize("runs/FeaturesCache/enriched_dataset_features.cache")
    if not exists: raise Exception('File not exists')
    
    print("Running benchmarks...")
    benchmark_serialization(data, iterations=2)
    # -------------------------------------------------------------------------------
    # Library         Serialize (s)   Deserialize (s) Size (bytes)
    # --------------------------------------------------------------------------------
    # pickle          31.203827       4.821152        286996981
    # srsly           3.358441        3.223230        226884439

if __name__ == '__main__':
    main()