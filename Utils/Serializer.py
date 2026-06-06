import os
import pickle
import json
import time
import threading
import concurrent.futures
import gzip
import lzma
from typing import Any, Optional, Callable, Literal

from Utils.Logger import Logger

# try:
#     import msgpack
#     import msgpack_numpy as m
#     m.patch()
#     HAS_MSGPACK = True
# except ImportError:
#     HAS_MSGPACK = False


class Serializer:
    @staticmethod
    def binary_serialize(filePath: str, obj, compression: Optional[Literal['gzip', 'lzma']] = None):
        Logger.Info('Start serializing to file')
        start_time = time.time()
        try:
            # if HAS_MSGPACK and filePath.endswith('.msgpack'):
            #     with open(filePath, 'wb') as file:
            #         msgpack.pack(obj, file, default=m.encode)
            if compression == 'gzip':
                with gzip.open(filePath, 'wb') as file:
                    pickle.dump(obj, file)
            elif compression == 'lzma':
                with lzma.open(filePath, 'wb') as file:
                    pickle.dump(obj, file)
            else:
                with open(filePath, 'wb') as file:
                    pickle.dump(obj, file)
            Logger.Info(f'Serialized to file: {filePath} in {time.time() - start_time} seconds')
        except Exception as ex:
            Logger.Error(f'Failed to serialize to file: {filePath}, elapsed time: {time.time() - start_time} seconds', ex)

    @staticmethod
    def binary_serialize_async(filePath: str, obj, compression: Optional[Literal['gzip', 'lzma']] = None,
                              callback: Optional[Callable[[bool], None]] = None) -> concurrent.futures.Future:
        """
        Asynchronously serialize an object to file without blocking the main thread.

        Args:
            filePath: Path to save the file
            obj: Object to serialize
            compression: Optional compression type ('gzip' or 'lzma')
            callback: Optional callback function called when serialization completes.
                     Signature: callback(success: bool)

        Returns:
            Future that resolves to True on success, False on failure
        """
        def _serialize_task():
            try:
                Serializer.binary_serialize(filePath, obj, compression)
                if callback:
                    callback(True)
                return True
            except Exception:
                if callback:
                    callback(False)
                return False

        executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        future = executor.submit(_serialize_task)
        executor.shutdown(wait=False)  # Don't wait for completion
        return future

    @staticmethod
    def binary_serialize_multiprocess(filePath: str, obj, compression: Optional[Literal['gzip', 'lzma']] = None) -> concurrent.futures.Future:
        """
        Serialize using a separate process to avoid GIL limitations for CPU-intensive serialization.

        Args:
            filePath: Path to save the file
            obj: Object to serialize
            compression: Optional compression type

        Returns:
            Future that resolves to True on success, False on failure
        """
        def _serialize_in_process():
            try:
                Serializer.binary_serialize(filePath, obj, compression)
                return True
            except Exception:
                return False

        executor = concurrent.futures.ProcessPoolExecutor(max_workers=1)
        future = executor.submit(_serialize_in_process)
        executor.shutdown(wait=False)
        return future

    # Load from file
    @staticmethod
    def binary_deserialize(filepath: str, compression: Optional[Literal['gzip', 'lzma']] = None) -> (bool, Optional[dict]):
        try:
            if not (os.path.exists(filepath) and os.path.isfile(filepath)):
                return (False, None)

            if compression == 'gzip':
                with gzip.open(filepath, 'rb') as file:
                    obj = pickle.load(file)
            elif compression == 'lzma':
                with lzma.open(filepath, 'rb') as file:
                    obj = pickle.load(file)
            else:
                with open(filepath, 'rb') as file:
                    # if HAS_MSGPACK and filepath.endswith('.msgpack'):
                    #     try:
                    #         obj = msgpack.unpack(file,  object_hook=m.decode, use_list=False, strict_map_key=False)
                    #         return (True, obj)
                    #     except Exception:
                    #         file.seek(0)

                    obj = pickle.load(file)
            return (True, obj)
        except Exception as ex:
            Logger.Error(f'Failed to deserialize from file: {filepath}', ex)
            return (False, None)

    # Async load from file - non-blocking
    @staticmethod
    def binary_deserialize_async(filepath: str, callback: Callable[[bool, Optional[Any]], None]) -> None:
        """
        Asynchronously deserialize a binary file without blocking the main thread.

        Args:
            filepath: Path to the file to deserialize
            callback: Function to call when deserialization is complete.
                     Signature: callback(success: bool, data: Optional[Any])
        """
        def _load_async():
            result = Serializer.binary_deserialize(filepath)
            callback(result[0], result[1])

        thread = threading.Thread(target=_load_async, daemon=True)
        thread.start()

    # Async load with Future - more flexible than callback
    @staticmethod
    def binary_deserialize_future(filepath: str, compression: Optional[Literal['gzip', 'lzma']] = None) -> concurrent.futures.Future:
        """
        Asynchronously deserialize a binary file and return a Future.

        Returns:
            Future that resolves to (success: bool, data: Optional[Any])
        """
        def _load_task():
            return Serializer.binary_deserialize(filepath, compression)

        executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        future = executor.submit(_load_task)
        executor.shutdown(wait=False)  # Don't wait for completion
        return future

    @staticmethod
    def json_serialize(filepath: str, obj):
        with open(filepath, 'w') as file:
            json.dump(obj, file)

    @staticmethod
    def json_deserialize(filepath: str) -> (bool, Optional[dict]):
        if os.path.exists(filepath) and os.path.isfile(filepath):
            with open(filepath, 'r') as file:
                return (True, json.load(file))

        return (False, None)

