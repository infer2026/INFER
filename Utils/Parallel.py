import contextlib
from functools import partial
from io import StringIO
from threading import Thread
from typing import Callable, Any
# from joblib import Parallel, delayed
# import multiprocessing as mp
import  torch.multiprocessing as mp
from Properties import Properties


def capture_output_wrapper(func, *args, **kwargs) -> (Any, str):
    """Wrapper to capture stdout and stderr along with return value"""
    # Capture stdout
    stdout_capture = StringIO()
    # stderr_capture = StringIO()

    with contextlib.redirect_stdout(stdout_capture), contextlib.redirect_stderr(stdout_capture):
        try:
            result = func(*args, **kwargs)
            return (result, stdout_capture.getvalue())
            # return {
            #     'result': result,
            #     'stdout': stdout_capture.getvalue(),
            #     'success': True
            # }
        except Exception as e:
            return (None, stdout_capture.getvalue() + '\n' + str(e))
            # return {
            #     'result': None,
            #     'stdout': stdout_capture.getvalue(),
            #     'stderr': stderr_capture.getvalue() + str(e),
            #     'success': False
            # }

def parallel_foreach_torch(heavy_func, list_of_args_tuples) -> list[tuple[Any, str]]:
    """
    Run heavy_func in parallel for each args in list_of_args_tuples
    This version uses torch multiprocessing which uses spawn method instead of fork..
    :returns list of (result, stdout) tuples
    """
    mp.set_start_method('spawn')
    with mp.Pool(processes=4) as pool:
        wrapper_func = partial(capture_output_wrapper, heavy_func)
        results = pool.starmap(wrapper_func, list_of_args_tuples)

        return results

def parallel_foreach(heavy_func, list_of_args_tuples) -> list[tuple[Any, str]]:
    with mp.Pool(processes=Properties.numOfThreads) as pool:
        wrapper_func = partial(capture_output_wrapper, heavy_func)
        results = pool.starmap(wrapper_func, list_of_args_tuples)

        return results

def parallel_foreach_threaded(heavy_func, list_of_args_tuples) -> list[tuple[Any, str]]:
    """
    Run heavy_func in parallel for each args in list_of_args_tuples using multithreading.
    :returns list of (result, stdout) tuples
    """
    from multiprocessing.pool import ThreadPool
    with ThreadPool(processes=Properties.numOfThreads) as pool:
        wrapper_func = partial(capture_output_wrapper, heavy_func)
        results = pool.starmap(wrapper_func, list_of_args_tuples)

        return results
# def ParallelForEach(func, listOfListOfArgs):
#     '''
#     A simple example:
#
#     >>> def add(x,y):
#     ...     return (x+y)
#     >>> ParallelForEach(add, [[1,2],[3,4],...])
#     result=[3,7,...]
#     :param func: function that will be executed in parallel
#     :param listOfListOfArgs: list of arguments for every call
#     :return: list of return from every call to func
#     '''
#     results = Parallel(n_jobs=Properties.numOfThreads)(delayed(func)(*arg) for arg in listOfListOfArgs)
#     return results


# def ParallelForEachSharedMem(func, listOfListOfArgs):
#     '''
#     Like ParallelForEach but support shared memory.
#     suboptimal performance as concurrent access to a shared
#     Python object will suffer from lock contention.
#     A simple example:
#
#     >>> def add(x,y):
#     ...     return (x+y)
#     >>> ParallelForEach(add, [[1,2],[3,4],...])
#     result=[3,7,...]
#     :param func: function that will be executed in parallel
#     :param listOfListOfArgs: list of arguments for every call
#     :return: list of return from every call to func
#     '''
#     results = Parallel(n_jobs=Properties.numOfThreads, require='sharedmem')(delayed(func)(*arg) for arg in listOfListOfArgs)
#     return results

class ReturnableThread(Thread):
    def __init__(self, target: Callable, args: tuple, name=None, kwargs={}):
        super().__init__(target=target, name=name, args=args, *kwargs)
        self._return_value = None
        # self._func = func

    def run(self):
        # assert self._func is not None
        try:
            if self._target is not None:
                self._return_value = self._target(*self._args, **self._kwargs)
        finally:
            # Avoid a refcycle if the thread is running a function with
            # an argument that has a member that points to the thread.
            del self._target, self._args, self._kwargs

    def join(self):
        super().join()
        return self._return_value