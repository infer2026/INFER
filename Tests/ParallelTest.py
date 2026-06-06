import time

from joblib import delayed, Parallel

from Utils.Parallel import ReturnableThread, parallel_foreach_torch


# import Parallel

class SharedMem:
    def __init__(self):
        self._sharedCounter = 0

    def updater(self):
        time.sleep(3)
        self._sharedCounter+=1

    def getCounter(self):
        return self._sharedCounter

def TestSharedMem():
    sm = SharedMem()
    res = Parallel(n_jobs=-1, require='sharedmem')(delayed(sm.updater)() for i in range(10))
    print(res)
    print(sm._sharedCounter)

def awaiter():
    time.sleep(5)

def exp(a,b):
    time.sleep(5)
    return a**b

def test_ReturnableThread():
    def task(num: int):
        print('Got num: '+ str(num))
        time.sleep(1 * num)
        return num ** num

    threads = [ReturnableThread(target=task,args= (i,)) for i in range(10)]
    for t in threads: t.start()
    results = [t.join() for t in threads]
    print(results)

def task(name: str, num1: int, num2: int):
    print(f'Got {num1=}, {num2=}')
    time.sleep(2)
    print('done with '+ name)

def test_parallel_foreach():

    args = [(f'job{i}', i, i*2 ) for i in range(1,4)]
    results = parallel_foreach_torch(task, args)
    print(results)

def main():
    # ParallelForEach(fibo, [[1],[2],[3],[4]])
    # ParallelForEach(awaiter, [[],[],[],[],[],[],[],[]])
    # print(Parallel.ParallelForEach(exp, [[i, i+1] for i in range(1,9)]))
    # start = time.time()
    # TestSharedMem()
    # delta = time.time() - start
    # print(delta)
    # test_ReturnableThread()
    test_parallel_foreach()

if __name__=='__main__':
    main()