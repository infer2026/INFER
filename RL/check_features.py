import pickle
import sys

with open(sys.argv[1], 'rb') as f:
    df = pickle.load(f)
    print(df.columns.tolist())
