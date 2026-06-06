import re
import glob
import pickle
import os

base_dir = '/home/name/work/EKpy/RL/scripts/inferences/log_20260318_7z5w2yn8_copy'
pkl_files = glob.glob(os.path.join(base_dir, '*', 'full_weight', '*.pkl'))

ops = set()
for fpath in pkl_files[:200]:
    with open(fpath, 'rb') as f:
        df = pickle.load(f)
    gen_cols = [col for col in df.columns if '(' in col or col.endswith('*')]
    for col in gen_cols:
        matches = re.findall(r'([A-Za-z0-9_]+)\(', col)
        ops.update(matches)

print(sorted(list(ops)))
