import glob
import pickle
import re
import os
import pandas as pd
from collections import defaultdict, Counter

VALID_OPS = {'Add', 'Subtract', 'Multiply', 'Divide', 'Discretizer', 'GBTAvg', 'GBTCount', 'GBTMax', 'GBTMin', 'GBTStdev'}

def analyze_feature(name):
    # Find all words before '('
    potential_ops = re.findall(r'([A-Za-z0-9_]+)\(', name)
    
    # Filter only valid operations
    ops = [op for op in potential_ops if op in VALID_OPS]
    
    current_depth = 0
    max_depth = 0
    for char in name:
        if char == '(':
            current_depth += 1
            if current_depth > max_depth:
                max_depth = current_depth
        elif char == ')':
            current_depth -= 1
            
    return {
        'ops': ops,
        'num_ops': len(ops),
        'depth': max_depth
    }

def main():
    base_dir = '/home/name/work/EKpy/RL/scripts/inferences/log_20260318_7z5w2yn8_copy'
    pkl_files = glob.glob(os.path.join(base_dir, '*', 'full_weight', '*.pkl'))
    
    print(f"Found {len(pkl_files)} pkl files.")
    
    dataset_stats = defaultdict(lambda: {
        'files_count': 0,
        'unique_features': set()
    })
    
    for i, fpath in enumerate(pkl_files):
        if i % 500 == 0:
            print(f"Processed {i}/{len(pkl_files)} files...")
            
        filename = os.path.basename(fpath)
        match = re.match(r'gen_(.+?)_\d+\.pkl', filename)
        if not match:
            continue
        dataset_name = match.group(1)
        
        with open(fpath, 'rb') as f:
            try:
                df = pickle.load(f)
            except Exception as e:
                print(f"Error loading {fpath}: {e}")
                continue
                
        # Identify generated features (contain '(' or end with '*')
        gen_cols = [col for col in df.columns if '(' in col or col.endswith('*')]
        
        ds_stat = dataset_stats[dataset_name]
        ds_stat['files_count'] += 1
        
        for col in gen_cols:
            ds_stat['unique_features'].add(col)

    print(f"Finished processing files. Aggregating statistics...")
    
    results = []
    
    for ds_name, stats in dataset_stats.items():
        files_count = stats['files_count']
        unique_feats = stats['unique_features']
        total_unique = len(unique_feats)
        
        all_ops = Counter()
        total_depth = 0
        max_depth = 0
        total_ops_count = 0
        
        for feat in unique_feats:
            analysis = analyze_feature(feat)
            all_ops.update(analysis['ops'])
            total_depth += analysis['depth']
            if analysis['depth'] > max_depth:
                max_depth = analysis['depth']
            total_ops_count += analysis['num_ops']
            
        avg_depth = total_depth / total_unique if total_unique > 0 else 0
        avg_ops_per_feat = total_ops_count / total_unique if total_unique > 0 else 0
        
        top_ops = [f"{op}({cnt})" for op, cnt in all_ops.most_common(3)]
        top_ops_str = ", ".join(top_ops)
        
        results.append({
            'Dataset': ds_name,
            'Files Processed': files_count,
            'Total Unique Gen Features': total_unique,
            'Avg Operation Depth': round(avg_depth, 2),
            'Max Operation Depth': max_depth,
            'Avg Ops per Feature': round(avg_ops_per_feat, 2),
            'Top Operations': top_ops_str
        })
        
    results_df = pd.DataFrame(results)
    results_df.to_csv('generated_features_statistics.csv', index=False)
    
    print("\n=== Generated Features Statistics Summary ===")
    print(results_df.describe().round(2).to_string())
    print("\nSaved full statistics to generated_features_statistics.csv")

if __name__ == '__main__':
    main()
