#!/usr/bin/env python3
"""
Simple test script to validate the pkl analysis logic.
This script tests the key components without running the full analysis.
"""

import os
import sys
import re

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

def test_extract_dataset_name():
    """Test the dataset name extraction function."""
    from RL.scripts.AnalyzePklAuc import _extract_dataset_name_from_filename
    
    test_cases = [
        ('gen_monks-3_0.pkl', 'monks-3'),
        ('gen_churn_0.pkl', 'churn'),
        ('gen_german_credit_data_2.pkl', 'german_credit_data'),
    ]
    
    print("Testing dataset name extraction:")
    for filename, expected in test_cases:
        result = _extract_dataset_name_from_filename(filename)
        status = "✓" if result == expected else "✗"
        print(f"  {status} {filename} -> {result} (expected: {expected})")
    print()

def test_pickle_structure():
    """Test that we can load a pickle file and verify its structure."""
    import pandas as pd
    
    # Find a sample pickle file
    sample_files = [
        '/home/name/RL/scripts/inferences/log_20250827_uzitvyqc/fold_3_train/full_weight/gen_monks-3_0.pkl',
        '/home/name/RL/scripts/inferences/log_20250904_lvxj1dse/fold_2_train/full_weight/gen_monks-3_0.pkl',
    ]
    
    sample_file = None
    for f in sample_files:
        if os.path.exists(f):
            sample_file = f
            break
    
    if sample_file is None:
        print("No sample pickle file found for structure test")
        return
    
    print(f"Testing pickle structure with: {os.path.basename(sample_file)}")
    try:
        df = pd.read_pickle(sample_file)
        print(f"  ✓ File loaded successfully")
        print(f"  Shape: {df.shape}")
        print(f"  Columns: {len(df.columns)}")
        
        all_columns = list(df.columns)
        target_column = all_columns[-1]
        generated_columns = all_columns[-6:-1]
        original_columns = all_columns[:-6]
        
        print(f"  Target column: {target_column}")
        print(f"  Generated columns ({len(generated_columns)}): {generated_columns[:2]}...")
        print(f"  Original columns ({len(original_columns)}): {original_columns[:3]}...")
        
        # Verify we have at least 5 generated columns
        if len(generated_columns) == 5:
            print(f"  ✓ Correct number of generated columns")
        else:
            print(f"  ✗ Expected 5 generated columns, found {len(generated_columns)}")
        
    except Exception as e:
        print(f"  ✗ Error loading file: {e}")
    print()

def test_imports():
    """Test that all required imports work."""
    print("Testing imports:")
    try:
        from RL.scripts.AnalyzePklAuc import (
            _extract_dataset_name_from_filename,
            _classify_column_types,
            _calculate_metrics_for_columns,
            analyze_single_pkl_file,
            analyze_all_pkl_files
        )
        print("  ✓ All functions imported successfully")
    except ImportError as e:
        print(f"  ✗ Import error: {e}")
    print()

if __name__ == '__main__':
    print("="*60)
    print("PKL Analysis Validation Tests")
    print("="*60)
    print()
    
    test_imports()
    test_extract_dataset_name()
    test_pickle_structure()
    
    print("="*60)
    print("Validation complete!")
    print("="*60)

