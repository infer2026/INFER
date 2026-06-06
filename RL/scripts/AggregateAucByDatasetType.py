"""
Script to aggregate AUC analysis results by dataset name and type.

This script processes xlsx files containing AUC analysis data, aggregates the results
by dataset_name and type (full_weight/random_walk), calculating max and mean AUC scores.
The aggregated results are added as a new sheet to the existing Excel files.

Usage:
    python AggregateAucByDatasetType.py --xlsx_pattern "RL/scripts/inferences/**/auc_analysis*_combined.xlsx"
"""

import pandas as pd
import glob
import sys
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
try:
    from scipy.stats import pointbiserialr, spearmanr
    SCIPY_AVAILABLE = True
except ImportError:
    SCIPY_AVAILABLE = False
    print("WARNING: scipy not available. Correlation analysis will be limited.")


def add_correlation_analysis(writer, aggregated_df):
    """
    Add correlation statistics to a new sheet.
    
    Args:
        writer: ExcelWriter object
        aggregated_df: DataFrame with aggregated data
    """
    # Filter valid data
    valid_df = aggregated_df.dropna(subset=['num_original_columns'])
    
    if len(valid_df) < 2:
        print("  WARNING: Not enough valid data for correlation analysis")
        return
    
    correlations = []
    
    # Point-biserial correlation (binary vs continuous) and Spearman correlation
    if 'win_by_max' in valid_df.columns:
        win_max_valid = valid_df.dropna(subset=['win_by_max'])
        if len(win_max_valid) >= 2:
            if SCIPY_AVAILABLE:
                pb_max, p_max = pointbiserialr(win_max_valid['num_original_columns'], win_max_valid['win_by_max'])
                sp_max, sp_p_max = spearmanr(win_max_valid['num_original_columns'], win_max_valid['win_by_max'])
                correlations.append({
                    'Metric': 'Win by Max',
                    'Point-Biserial r': round(pb_max, 4),
                    'P-value (PB)': round(p_max, 4),
                    'Spearman rho': round(sp_max, 4),
                    'P-value (Spearman)': round(sp_p_max, 4),
                    'N': len(win_max_valid)
                })
            else:
                # Fallback: simple correlation
                corr = win_max_valid['num_original_columns'].corr(win_max_valid['win_by_max'])
                correlations.append({
                    'Metric': 'Win by Max',
                    'Pearson r': round(corr, 4),
                    'N': len(win_max_valid)
                })
    
    if 'win_by_mean' in valid_df.columns:
        win_mean_valid = valid_df.dropna(subset=['win_by_mean'])
        if len(win_mean_valid) >= 2:
            if SCIPY_AVAILABLE:
                pb_mean, p_mean = pointbiserialr(win_mean_valid['num_original_columns'], win_mean_valid['win_by_mean'])
                sp_mean, sp_p_mean = spearmanr(win_mean_valid['num_original_columns'], win_mean_valid['win_by_mean'])
                correlations.append({
                    'Metric': 'Win by Mean',
                    'Point-Biserial r': round(pb_mean, 4),
                    'P-value (PB)': round(p_mean, 4),
                    'Spearman rho': round(sp_mean, 4),
                    'P-value (Spearman)': round(sp_p_mean, 4),
                    'N': len(win_mean_valid)
                })
            else:
                # Fallback: simple correlation
                corr = win_mean_valid['num_original_columns'].corr(win_mean_valid['win_by_mean'])
                correlations.append({
                    'Metric': 'Win by Mean',
                    'Pearson r': round(corr, 4),
                    'N': len(win_mean_valid)
                })
    
    if correlations:
        corr_df = pd.DataFrame(correlations)
        corr_df.to_excel(writer, sheet_name='Correlation Analysis', index=False)
        print("  Added correlation analysis sheet")


def add_correlation_plot(aggregated_df, output_file_path=None):
    """
    Create matplotlib plot and save to a file.
    
    Args:
        aggregated_df: DataFrame with aggregated data
        output_file_path: Path to save the plot file. If None, will be derived from Excel file path.
                         If provided, should be full path including .png extension.
    Returns:
        Path to the saved plot file, or None if plot couldn't be created
    """
    import os
    
    # Filter out rows with missing data
    plot_df = aggregated_df.dropna(subset=['num_original_columns'])
    
    if len(plot_df) == 0:
        print("  WARNING: No valid data for correlation plot")
        return None
    
    # Check if we have win_by columns
    has_win_max = 'win_by_max' in plot_df.columns
    has_win_mean = 'win_by_mean' in plot_df.columns
    
    if not has_win_max and not has_win_mean:
        print("  WARNING: No win_by columns found for correlation plot")
        return None
    
    # Determine number of subplots
    num_plots = sum([has_win_max, has_win_mean])
    fig, axes = plt.subplots(1, num_plots, figsize=(6 * num_plots, 5))
    
    if num_plots == 1:
        axes = [axes]
    
    plot_idx = 0
    
    # Plot 1: Win by Max
    if has_win_max:
        win_max_df = plot_df.dropna(subset=['win_by_max'])
        if len(win_max_df) > 0:
            axes[plot_idx].scatter(win_max_df['num_original_columns'], win_max_df['win_by_max'], 
                                  alpha=0.6, s=50)
            axes[plot_idx].set_xlabel('Number of Original Columns', fontsize=10)
            axes[plot_idx].set_ylabel('Win by Max (1=full_weight wins)', fontsize=10)
            axes[plot_idx].set_title('Win by Max vs Column Count', fontsize=11)
            axes[plot_idx].set_ylim(-0.1, 1.1)
            axes[plot_idx].grid(True, alpha=0.3)
            plot_idx += 1
    
    # Plot 2: Win by Mean
    if has_win_mean:
        win_mean_df = plot_df.dropna(subset=['win_by_mean'])
        if len(win_mean_df) > 0:
            axes[plot_idx].scatter(win_mean_df['num_original_columns'], win_mean_df['win_by_mean'], 
                                  alpha=0.6, s=50, color='orange')
            axes[plot_idx].set_xlabel('Number of Original Columns', fontsize=10)
            axes[plot_idx].set_ylabel('Win by Mean (1=full_weight wins)', fontsize=10)
            axes[plot_idx].set_title('Win by Mean vs Column Count', fontsize=11)
            axes[plot_idx].set_ylim(-0.1, 1.1)
            axes[plot_idx].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Determine output file path
    if output_file_path is None:
        # This shouldn't happen, but provide a default
        output_file_path = 'correlation_plot.png'
    
    # Ensure directory exists
    os.makedirs(os.path.dirname(output_file_path), exist_ok=True)
    
    # Save plot to file
    try:
        plt.savefig(output_file_path, format='png', dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  Saved correlation plot to: {output_file_path}")
        return output_file_path
    except Exception as e:
        print(f"  WARNING: Could not save plot to file: {e}")
        plt.close()
        return None


def add_aggregated_sheet_with_correlation(writer, aggregated_df, sheet_name='Aggregated', 
                                          add_correlation=True, excel_file_path=None):
    """
    Add aggregated sheet to Excel writer and optionally add correlation analysis.
    
    This is a reusable function that can be called from multiple places.
    
    Args:
        writer: ExcelWriter object (must be openpyxl engine)
        aggregated_df: DataFrame with aggregated data
        sheet_name: Name of the sheet to create
        add_correlation: Whether to add correlation analysis and plots (default: True)
        excel_file_path: Path to the Excel file (used to determine plot output path). 
                        If None, plot will be saved as 'correlation_plot.png' in current directory.
    """
    import os
    
    # Write the aggregated DataFrame to Excel
    aggregated_df.to_excel(writer, sheet_name=sheet_name, index=False)
    
    # Add correlation analysis if requested and columns exist
    if add_correlation and 'num_original_columns' in aggregated_df.columns and \
       ('win_by_max' in aggregated_df.columns or 'win_by_mean' in aggregated_df.columns):
        add_correlation_analysis(writer, aggregated_df)
        
        # Determine plot output path
        if excel_file_path:
            # Save plot next to Excel file with similar name
            plot_path = os.path.splitext(excel_file_path)[0] + '_correlation_plot.png'
        else:
            # Default fallback
            plot_path = 'correlation_plot.png'
        
        # add_correlation_plot(aggregated_df, plot_path)


def process_xlsx_file(xlsx_file, sheet_name='Aggregated'):
    """
    Process a single xlsx file and add aggregated sheet.
    
    Args:
        xlsx_file: Path to the xlsx file
        sheet_name: Name of the new sheet to create
    """
    from RL.scripts.AnalyzePklAuc import aggregate_auc_data

    try:
        # Read the first sheet of the Excel file
        df = pd.read_excel(xlsx_file, sheet_name=0)
        
        # Check if required columns exist
        if 'dataset_name' not in df.columns or 'type' not in df.columns:
            print(f"ERROR: {xlsx_file} - missing required columns. Skipping.")
            return False
        
        # Create aggregated DataFrame
        aggregated_df = aggregate_auc_data(df)
        
        # Add new sheet to existing Excel file with correlation analysis
        with pd.ExcelWriter(xlsx_file, engine='openpyxl', mode='a', if_sheet_exists='replace') as writer:
            add_aggregated_sheet_with_correlation(writer, aggregated_df, sheet_name, excel_file_path=xlsx_file)
        
        print(f"✓ {xlsx_file} - added sheet '{sheet_name}' ({len(aggregated_df)} datasets)")
        return True
        
    except Exception as e:
        print(f"ERROR: {xlsx_file} - {e}")
        raise


def main():
    """Main function to process all matching xlsx files."""
    # Require xlsx_pattern argument
    # if len(sys.argv) < 3 or sys.argv[1] != '--xlsx_pattern':
    #     print("Usage: python AggregateAucByDatasetType.py --xlsx_pattern <pattern>")
    #     print("Example: python AggregateAucByDatasetType.py --xlsx_pattern 'RL/scripts/inferences/**/auc_analysis*_combined.xlsx'")
    #     sys.exit(1)
    
    xlsx_pattern = 'scripts/inferences/log_20260318_7z5w2yn8/auc_analysis*_combined.xlsx' # sys.argv[2]
    
    # Find all xlsx files matching the pattern
    xlsx_files = glob.glob(xlsx_pattern, recursive=True)
    
    # Filter out files that contain "names" in their filename
    xlsx_files = [f for f in xlsx_files if 'names' not in f]
    
    print(f"Found {len(xlsx_files)} file(s). Processing...")
    
    # Process each file
    success_count = 0
    for xlsx_file in xlsx_files:
        if process_xlsx_file(xlsx_file):
            success_count += 1
    
    # Summary
    print(f"\nComplete: {success_count}/{len(xlsx_files)} files processed successfully.")


if __name__ == '__main__':
    main()

