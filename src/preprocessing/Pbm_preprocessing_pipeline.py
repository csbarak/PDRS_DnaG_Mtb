"""
PBM Preprocessing Pipeline
===========================
Pipeline for quality control and preprocessing of Protein Binding Microarray data.

Workflow:
1. Load GPR file and filter to required columns
2. Quality Check - Bright/Dark corners
3. Quality Check - Control sequences  
4. Aggregate replicates (median_of_medians, std_of_medians)
5. Filter outliers by percentiles
6. Save results
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns



# ============================================================================
# STEP 1: LOAD DATA
# ============================================================================

ID_PATTERN = r'^[ATGC]{3}_[ATCG]{2,3}_\d+_Rep\d$'


def half_array_comparison(gpr_file):
    """Compare the top and bottom halves of one array, by signal and by content.

    The T7 array is cut in half (see `load_gpr_file`). The two halves are not
    replicates of each other: they hold almost entirely different probes, so
    dropping one drops those probes rather than averaging them away. That costs
    statistical power, and the question a reader will ask is whether it also
    costs balance: if the library were laid out in design order, the kept half
    could be short of whole triplets.

    This answers both questions with numbers, for any array, so the claim is
    checked on the data at hand instead of being asserted once. For reference,
    on the arrays of this project the halves of MT agree to 1.3% while those of
    T7 differ by 91%, and either half of either slide carries all 64 centre
    triplets to within 0.15 percentage points.
    """
    header = None
    with open(gpr_file, 'r', encoding='latin1') as f:
        for i, line in enumerate(f):
            if 'Block' in line and 'Column' in line:
                header = i
                break
    if header is None:
        raise ValueError("Could not find header line in GPR file")
    df = pd.read_csv(gpr_file, sep='\t', skiprows=header, encoding='latin1')

    middle = df['Row'].max() / 2
    halves = {'upper': df[df['Row'] <= middle], 'lower': df[df['Row'] > middle]}
    out = {'rows': int(df['Row'].max()), 'spots': int(len(df)),
           'unique_ids': int(df['ID'].nunique())}
    for name, part in halves.items():
        out[f'spots_{name}'] = int(len(part))
        out[f'unique_ids_{name}'] = int(part['ID'].nunique())
        out[f'median_signal_{name}'] = float(part['F488 Median'].median())
        out[f'saturated_percent_{name}'] = round(float((part['F488 Median'] >= 65000).mean() * 100), 2)
    shared = set(halves['upper']['ID']) & set(halves['lower']['ID'])
    out['shared_ids'] = len(shared)
    out['halves_are_replicates'] = len(shared) > 0.5 * out['unique_ids_upper']

    lo, hi = sorted((out['median_signal_upper'], out['median_signal_lower']))
    out['median_ratio'] = round(hi / lo, 3) if lo else None
    out['median_difference_percent'] = round((hi - lo) / lo * 100, 1) if lo else None

    # Is the kept half a balanced sample of the designed library?
    targets = {}
    for name, part in halves.items():
        probes = part[part['ID'].astype(str).str.match(ID_PATTERN)]
        share = probes['ID'].str[:3].value_counts(normalize=True)
        targets[name] = share
        out[f'target_probes_{name}'] = int(len(probes))
        out[f'distinct_centre_triplets_{name}'] = int(len(share))
    both = pd.concat([targets['upper'], targets['lower']], axis=1).fillna(0)
    out['max_triplet_share_difference_points'] = round(
        float((both.iloc[:, 0] - both.iloc[:, 1]).abs().max() * 100), 3)
    out['halves_are_compositionally_balanced'] = bool(
        out['distinct_centre_triplets_upper'] == out['distinct_centre_triplets_lower']
        and out['max_triplet_share_difference_points'] < 1.0)
    return out


def load_gpr_file(gpr_file, primase_name=None, defect_coords=None):
    """
    Load GPR file and extract required columns.
    Optionally filter out defected positions.
    
    Args:
        defect_coords: set of (column, row) tuples to exclude, or None
    
    Returns:
        pd.DataFrame with columns: ['ID', 'F488 Median', 'F488 Median - B488']
    """
    print("="*70)
    print("STEP 1: LOADING DATA")
    print("="*70)
    
    # Find header line
    header_line = None
    with open(gpr_file, 'r', encoding='latin1') as f:
        for i, line in enumerate(f):
            if 'Block' in line and 'Column' in line:
                header_line = i
                break
    
    if header_line is None:
        raise ValueError("Could not find header line in GPR file")
    
    # Read data - NOW KEEP Column and Row for filtering
    df = pd.read_csv(gpr_file, sep='\t', skiprows=header_line, encoding='latin1')

    if primase_name == 'T7':
        # The T7 array had a problem in its lower half: the median signal there
        # comes out close to twice the upper half's (17,907 vs 9,382 on
        # 20250821_T7_..._700_70_results_1-4.gpr), so the two halves are not
        # interchangeable. Only the upper half is used. This keeps rows 1 to 170
        # of 340, exactly half of the 180,880 spots.
        max_row = df['Row'].max()
        middle_row = max_row / 2
        df = df[df['Row'] <= middle_row]
        print(f"T7: keeping the upper half of the array, rows 1-{int(middle_row)} of {int(max_row)}")

    print(f"✓ Loaded {len(df):,} total spots")
    
    # FILTER DEFECTS if provided
    if defect_coords is not None and len(defect_coords) > 0:
        print(f"\n🔍 Filtering defected positions...")
        initial_count = len(df)
        
        # Create mask for non-defected positions
        df['_is_defected'] = df.apply(
            lambda row: (row['Column'], row['Row']) in defect_coords, 
            axis=1
        )
        
        defected_count = df['_is_defected'].sum()
        df = df[~df['_is_defected']].copy()
        df = df.drop(columns=['_is_defected'])
        
        print(f"  ✓ Removed {defected_count:,} defected spots ({100*defected_count/initial_count:.1f}%)")
        print(f"  ✓ Remaining: {len(df):,} spots")
    
    # Keep only required columns (ID and signal columns)
    columns_to_keep = ['ID', 'F488 Median', 'F488 Median - B488']
    df_filtered = df[columns_to_keep].copy()
    
    print(f"\n✓ Final dataset: {len(df_filtered):,} sequences")
    print(f"✓ Columns: {df_filtered.columns.tolist()}")
    
    return df_filtered

# ============================================================================
# STEP 2: QUALITY CHECK - CORNERS
# ============================================================================

def check_corners(df, create_plot=True, output_prefix=''):
    """
    Check if bright corners have higher signal than dark corners.
    
    Criteria:
    - Bright corners should have median > Dark corners median
    
    Args:
        df: DataFrame with raw data
        create_plot: Whether to create KDE visualization
        output_prefix: Prefix for output filename
    """
    print("\n" + "="*70)
    print("STEP 2: QUALITY CHECK - BRIGHT vs DARK CORNERS")
    print("="*70)
    
    # Extract bright and dark corners - using F488 Median (raw signal)
    bright = df[df['ID'] == 'GE_BrightCorner']['F488 Median']
    dark = df[df['ID'] == 'DarkCorner']['F488 Median']
    
    bright_median = bright.median()
    bright_min = bright.min()
    bright_max = bright.max()
    
    dark_median = dark.median()
    dark_min = dark.min()
    dark_max = dark.max()
    
    print(f"Bright corners:")
    print(f"  Count: {len(bright)}")
    print(f"  Min: {bright_min:,.0f}")
    print(f"  Median: {bright_median:,.0f}")
    print(f"  Mean ± STD: {bright.mean():,.0f} ± {bright.std():,.0f}")
    print(f"  Max: {bright_max:,.0f}")
    
    print(f"\nDark corners:")
    print(f"  Count: {len(dark)}")
    print(f"  Min: {dark_min:,.0f}")
    print(f"  Median: {dark_median:,.0f}")
    print(f"  Mean ± STD: {dark.mean():,.0f} ± {dark.std():,.0f}")
    print(f"  Max: {dark_max:,.0f}")
    
    # Create KDE visualization
    if create_plot:
        import matplotlib.pyplot as plt
        import seaborn as sns
        
        fig, ax = plt.subplots(1, 1, figsize=(12, 6))
        
        # KDE plots
        if bright_max > bright_min:
            sns.kdeplot(data=bright, ax=ax, 
                       label=f'Bright Corners (n={len(bright)})', 
                       color='#FF6B6B', linewidth=2.5, fill=True, alpha=0.3)
        else:
            ax.axvline(bright_median, color='#FF6B6B', linestyle='--', linewidth=2.5,
                      label=f'Bright (all={bright_median:,.0f})')
        
        if dark_max > dark_min:
            sns.kdeplot(data=dark, ax=ax,
                       label=f'Dark Corners (n={len(dark)})',
                       color='#4ECDC4', linewidth=2.5, fill=True, alpha=0.3)
        else:
            ax.axvline(dark_median, color='#4ECDC4', linestyle='--', linewidth=2.5,
                      label=f'Dark (all={dark_median:,.0f})')
        
        # Add median lines
        ax.axvline(bright_median, color='#FF6B6B', linestyle='--', linewidth=1.5, alpha=0.7)
        ax.axvline(dark_median, color='#4ECDC4', linestyle='--', linewidth=1.5, alpha=0.7)
        
        # Add saturation line
        ax.axvline(65535, color='red', linestyle=':', linewidth=2, alpha=0.5, label='Saturation')
        
        ax.set_xlabel('F488 Median Signal', fontsize=12)
        ax.set_ylabel('Density', fontsize=12)
        ax.set_title('Corners Distribution - Quality Check', fontsize=14)
        ax.legend(loc='best', fontsize=10)
        ax.grid(False, alpha=0.3)
        
        # Stats text
        ratio = bright_median / dark_median if dark_median > 0 else 0
        stats_text = (f'Bright: {bright_min:,.0f} - {bright_max:,.0f} (median={bright_median:,.0f})\n'
                     f'Dark: {dark_min:,.0f} - {dark_max:,.0f} (median={dark_median:,.0f})\n'
                     f'Ratio: {ratio:.2f}x')
        ax.text(0.02, 0.98, stats_text, transform=ax.transAxes,
               verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5),
               fontsize=10)
        
        plt.tight_layout()
        output_file = f'{output_prefix}corners_check.png' if output_prefix else 'corners_check.png'
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"\n📊 Corners visualization saved: {output_file}")
    
    # Check criterion
    if bright_median > dark_median:
        print(f"\n✓ PASS: Bright ({bright_median:,.0f}) > Dark ({dark_median:,.0f})")
        print(f"  Ratio: {bright_median/dark_median:.2f}x")
        return True
    else:
        print(f"\n✗ FAIL: Bright ({bright_median:,.0f}) ≤ Dark ({dark_median:,.0f})")
        return False


# ============================================================================
# STEP 3: QUALITY CHECK - CONTROL SEQUENCES
# ============================================================================

def check_controls(df, create_plot=True, output_prefix=''):
    """
    Check if control sequences are not saturated compared to overall median.
    Also analyzes CV for each individual control to assess reproducibility.
    
    Criteria:
    - Control median should not be at very high percentile (>95%)
    - CV analysis for variability check
    
    Args:
        df: DataFrame with raw data
        create_plot: Whether to create KDE visualization
        output_prefix: Prefix for output filename
    """
    print("\n" + "="*70)
    print("STEP 3: QUALITY CHECK - CONTROL SEQUENCES")
    print("="*70)
    
    # Get control sequences (not Rep, not Corner, not NaN)
    controls = df[~df['ID'].str.contains('Rep', na=False, regex=True) & 
                  ~df['ID'].str.contains('Corner', na=False, regex=True) &
                  df['ID'].notna()]
    
    # Overall control statistics
    control_median = controls['F488 Median'].median()
    control_mean = controls['F488 Median'].mean()
    control_std = controls['F488 Median'].std()
    control_min = controls['F488 Median'].min()
    control_max = controls['F488 Median'].max()
    
    print(f"Control sequences:")
    print(f"  Count: {len(controls)}")
    print(f"  Unique controls: {len(controls['ID'].unique())}")
    print(f"  Min signal: {control_min:,.0f}")
    print(f"  Median signal: {control_median:,.0f}")
    print(f"  Mean signal: {control_mean:,.0f}")
    print(f"  Max signal: {control_max:,.0f}")
    print(f"  STD: {control_std:,.0f}")
    
    # Check saturation
    saturation_rate = (controls['F488 Median'] == 65535).sum() / len(controls) * 100
    print(f"\nControl saturation:")
    print(f"  Saturated (65535): {(controls['F488 Median'] == 65535).sum()}")
    print(f"  Saturation rate: {saturation_rate:.1f}%")
    
    # === NEW: CV Analysis Per Individual Control ===
    print("\n" + "="*70)
    print("CV ANALYSIS - INDIVIDUAL CONTROLS")
    print("="*70)
    
    # Calculate CV for each unique control
    unique_controls = controls['ID'].unique()
    cv_data = []
    
    for control_id in unique_controls:
        control_values = controls[controls['ID'] == control_id]['F488 Median']
        if len(control_values) > 1:
            mean_val = control_values.mean()
            std_val = control_values.std()
            cv_val = (std_val / mean_val * 100) if mean_val > 0 else 0
            cv_data.append({
                'id': control_id,
                'n': len(control_values),
                'mean': mean_val,
                'std': std_val,
                'cv': cv_val
            })
    
    cv_df = pd.DataFrame(cv_data)
    
    if len(cv_df) > 0:
        print(f"\nTotal unique controls analyzed: {len(cv_df)}")
        print(f"\nCV Statistics:")
        print(f"  Min CV: {cv_df['cv'].min():.1f}%")
        print(f"  Median CV: {cv_df['cv'].median():.1f}%")
        print(f"  Mean CV: {cv_df['cv'].mean():.1f}%")
        print(f"  Max CV: {cv_df['cv'].max():.1f}%")
        
        print(f"\nCV Distribution:")
        print(f"  CV < 10%:  {(cv_df['cv'] < 10).sum()} controls ({(cv_df['cv'] < 10).sum()/len(cv_df)*100:.0f}%)")
        print(f"  CV 10-20%: {((cv_df['cv'] >= 10) & (cv_df['cv'] < 20)).sum()} controls ({((cv_df['cv'] >= 10) & (cv_df['cv'] < 20)).sum()/len(cv_df)*100:.0f}%)")
        print(f"  CV 20-30%: {((cv_df['cv'] >= 20) & (cv_df['cv'] < 30)).sum()} controls ({((cv_df['cv'] >= 20) & (cv_df['cv'] < 30)).sum()/len(cv_df)*100:.0f}%)")
        print(f"  CV > 30%:  {(cv_df['cv'] > 30).sum()} controls ({(cv_df['cv'] > 30).sum()/len(cv_df)*100:.0f}%)")
        
        # Classify control types
        cv_df['type'] = 'Unknown'
        cv_df.loc[cv_df['id'].str.contains('\\(-\\)', na=False, regex=True), 'type'] = 'Negative'
        cv_df.loc[cv_df['id'].str.contains('\\(\\+\\)', na=False, regex=True), 'type'] = 'Positive'
        cv_df.loc[cv_df['id'].str.contains('ERCC-', na=False), 'type'] = 'ERCC Spike-in'
        cv_df.loc[cv_df['id'].str.contains('ETG', na=False), 'type'] = 'Empty/Target'
        cv_df.loc[cv_df['id'].str.contains('DCP', na=False), 'type'] = 'DCP'
        
        print(f"\nControls by type:")
        for ctype in cv_df['type'].unique():
            type_df = cv_df[cv_df['type'] == ctype]
            print(f"  {ctype}: {len(type_df)} controls, median CV={type_df['cv'].median():.1f}%")
        
        # Show problematic controls
        high_cv = cv_df[cv_df['cv'] > 20].sort_values('cv', ascending=False)
        if len(high_cv) > 0:
            print(f"\n⚠ Controls with CV > 20% (potentially problematic):")
            for _, row in high_cv.head(10).iterrows():
                print(f"  • {row['id']}: CV={row['cv']:.1f}% (n={row['n']}, mean={row['mean']:.0f})")
        else:
            print(f"\n✓ No controls with CV > 20%")
        
        # Overall verdict on reproducibility
        median_cv = cv_df['cv'].median()
        high_cv_count = (cv_df['cv'] > 20).sum()
        
        print(f"\n" + "="*70)
        print("REPRODUCIBILITY VERDICT:")
        print("="*70)
        if median_cv < 15 and high_cv_count < len(cv_df) * 0.2:
            print(f"✓ EXCELLENT: Array reproducibility is very good")
            print(f"  Median CV = {median_cv:.1f}%")
            print(f"  Only {high_cv_count}/{len(cv_df)} controls have CV > 20%")
        elif median_cv < 20:
            print(f"⚠ ACCEPTABLE: Array reproducibility is OK but not perfect")
            print(f"  Median CV = {median_cv:.1f}%")
            print(f"  {high_cv_count}/{len(cv_df)} controls have CV > 20%")
        else:
            print(f"✗ PROBLEMATIC: Array reproducibility is concerning")
            print(f"  Median CV = {median_cv:.1f}%")
            print(f"  {high_cv_count}/{len(cv_df)} controls have CV > 20%")
    
    # Create KDE visualization
    if create_plot:
        import matplotlib.pyplot as plt
        import seaborn as sns
        
        fig = plt.figure(figsize=(18, 14))
        gs = fig.add_gridspec(3, 3, hspace=0.35, wspace=0.3)
        
        # Row 1: CV histogram and scatter
        if len(cv_df) > 0:
            ax1 = fig.add_subplot(gs[0, :2])
            ax2 = fig.add_subplot(gs[0, 2])
            
            # CV histogram
            ax1.hist(cv_df['cv'], bins=20, color='#95E1D3', edgecolor='black', alpha=0.7)
            ax1.axvline(cv_df['cv'].median(), color='red', linestyle='--', linewidth=2,
                       label=f'Median: {cv_df["cv"].median():.1f}%')
            ax1.axvline(10, color='green', linestyle=':', linewidth=1.5, alpha=0.5, label='CV=10%')
            ax1.axvline(20, color='orange', linestyle=':', linewidth=1.5, alpha=0.5, label='CV=20%')
            ax1.set_xlabel('CV (%)', fontsize=12)
            ax1.set_ylabel('Number of Controls', fontsize=12)
            ax1.set_title('CV Distribution Across All Controls', fontsize=14)
            ax1.legend(loc='best', fontsize=10)
            ax1.grid(False, alpha=0.3, axis='y')
            
            # CV quality bands
            cv_quality = f"CV Quality:\n"
            cv_quality += f"✓ Excellent (<10%): {(cv_df['cv'] < 10).sum()}\n"
            cv_quality += f"✓ Good (10-20%): {((cv_df['cv'] >= 10) & (cv_df['cv'] < 20)).sum()}\n"
            cv_quality += f"⚠ Fair (20-30%): {((cv_df['cv'] >= 20) & (cv_df['cv'] < 30)).sum()}\n"
            cv_quality += f"✗ Poor (>30%): {(cv_df['cv'] > 30).sum()}"
            ax1.text(0.98, 0.98, cv_quality, transform=ax1.transAxes,
                    verticalalignment='top', horizontalalignment='right',
                    bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.7),
                    fontsize=9, family='monospace')
            
            # CV by control type
            type_colors = {'Negative': '#FF6B6B', 'Positive': '#4ECDC4', 
                          'ERCC Spike-in': '#F38181', 'Empty/Target': '#95E1D3', 
                          'DCP': '#EAFFD0', 'Unknown': '#CCCCCC'}
            
            for ctype in cv_df['type'].unique():
                type_data = cv_df[cv_df['type'] == ctype]
                ax2.scatter(type_data['mean'], type_data['cv'], 
                           label=f'{ctype} (n={len(type_data)})',
                           color=type_colors.get(ctype, '#CCCCCC'),
                           alpha=0.6, s=80, edgecolors='black', linewidth=0.5)
            
            ax2.axhline(10, color='green', linestyle=':', linewidth=1, alpha=0.5)
            ax2.axhline(20, color='orange', linestyle=':', linewidth=1, alpha=0.5)
            ax2.set_xlabel('Mean Signal', fontsize=12)
            ax2.set_ylabel('CV (%)', fontsize=12)
            ax2.set_title('CV vs Mean Signal by Control Type', fontsize=14)
            ax2.legend(loc='best', fontsize=8)
            ax2.grid(False, alpha=0.3)
            
            # Row 2: Control type summary
            ax3 = fig.add_subplot(gs[1, :])
            
            type_summary = cv_df.groupby('type').agg({
                'cv': ['count', 'median', 'mean', 'min', 'max']
            }).reset_index()
            type_summary.columns = ['Type', 'Count', 'Median CV', 'Mean CV', 'Min CV', 'Max CV']
            type_summary = type_summary.sort_values('Median CV')
            
            y_pos = np.arange(len(type_summary))
            ax3.barh(y_pos, type_summary['Median CV'], color='#95E1D3', alpha=0.7, edgecolor='black')
            
            for i, (idx, row) in enumerate(type_summary.iterrows()):
                ax3.text(row['Median CV'] + 0.5, i, 
                        f"{row['Median CV']:.1f}% (n={int(row['Count'])})",
                        va='center', fontsize=10)
            
            ax3.set_yticks(y_pos)
            ax3.set_yticklabels(type_summary['Type'])
            ax3.set_xlabel('Median CV (%)', fontsize=12)
            ax3.set_title('Reproducibility by Control Type (Lower is Better)', fontsize=14)
            ax3.axvline(10, color='green', linestyle=':', linewidth=1.5, alpha=0.5, label='Excellent (<10%)')
            ax3.axvline(20, color='orange', linestyle=':', linewidth=1.5, alpha=0.5, label='Good (10-20%)')
            ax3.legend(loc='best')
            ax3.grid(False, alpha=0.3, axis='x')
            
            # Row 3: Negative vs Positive Distribution Comparison
            ax4 = fig.add_subplot(gs[2, :])
            
            # Get actual control signal data
            negative_controls = cv_df[cv_df['type'] == 'Negative']
            positive_controls = cv_df[cv_df['type'] == 'Positive']
            
            if len(negative_controls) > 0 and len(positive_controls) > 0:
                # Get all replicates for each control type
                neg_signals = []
                pos_signals = []
                
                for ctrl_id in negative_controls['id']:
                    ctrl_data = controls[controls['ID'] == ctrl_id]['F488 Median']
                    neg_signals.extend(ctrl_data.tolist())
                
                for ctrl_id in positive_controls['id']:
                    ctrl_data = controls[controls['ID'] == ctrl_id]['F488 Median']
                    pos_signals.extend(ctrl_data.tolist())
                
                # Plot distributions
                if len(neg_signals) > 0:
                    sns.kdeplot(data=neg_signals, ax=ax4, 
                               label=f'Negative Controls (n={len(negative_controls)} controls, {len(neg_signals)} measurements)',
                               color='#FF6B6B', linewidth=2.5, fill=True, alpha=0.3)
                    ax4.axvline(np.mean(neg_signals), color='#FF6B6B', linestyle='--', 
                               linewidth=2, alpha=0.7, label=f'Negative Mean: {np.mean(neg_signals):,.0f}')
                
                if len(pos_signals) > 0:
                    sns.kdeplot(data=pos_signals, ax=ax4,
                               label=f'Positive Controls (n={len(positive_controls)} controls, {len(pos_signals)} measurements)',
                               color='#4ECDC4', linewidth=2.5, fill=True, alpha=0.3)
                    ax4.axvline(np.mean(pos_signals), color='#4ECDC4', linestyle='--',
                               linewidth=2, alpha=0.7, label=f'Positive Mean: {np.mean(pos_signals):,.0f}')
                
                ax4.set_xlabel('F488 Median Signal', fontsize=12)
                ax4.set_ylabel('Density', fontsize=12)
                ax4.set_title('Signal Distribution: Negative vs Positive Controls', fontsize=14)
                ax4.legend(loc='best', fontsize=10)
                ax4.grid(False, alpha=0.3)
                
                # Add statistics box
                if len(neg_signals) > 0 and len(pos_signals) > 0:
                    ratio = np.mean(pos_signals) / np.mean(neg_signals) if np.mean(neg_signals) > 0 else 0
                    stats_text = (f'Negative:\n'
                                f'  Mean: {np.mean(neg_signals):,.0f}\n'
                                f'  STD: {np.std(neg_signals):,.0f}\n'
                                f'Positive:\n'
                                f'  Mean: {np.mean(pos_signals):,.0f}\n'
                                f'  STD: {np.std(pos_signals):,.0f}\n'
                                f'Ratio (Pos/Neg): {ratio:.2f}x')
                    ax4.text(0.02, 0.98, stats_text, transform=ax4.transAxes,
                            verticalalignment='top',
                            bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8),
                            fontsize=9, family='monospace')
            else:
                ax4.text(0.5, 0.5, 'Insufficient data for Negative vs Positive comparison',
                        transform=ax4.transAxes, ha='center', va='center',
                        fontsize=12, style='italic')
        
        output_file = f'{output_prefix}controls_check.png' if output_prefix else 'controls_check.png'
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"\n📊 Controls visualization saved: {output_file}")
    
    # === FINAL VERDICT - CONTROL-FOCUSED CRITERIA ===
    print("\n" + "="*70)
    print("FINAL QC VERDICT - CONTROLS")
    print("="*70)
    
    # Criteria 1: Individual control stability (CV-based)
    if len(cv_df) > 0:
        median_cv = cv_df['cv'].median()
        max_cv = cv_df['cv'].max()
        high_cv_count = (cv_df['cv'] > 30).sum()
        high_cv_pct = 100 * high_cv_count / len(cv_df)
        
        print(f"\n1. Individual Control Stability (CV-based):")
        print(f"   Median CV: {median_cv:.1f}%")
        print(f"   Max CV: {max_cv:.1f}%")
        print(f"   Controls with CV > 30%: {high_cv_count}/{len(cv_df)} ({high_cv_pct:.0f}%)")
        
        # CV criteria
        median_cv_ok = median_cv < 20
        extreme_cv_ok = (cv_df['cv'] > 30).sum() < len(cv_df) * 0.1  # Less than 10% can be problematic
        
        cv_ok = median_cv_ok and extreme_cv_ok
        
        if cv_ok:
            print(f"   ✓ PASS: Controls are stable")
            if median_cv < 10:
                print(f"      - Median CV < 10%: Excellent stability!")
            elif median_cv < 15:
                print(f"      - Median CV < 15%: Very good stability")
            else:
                print(f"      - Median CV < 20%: Good stability")
        else:
            print(f"   ✗ FAIL: Control stability issues")
            if not median_cv_ok:
                print(f"      - Median CV ≥ 20%: High variability across controls")
            if not extreme_cv_ok:
                print(f"      - Too many controls with CV > 30%: {high_cv_count} controls")
    else:
        cv_ok = False
        print(f"\n1. Individual Control Stability: UNAVAILABLE")
    
    # Criteria 2: Saturation check
    saturation_rate = (controls['F488 Median'] == 65535).sum() / len(controls) * 100
    saturation_ok = saturation_rate < 10  # Stricter: < 10% instead of 50%
    
    print(f"\n2. Saturation Check:")
    print(f"   Saturated controls: {saturation_rate:.1f}%")
    if saturation_ok:
        print(f"   ✓ PASS: < 10% saturated")
    else:
        print(f"   ✗ FAIL: ≥ 10% saturated (controls are saturated!)")
    
    # Criteria 3: Logic Check - Positive vs Negative controls
    pos_mean = None
    neg_mean = None
    
    if len(cv_df) > 0:
        # Separate control types
        negative_controls = cv_df[cv_df['type'] == 'Negative']
        positive_controls = cv_df[cv_df['type'] == 'Positive']
        
        if len(negative_controls) > 0 and len(positive_controls) > 0:
            neg_mean = negative_controls['mean'].mean()
            pos_mean = positive_controls['mean'].mean()
            
            logic_ok = pos_mean > neg_mean
            ratio = pos_mean / neg_mean if neg_mean > 0 else 0
            
            print(f"\n3. Logic Check - Positive vs Negative:")
            print(f"   Negative control mean: {neg_mean:,.0f}")
            print(f"   Positive control mean: {pos_mean:,.0f}")
            print(f"   Ratio (Pos/Neg): {ratio:.2f}x")
            
            if logic_ok:
                print(f"   ✓ PASS: Positive > Negative")
                if ratio > 2:
                    print(f"      - Excellent separation ({ratio:.1f}x)")
                elif ratio > 1.5:
                    print(f"      - Good separation ({ratio:.1f}x)")
                else:
                    print(f"      - Minimal separation ({ratio:.1f}x)")
            else:
                print(f"   ✗ FAIL: Negative ≥ Positive (logic error!)")
        else:
            logic_ok = True  # If we don't have both types, skip this check
            print(f"\n3. Logic Check - Positive vs Negative: SKIPPED")
            if len(negative_controls) == 0:
                print(f"   No negative controls found")
            if len(positive_controls) == 0:
                print(f"   No positive controls found")
    else:
        logic_ok = True
        print(f"\n3. Logic Check: UNAVAILABLE")
    
    # Overall verdict
    print(f"\n" + "="*70)
    all_pass = cv_ok and saturation_ok and logic_ok
    
    if all_pass:
        print("✓ OVERALL: PASS - All control QC criteria met")
        print("="*70)
        return True, pos_mean, neg_mean, cv_df
    else:
        failed_criteria = []
        if not cv_ok:
            failed_criteria.append("Control stability")
        if not saturation_ok:
            failed_criteria.append("Saturation")
        if not logic_ok:
            failed_criteria.append("Positive/Negative logic")
        
        print(f"✗ OVERALL: FAIL - Issues detected: {', '.join(failed_criteria)}")
        print("="*70)
        return False, pos_mean, neg_mean, cv_df


# ============================================================================
# STEP 3.5: CHECK SATURATION RATE
# ============================================================================

def check_saturation(df, max_saturation_percent=30, create_plot=True, output_prefix=''):
    """
    Check if the saturation rate is acceptable.
    
    Criteria:
    - Less than max_saturation_percent of target sequences should be saturated
    - 75th percentile should not be saturated (ensures <25% saturation in upper range)
    
    Args:
        df: DataFrame with raw data
        max_saturation_percent: Maximum allowed saturation percentage (default: 30)
        create_plot: Whether to create KDE visualization
        output_prefix: Prefix for output filename
    
    Returns:
        bool: True if saturation is acceptable, False otherwise
    """
    print("\n" + "="*70)
    print("STEP 3.5: CHECK SATURATION RATE")
    print("="*70)
    
    # Get only target sequences (with Rep pattern)
    target_seqs = df[df['ID'].str.contains('Rep', na=False, regex=True)]
    
    if len(target_seqs) == 0:
        print("⚠️ No target sequences found")
        # The caller unpacks (passed, stats); a bare True raised TypeError here.
        return True, {}
    
    # Count saturated measurements (F488 Median = 65535)
    saturated_count = (target_seqs['F488 Median'] == 65535).sum()
    total_count = len(target_seqs)
    saturation_rate = 100 * saturated_count / total_count
    
    print(f"Target sequences (individual replicates):")
    print(f"  Total measurements: {total_count:,}")
    print(f"  Saturated (65535): {saturated_count:,}")
    print(f"  Saturation rate: {saturation_rate:.1f}%")
    print(f"  Threshold: {max_saturation_percent}%")
    
    # Distribution of saturation
    percentiles = [25, 50, 75, 90, 95]
    print(f"\nSignal distribution:")
    print(f"  Min: {target_seqs['F488 Median'].min():,.0f}")
    for p in percentiles:
        val = target_seqs['F488 Median'].quantile(p/100)
        status = " ⚠️ SATURATED!" if val == 65535 else ""
        print(f"  {p}th percentile: {val:,.0f}{status}")
    print(f"  Max: {target_seqs['F488 Median'].max():,.0f}")
    
    # Check criteria
    tests_passed = []
    tests_failed = []
    
    # Test 1: Overall saturation rate
    if saturation_rate <= max_saturation_percent:
        tests_passed.append(f"Saturation rate ({saturation_rate:.1f}%) ≤ {max_saturation_percent}%")
    else:
        tests_failed.append(f"Saturation rate ({saturation_rate:.1f}%) > {max_saturation_percent}%")
    
    # Test 2: 75th percentile should not be saturated
    p75 = target_seqs['F488 Median'].quantile(0.75)
    if p75 < 65535:
        tests_passed.append(f"75th percentile ({p75:,.0f}) < 65535 (not saturated)")
    else:
        tests_failed.append(f"75th percentile = 65535 (>25% of data is saturated!)")
    
    # Print results
    print("\nSaturation checks:")
    for test in tests_passed:
        print(f"  ✓ {test}")
    for test in tests_failed:
        print(f"  ✗ {test}")
    
    # Create KDE visualization
    if create_plot:
        import matplotlib.pyplot as plt
        import seaborn as sns
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
        
        # Left plot: Full KDE distribution
        # Filter out saturated for better KDE (but show them separately)
        non_saturated = target_seqs[target_seqs['F488 Median'] < 65535]['F488 Median']
        saturated = target_seqs[target_seqs['F488 Median'] == 65535]
        
        if len(non_saturated) > 0:
            sns.kdeplot(data=non_saturated, ax=ax1,
                       label=f'Non-saturated (n={len(non_saturated):,})',
                       color='#4ECDC4', linewidth=2.5, fill=True, alpha=0.3)
        
        # Add percentile lines
        for p in [25, 50, 75, 95]:
            val = target_seqs['F488 Median'].quantile(p/100)
            if val < 65535:
                ax1.axvline(val, color='gray', linestyle='--', linewidth=1, alpha=0.5,
                           label=f'{p}th: {val:,.0f}')
        
        # Add saturation line and bar
        ax1.axvline(65535, color='red', linestyle=':', linewidth=2.5, alpha=0.7, label='Saturation')
        
        # Show saturated count as text
        if saturated_count > 0:
            sat_text = f'{saturated_count:,} saturated\n({saturation_rate:.1f}%)'
            ax1.text(0.98, 0.98, sat_text, transform=ax1.transAxes,
                    verticalalignment='top', horizontalalignment='right',
                    bbox=dict(boxstyle='round', facecolor='#FF6B6B', alpha=0.7),
                    fontsize=11, color='white')
        
        ax1.set_xlabel('F488 Median Signal', fontsize=12)
        ax1.set_ylabel('Density', fontsize=12)
        ax1.set_title('Signal Distribution - All Target Sequences', fontsize=14)
        ax1.legend(loc='upper left', fontsize=9)
        ax1.grid(False, alpha=0.3)
        
        # Right plot: Histogram with saturation threshold
        bins = 50
        ax2.hist(target_seqs['F488 Median'], bins=bins, color='#4ECDC4', alpha=0.6, edgecolor='black')
        ax2.axvline(65535, color='red', linestyle=':', linewidth=2.5, alpha=0.7, label='Saturation')
        ax2.axvline(p75, color='orange', linestyle='--', linewidth=2, alpha=0.7,
                   label=f'75th percentile: {p75:,.0f}')
        
        ax2.set_xlabel('F488 Median Signal', fontsize=12)
        ax2.set_ylabel('Count', fontsize=12)
        ax2.set_title('Signal Distribution - Histogram', fontsize=14)
        ax2.legend(loc='best', fontsize=10)
        ax2.grid(False, alpha=0.3, axis='y')
        
        # Add test results text
        test_results = "SATURATION CHECKS:\n"
        for test in tests_passed:
            test_results += f"✓ {test}\n"
        for test in tests_failed:
            test_results += f"✗ {test}\n"
        
        color = 'lightgreen' if len(tests_failed) == 0 else 'lightcoral'
        ax2.text(0.02, 0.98, test_results.strip(), transform=ax2.transAxes,
                verticalalignment='top', bbox=dict(boxstyle='round', facecolor=color, alpha=0.7),
                fontsize=9, family='monospace')
        
        plt.tight_layout()
        output_file = f'{output_prefix}saturation_check.png' if output_prefix else 'saturation_check.png'
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"\n📊 Saturation visualization saved: {output_file}")
    
    # Collect statistics for summary
    saturation_stats = {
        'Total Measurements': total_count,
        'Saturated Count': saturated_count,
        'Saturation Rate (%)': saturation_rate,
        'Min Signal': target_seqs['F488 Median'].min(),
        '25th Percentile': target_seqs['F488 Median'].quantile(0.25),
        'Median Signal': target_seqs['F488 Median'].median(),
        '75th Percentile': target_seqs['F488 Median'].quantile(0.75),
        '95th Percentile': target_seqs['F488 Median'].quantile(0.95),
        'Max Signal': target_seqs['F488 Median'].max()
    }
    
    # Pass only if all tests pass
    if len(tests_failed) == 0:
        print(f"\n✓ PASS: All saturation checks passed")
        return True, saturation_stats
    else:
        print(f"\n✗ FAIL: {len(tests_failed)} check(s) failed")
        print(f"  → This gain has too much saturation")
        return False, saturation_stats


# ============================================================================
# STEP 4: AGGREGATE REPLICATES
# ============================================================================

def aggregate_replicates(df):
    """
    Aggregate 6 replicates (Rep1-Rep6) into single sequence.
    
    For each base sequence:
    - median_of_medians: median of F488 Median across replicates
    - std_of_medians: standard deviation of F488 Median across replicates
    """
    print("\n" + "="*70)
    print("STEP 4: AGGREGATE REPLICATES")
    print("="*70)
    
    # Filter to only sequences with Rep pattern
    df_reps = df[df['ID'].str.contains(r'_Rep\d+$', na=False, regex=True)].copy()
    
    # Extract base sequence (remove _RepX)
    df_reps['base_seq'] = df_reps['ID'].str.replace(r'_Rep\d+$', '', regex=True)
    
    print(f"Sequences with replicates: {len(df_reps):,}")
    print(f"Unique base sequences: {df_reps['base_seq'].nunique():,}")
    
    # Aggregate by base sequence - using F488 Median
    print("\nAggregating replicates...")
    aggregated = df_reps.groupby('base_seq').agg({
        'F488 Median': ['median', 'std', 'count']
    }).reset_index()
    
    # Flatten column names
    aggregated.columns = ['ID', 'median_of_medians', 'std_of_medians', 'replicate_count']
    
    print(f"✓ Aggregated to {len(aggregated):,} unique sequences")
    print(f"\nReplicate count distribution:")
    print(aggregated['replicate_count'].value_counts().sort_index())
    aggregated = aggregated[aggregated['replicate_count'] >= 3]
    print(f"\nAfter filtering for ≥3 replicates: {len(aggregated):,} sequences remain")
    print(f"\nAggregated statistics:")
    print(f"  Median of medians: {aggregated['median_of_medians'].median():,.0f}")
    print(f"  Mean of std: {aggregated['std_of_medians'].mean():,.0f}")
    print(f"  Sequences with NaN std: {aggregated['std_of_medians'].isna().sum()}")
    
    return aggregated


# ============================================================================
# STEP 5: FILTER OUTLIERS
# ============================================================================

def filter_outliers(df, median_percentile=95, std_percentile=90):
    """
    Filter outliers based on percentiles (OR logic).
    
    Remove sequences where:
    - median_of_medians > median_percentile OR
    - std_of_medians > std_percentile
    
    Args:
        median_percentile: percentile threshold for median (default: 95)
        std_percentile: percentile threshold for std (default: 90)
    """
    print("\n" + "="*70)
    print("STEP 5: FILTER OUTLIERS")
    print("="*70)
    
    initial_count = len(df)
    
    # Calculate thresholds
    median_threshold = np.percentile(df['median_of_medians'], median_percentile)
    std_threshold = np.percentile(df['std_of_medians'].dropna(), std_percentile)
    
    print(f"Filtering criteria (OR logic):")
    print(f"  median_of_medians > {median_percentile}th percentile ({median_threshold:,.0f})")
    print(f"  std_of_medians > {std_percentile}th percentile ({std_threshold:,.0f})")
    
    # Apply filters
    median_outliers = df['median_of_medians'] > median_threshold
    std_outliers = df['std_of_medians'] > std_threshold
    
    print(f"\nOutliers found:")
    print(f"  By median: {median_outliers.sum():,} ({100*median_outliers.sum()/len(df):.1f}%)")
    print(f"  By std: {std_outliers.sum():,} ({100*std_outliers.sum()/len(df):.1f}%)")
    print(f"  Total (OR): {(median_outliers | std_outliers).sum():,} ({100*(median_outliers | std_outliers).sum()/len(df):.1f}%)")
    
    # Filter
    df_filtered = df[~(median_outliers | std_outliers)].copy()
    
    print(f"\nFiltering results:")
    print(f"  Initial sequences: {initial_count:,}")
    print(f"  After filtering: {len(df_filtered):,}")
    print(f"  Removed: {initial_count - len(df_filtered):,} ({100*(initial_count - len(df_filtered))/initial_count:.1f}%)")
    
    return df_filtered


# ============================================================================
# STEP 5+: COMPARE FILTERING STRATEGIES
# ============================================================================

def compare_filtering_strategies(df_agg, output_prefix='', pos_mean=None, neg_mean=None):
    """
    Compare filtering strategies: with vs without 95th percentile median filtering.
    Tests impact on distribution normality.
    
    Args:
        df_agg: Aggregated DataFrame
        output_prefix: Prefix for output files
        pos_mean: Mean signal of positive controls (optional)
        neg_mean: Mean signal of negative controls (optional)
    
    Returns:
        dict: Dictionary with filtered DataFrames for each strategy
    """
    print("\n" + "="*70)
    print("STEP 5+: COMPARISON - FILTERING STRATEGIES")
    print("="*70)
    
    print("\nComparing 3 strategies:")
    print("  1. No filtering (baseline)")
    print("  2. STD filtering only (90th percentile)")
    print("  3. STD + Median filtering (90th + 95th percentiles)")
    
    # Strategy 1: No filtering
    df_no_filter = df_agg.copy()
    
    # Strategy 2: STD only
    std_threshold = np.percentile(df_agg['std_of_medians'], 90)
    std_outliers = df_agg['std_of_medians'] > std_threshold
    df_std_only = df_agg[~std_outliers].copy()
    
    # Strategy 3: STD + Median
    median_threshold = np.percentile(df_agg['median_of_medians'], 95)
    median_outliers = df_agg['median_of_medians'] > median_threshold
    combined_outliers = std_outliers | median_outliers
    df_combined = df_agg[~combined_outliers].copy()
    
    # Print statistics
    print("\n" + "="*70)
    print("STATISTICS COMPARISON")
    print("="*70)
    
    strategies = {
        'No filtering': df_no_filter,
        'STD only': df_std_only,
        'STD + Median': df_combined
    }
    
    print(f"\n{'Strategy':<20} {'Count':>10} {'Removed':>15} {'Median':>12} {'Mean':>12} {'STD':>12} {'CV':>10}")
    print("-"*95)
    
    cv_results = {}
    for name, df_strat in strategies.items():
        removed = len(df_agg) - len(df_strat)
        removed_pct = 100 * removed / len(df_agg)
        median_val = df_strat['median_of_medians'].median()
        mean_val = df_strat['median_of_medians'].mean()
        std_val = df_strat['median_of_medians'].std()
        cv_val = (std_val / mean_val * 100) if mean_val > 0 else 0
        cv_results[name] = cv_val
        
        print(f"{name:<20} {len(df_strat):>10,} {removed:>6,} ({removed_pct:>4.1f}%) "
              f"{median_val:>12.0f} {mean_val:>12.0f} {std_val:>12.0f} {cv_val:>9.1f}%")
    
    # CV comparison analysis
    print("\n" + "="*70)
    print("CV COMPARISON (Lower CV = More Stable)")
    print("="*70)
    
    baseline_cv = cv_results['No filtering']
    std_cv = cv_results['STD only']
    combined_cv = cv_results['STD + Median']
    
    print(f"\nBaseline CV (no filtering): {baseline_cv:.1f}%")
    print(f"After STD filtering: {std_cv:.1f}% (change: {std_cv - baseline_cv:+.1f}%)")
    print(f"After STD + Median filtering: {combined_cv:.1f}% (change: {combined_cv - baseline_cv:+.1f}%)")
    
    # Determine most stable
    most_stable = min(cv_results, key=cv_results.get)
    print(f"\nMost stable: {most_stable} (CV = {cv_results[most_stable]:.1f}%)")
    
    if std_cv < baseline_cv:
        improvement = baseline_cv - std_cv
        print(f"\n✓ STD filtering IMPROVES stability by {improvement:.1f}% (CV reduction)")
    else:
        worsening = std_cv - baseline_cv
        print(f"\n⚠ STD filtering REDUCES stability by {worsening:.1f}% (CV increase)")
    
    if combined_cv < std_cv:
        improvement = std_cv - combined_cv
        print(f"✓ Adding median filtering IMPROVES stability by {improvement:.1f}%")
    else:
        worsening = combined_cv - std_cv
        print(f"⚠ Adding median filtering REDUCES stability by {worsening:.1f}%")
    
    # Normality tests
    print("\n" + "="*70)
    print("NORMALITY TESTS (Shapiro-Wilk)")
    print("="*70)
    print("\nNote: p-value > 0.05 suggests data is normally distributed")
    print(f"\n{'Strategy':<20} {'Statistic':>12} {'p-value':>12} {'Interpretation':<20}")
    print("-"*70)
    
    from scipy import stats
    
    normality_results = {}
    for name, df_strat in strategies.items():
        # Sample if too large (Shapiro-Wilk has limit of 5000)
        data = df_strat['median_of_medians'].values
        if len(data) > 5000:
            data = np.random.RandomState(42).choice(data, 5000, replace=False)
        
        stat, p_value = stats.shapiro(data)
        interpretation = "Normal ✓" if p_value > 0.05 else "Not normal ✗"
        print(f"{name:<20} {stat:>12.6f} {p_value:>12.6f} {interpretation:<20}")
        normality_results[name] = p_value
    
    # Create comprehensive visualization
    import matplotlib.pyplot as plt
    import seaborn as sns
    
    fig = plt.figure(figsize=(20, 15))
    gs = fig.add_gridspec(4, 3, hspace=0.35, wspace=0.3)
    
    colors = {'No filtering': '#FF6B6B', 'STD only': '#4ECDC4', 'STD + Median': '#95E1D3'}
    
    # Row 1: Histograms
    for i, (name, df_strat) in enumerate(strategies.items()):
        ax = fig.add_subplot(gs[0, i])
        data = df_strat['median_of_medians']
        
        ax.hist(data, bins=50, color=colors[name], alpha=0.7, edgecolor='black')
        ax.axvline(data.median(), color='red', linestyle='--', linewidth=2, 
                   label=f'Median: {data.median():.0f}')
        ax.axvline(data.mean(), color='blue', linestyle='--', linewidth=2,
                   label=f'Mean: {data.mean():.0f}')
        
        if pos_mean is not None:
            ax.axvline(pos_mean, color='green', linestyle='--', linewidth=1.5, 
                      alpha=0.7, label=f'Pos Ctrl: {pos_mean:,.0f}')
        if neg_mean is not None:
            ax.axvline(neg_mean, color='darkred', linestyle='--', linewidth=1.5, 
                      alpha=0.7, label=f'Neg Ctrl: {neg_mean:,.0f}')
        
        ax.set_xlabel('Median of Medians', fontsize=11)
        ax.set_ylabel('Count', fontsize=11)
        ax.set_title(f'{name}\n(n={len(df_strat):,})', fontsize=12)
        ax.legend(loc='best', fontsize=9)
        ax.grid(False, alpha=0.3, axis='y')
        
        # Add statistics text including CV
        cv_val = (data.std() / data.mean() * 100) if data.mean() > 0 else 0
        stats_text = f'Median: {data.median():.0f}\nMean: {data.mean():.0f}\nSTD: {data.std():.0f}\nCV: {cv_val:.1f}%'
        ax.text(0.98, 0.98, stats_text, transform=ax.transAxes,
               verticalalignment='top', horizontalalignment='right',
               bbox=dict(boxstyle='round', facecolor='white', alpha=0.8),
               fontsize=9)
    
    # Row 2: Q-Q plots (normality check)
    for i, (name, df_strat) in enumerate(strategies.items()):
        ax = fig.add_subplot(gs[1, i])
        data = df_strat['median_of_medians']
        
        # Sample if too large
        if len(data) > 5000:
            data_sample = np.random.RandomState(42).choice(data, 5000, replace=False)
        else:
            data_sample = data

        stats.probplot(data_sample, dist="norm", plot=ax)
        ax.set_title(f'Q-Q Plot: {name}', fontsize=12)
        ax.grid(False, alpha=0.3)
        
        # Shapiro-Wilk test
        stat_val, p_value = stats.shapiro(data_sample)
        result = "Normal ✓" if p_value > 0.05 else "Not Normal ✗"
        color_text = 'lightgreen' if p_value > 0.05 else 'lightcoral'
        
        test_text = f'Shapiro-Wilk:\np = {p_value:.4f}\n{result}'
        ax.text(0.02, 0.98, test_text, transform=ax.transAxes,
               verticalalignment='top',
               bbox=dict(boxstyle='round', facecolor=color_text, alpha=0.7),
               fontsize=9)
    
    # Row 3: KDE comparison (all three overlaid) + CV bar chart
    ax_kde = fig.add_subplot(gs[2, :2])
    
    for name, df_strat in strategies.items():
        sns.kdeplot(data=df_strat['median_of_medians'], ax=ax_kde,
                   label=f'{name} (n={len(df_strat):,})',
                   color=colors[name], linewidth=2.5, fill=True, alpha=0.3)
    
    # Add control reference lines if provided
    if pos_mean is not None:
        ax_kde.axvline(pos_mean, color='green', linestyle='--', linewidth=2, 
                      alpha=0.7, label=f'Positive Control: {pos_mean:,.0f}')
    if neg_mean is not None:
        ax_kde.axvline(neg_mean, color='red', linestyle='--', linewidth=2, 
                      alpha=0.7, label=f'Negative Control: {neg_mean:,.0f}')
    
    ax_kde.set_xlabel('Median of Medians', fontsize=12)
    ax_kde.set_ylabel('Density', fontsize=12)
    ax_kde.set_title('Distribution Comparison - All Strategies', fontsize=14)
    ax_kde.legend(loc='best', fontsize=11)
    ax_kde.grid(False, alpha=0.3)
    
    # Row 3: CV comparison bar chart
    ax_cv = fig.add_subplot(gs[2, 2])
    
    cv_values = []
    strategy_names = []
    for name, df_strat in strategies.items():
        data = df_strat['median_of_medians']
        cv_val = (data.std() / data.mean() * 100) if data.mean() > 0 else 0
        cv_values.append(cv_val)
        strategy_names.append(name)
    
    bars = ax_cv.bar(range(len(strategy_names)), cv_values, 
                     color=[colors[name] for name in strategy_names],
                     alpha=0.7, edgecolor='black', linewidth=2)
    
    # Add value labels on bars
    for i, (bar, cv) in enumerate(zip(bars, cv_values)):
        height = bar.get_height()
        ax_cv.text(bar.get_x() + bar.get_width()/2., height,
                  f'{cv:.1f}%',
                  ha='center', va='bottom', fontsize=11)
    
    ax_cv.set_xticks(range(len(strategy_names)))
    ax_cv.set_xticklabels(strategy_names, rotation=15, ha='right', fontsize=10)
    ax_cv.set_ylabel('CV (%)', fontsize=12)
    ax_cv.set_title('Coefficient of Variation\n(Lower = More Stable)', 
                    fontsize=13)
    ax_cv.grid(False, alpha=0.3, axis='y')
    
    # Add horizontal line for baseline
    ax_cv.axhline(cv_values[0], color='red', linestyle='--', linewidth=1.5, 
                  alpha=0.5, label=f'Baseline: {cv_values[0]:.1f}%')
    ax_cv.legend(loc='best', fontsize=9)
    
    # Highlight the best (lowest CV)
    best_idx = cv_values.index(min(cv_values))
    bars[best_idx].set_edgecolor('green')
    bars[best_idx].set_linewidth(4)
    
    # Row 4: Summary table
    ax_table = fig.add_subplot(gs[3, :])
    ax_table.axis('off')
    
    # Create summary data
    summary_data = []
    for name, df_strat in strategies.items():
        removed = len(df_agg) - len(df_strat)
        removed_pct = 100 * removed / len(df_agg)
        
        # Normality test
        data = df_strat['median_of_medians'].values
        if len(data) > 5000:
            data = np.random.RandomState(42).choice(data, 5000, replace=False)
        stat_val, p_value = stats.shapiro(data)
        
        # Calculate CV
        data_full = df_strat['median_of_medians']
        cv_val = (data_full.std() / data_full.mean() * 100) if data_full.mean() > 0 else 0
        
        summary_data.append([
            name,
            f"{len(df_strat):,}",
            f"{removed:,}\n({removed_pct:.1f}%)",
            f"{df_strat['median_of_medians'].median():.0f}",
            f"{df_strat['median_of_medians'].std():.0f}",
            f"{cv_val:.1f}%",
            f"{p_value:.4f}"
        ])
    
    table = ax_table.table(cellText=summary_data,
                          colLabels=['Strategy', 'Count', 'Removed', 'Median', 'STD', 'CV', 'p-value'],
                          cellLoc='center',
                          loc='center',
                          bbox=[0, 0, 1, 1])
    
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 2)
    
    # Color code the CV values (lower is better)
    min_cv = min([float(row[5].rstrip('%')) for row in summary_data])
    for i in range(1, len(summary_data) + 1):
        cell_cv = table[(i, 5)]  # CV column
        cv_val = float(summary_data[i-1][5].rstrip('%'))
        if cv_val == min_cv:
            cell_cv.set_facecolor('#90EE90')  # Light green for best
        
    # Color code the p-values
    for i in range(1, len(summary_data) + 1):
        cell = table[(i, 6)]  # p-value column
        p_val = float(summary_data[i-1][6])
        if p_val > 0.05:
            cell.set_facecolor('#90EE90')  # Light green
        else:
            cell.set_facecolor('#FFB6C6')  # Light red
    
    # Header row
    for j in range(7):
        table[(0, j)].set_facecolor('#4ECDC4')
        table[(0, j)].set_text_props(weight='bold', color='white')
    
    ax_table.set_title('Summary Comparison', fontsize=14, pad=20)
    
    # Save figure
    output_file = f'{output_prefix}filtering_comparison.png' if output_prefix else 'filtering_comparison.png'
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"\n📊 Filtering comparison visualization saved: {output_file}")
    
    # Recommendation
    print("\n" + "="*70)
    print("RECOMMENDATION")
    print("="*70)
    
    # Compare normality
    best_strategy = max(normality_results, key=normality_results.get)
    
    print(f"\nBased on normality tests:")
    print(f"  Best normality: {best_strategy} (p={normality_results[best_strategy]:.4f})")
    
    if normality_results['STD only'] > normality_results['STD + Median']:
        diff = normality_results['STD only'] - normality_results['STD + Median']
        print(f"\n✓ RECOMMENDATION: Use STD filtering ONLY")
        print(f"  Reason: Better normality without median filtering")
        print(f"  - STD only: p={normality_results['STD only']:.4f}")
        print(f"  - STD + Median: p={normality_results['STD + Median']:.4f}")
        print(f"  - Difference: {diff:.4f}")
        print(f"  - Removing high median values may distort the distribution")
    else:
        diff = normality_results['STD + Median'] - normality_results['STD only']
        print(f"\n✓ RECOMMENDATION: Use STD + Median filtering")
        print(f"  Reason: Similar or better normality with more outlier removal")
        print(f"  - STD only: p={normality_results['STD only']:.4f}")
        print(f"  - STD + Median: p={normality_results['STD + Median']:.4f}")
        print(f"  - Difference: {diff:.4f}")
    
    return strategies


# ============================================================================
# STEP 5.5: VISUALIZE FILTERING
# ============================================================================

def visualize_filtering(df_before, df_after, output_file=None):
    """
    Create visualization comparing data before and after filtering.
    
    Args:
        df_before: DataFrame before filtering
        df_after: DataFrame after filtering
        output_file: Optional path to save figure (e.g., 'plots/MT_500_filtering.png')
    """
    import matplotlib.pyplot as plt
    import seaborn as sns
    
    print("\n" + "="*70)
    print("STEP 5.5: VISUALIZE FILTERING")
    print("="*70)
    
    # Set style
    sns.set_style("white")
    
    # Create figure with 2 rows, 3 columns
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle('Distribution Before and After Outlier Filtering', fontsize=16)
    
    # Colors
    color_before = '#3498db'  # Blue
    color_after = '#e74c3c'   # Red
    color_removed = '#95a5a6'  # Gray
    
    # Row 1: Median distributions
    # ---------------------------
    
    # 1.1: Histogram - Median
    ax = axes[0, 0]
    ax.hist(df_before['median_of_medians'], bins=50, alpha=0.5, 
            label=f'Before (n={len(df_before):,})', color=color_before, edgecolor='black')
    ax.hist(df_after['median_of_medians'], bins=50, alpha=0.7, 
            label=f'After (n={len(df_after):,})', color=color_after, edgecolor='black')
    ax.axvline(df_before['median_of_medians'].median(), color=color_before, 
               linestyle='--', linewidth=2, label=f'Median before: {df_before["median_of_medians"].median():.0f}')
    ax.axvline(df_after['median_of_medians'].median(), color=color_after, 
               linestyle='--', linewidth=2, label=f'Median after: {df_after["median_of_medians"].median():.0f}')
    ax.set_xlabel('Median of Medians (F488 Median)', fontsize=12)
    ax.set_ylabel('Frequency', fontsize=12)
    ax.set_title('Histogram: Median of Medians', fontsize=13)
    ax.legend(fontsize=9)
    ax.grid(False, alpha=0.3)
    
    # 1.2: Box plot - Median
    ax = axes[0, 1]
    bp = ax.boxplot([df_before['median_of_medians'], df_after['median_of_medians']], 
                     labels=['Before', 'After'],
                     patch_artist=True,
                     widths=0.6)
    bp['boxes'][0].set_facecolor(color_before)
    bp['boxes'][1].set_facecolor(color_after)
    for element in ['whiskers', 'fliers', 'means', 'medians', 'caps']:
        plt.setp(bp[element], color='black', linewidth=1.5)
    ax.set_ylabel('Median of Medians', fontsize=12)
    ax.set_title('Box Plot: Median of Medians', fontsize=13)
    ax.grid(False, alpha=0.3, axis='y')
    
    # 1.3: CDF - Median
    ax = axes[0, 2]
    sorted_before = np.sort(df_before['median_of_medians'])
    sorted_after = np.sort(df_after['median_of_medians'])
    cdf_before = np.arange(1, len(sorted_before) + 1) / len(sorted_before)
    cdf_after = np.arange(1, len(sorted_after) + 1) / len(sorted_after)
    ax.plot(sorted_before, cdf_before, color=color_before, linewidth=2, label='Before')
    ax.plot(sorted_after, cdf_after, color=color_after, linewidth=2, label='After')
    ax.set_xlabel('Median of Medians', fontsize=12)
    ax.set_ylabel('Cumulative Probability', fontsize=12)
    ax.set_title('CDF: Median of Medians', fontsize=13)
    ax.legend(fontsize=10)
    ax.grid(False, alpha=0.3)
    
    # Row 2: STD distributions
    # ------------------------
    
    # 2.1: Histogram - STD
    ax = axes[1, 0]
    ax.hist(df_before['std_of_medians'], bins=50, alpha=0.5, 
            label=f'Before (n={len(df_before):,})', color=color_before, edgecolor='black')
    ax.hist(df_after['std_of_medians'], bins=50, alpha=0.7, 
            label=f'After (n={len(df_after):,})', color=color_after, edgecolor='black')
    ax.axvline(df_before['std_of_medians'].median(), color=color_before, 
               linestyle='--', linewidth=2, label=f'Median before: {df_before["std_of_medians"].median():.0f}')
    ax.axvline(df_after['std_of_medians'].median(), color=color_after, 
               linestyle='--', linewidth=2, label=f'Median after: {df_after["std_of_medians"].median():.0f}')
    ax.set_xlabel('STD of Medians (F488 Median)', fontsize=12)
    ax.set_ylabel('Frequency', fontsize=12)
    ax.set_title('Histogram: STD of Medians', fontsize=13)
    ax.legend(fontsize=9)
    ax.grid(False, alpha=0.3)
    
    # 2.2: Box plot - STD
    ax = axes[1, 1]
    bp = ax.boxplot([df_before['std_of_medians'], df_after['std_of_medians']], 
                     labels=['Before', 'After'],
                     patch_artist=True,
                     widths=0.6)
    bp['boxes'][0].set_facecolor(color_before)
    bp['boxes'][1].set_facecolor(color_after)
    for element in ['whiskers', 'fliers', 'means', 'medians', 'caps']:
        plt.setp(bp[element], color='black', linewidth=1.5)
    ax.set_ylabel('STD of Medians', fontsize=12)
    ax.set_title('Box Plot: STD of Medians', fontsize=13)
    ax.grid(False, alpha=0.3, axis='y')
    
    # 2.3: Scatter plot - Median vs STD
    ax = axes[1, 2]
    
    # Plot removed points
    removed_mask = ~df_before.index.isin(df_after.index)
    df_removed = df_before[removed_mask]
    if len(df_removed) > 0:
        ax.scatter(df_removed['median_of_medians'], df_removed['std_of_medians'], 
                  alpha=0.4, s=20, color=color_removed, label=f'Removed (n={len(df_removed):,})')
    
    # Plot kept points
    ax.scatter(df_after['median_of_medians'], df_after['std_of_medians'], 
              alpha=0.6, s=20, color=color_after, label=f'Kept (n={len(df_after):,})')
    
    ax.set_xlabel('Median of Medians', fontsize=12)
    ax.set_ylabel('STD of Medians', fontsize=12)
    ax.set_title('Scatter: Median vs STD', fontsize=13)
    ax.legend(fontsize=10)
    ax.grid(False, alpha=0.3)
    
    plt.tight_layout()
    
    # Save or show
    if output_file:
        import os
        os.makedirs(os.path.dirname(output_file), exist_ok=True)
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        print(f"✓ Figure saved to: {output_file}")
    else:
        plt.savefig('filtering_visualization.png', dpi=300, bbox_inches='tight')
        print(f"✓ Figure saved to: filtering_visualization.png")
    
    plt.close()
    
    # Print summary statistics
    print("\nStatistics comparison:")
    print(f"{'Metric':<25} {'Before':>15} {'After':>15} {'Change':>15}")
    print("─" * 70)
    
    metrics = [
        ('Count', len(df_before), len(df_after), len(df_after) - len(df_before)),
        ('Median (median)', df_before['median_of_medians'].median(), 
         df_after['median_of_medians'].median(),
         df_after['median_of_medians'].median() - df_before['median_of_medians'].median()),
        ('Median (mean)', df_before['median_of_medians'].mean(), 
         df_after['median_of_medians'].mean(),
         df_after['median_of_medians'].mean() - df_before['median_of_medians'].mean()),
        ('STD (median)', df_before['std_of_medians'].median(), 
         df_after['std_of_medians'].median(),
         df_after['std_of_medians'].median() - df_before['std_of_medians'].median()),
        ('STD (mean)', df_before['std_of_medians'].mean(), 
         df_after['std_of_medians'].mean(),
         df_after['std_of_medians'].mean() - df_before['std_of_medians'].mean()),
    ]
    
    for metric_name, before_val, after_val, change_val in metrics:
        if metric_name == 'Count':
            print(f"{metric_name:<25} {before_val:>15,} {after_val:>15,} {change_val:>15,}")
        else:
            print(f"{metric_name:<25} {before_val:>15,.0f} {after_val:>15,.0f} {change_val:>15,.0f}")


# ============================================================================
# STEP 6: SAVE RESULTS
# ============================================================================

def save_results(df, output_file):
    """Save processed data to CSV."""
    print("\n" + "="*70)
    print("STEP 6: SAVE RESULTS")
    print("="*70)
    
    df.to_csv(output_file, index=False)
    print(f"✓ Saved to: {output_file}")
    print(f"  Rows: {len(df):,}")
    print(f"  Columns: {df.columns.tolist()}")
    
    return output_file


# ============================================================================
# MAIN PIPELINE
# ============================================================================

def run_pipeline(gpr_file, output_file, median_percentile=95, std_percentile=90, 
                 max_saturation_percent=30, primase_name=None, defect_coords=None):
    """
    Run complete preprocessing pipeline.
    
    Args:
        gpr_file: path to GPR file
        output_file: path to save processed data
        median_percentile: percentile threshold for median filtering
        std_percentile: percentile threshold for std filtering
        max_saturation_percent: maximum allowed saturation percentage (default: 30)
        primase_name: name of primase (for T7 special handling)
        defect_coords: set of (column, row) tuples to exclude, or None
    
    Returns:
        pd.DataFrame with processed data
    """
    print("\n" + "="*70)
    print("PBM PREPROCESSING PIPELINE")
    print("="*70)
    print(f"Input file: {gpr_file}")
    print(f"Output file: {output_file}")
    print(f"Filtering: median>{median_percentile}% OR std>{std_percentile}%")
    print(f"Max saturation: {max_saturation_percent}%")
    if defect_coords:
        print(f"Defect filtering: {len(defect_coords)} positions will be removed")
    
    # Step 1: Load data WITH DEFECT FILTERING
    df = load_gpr_file(gpr_file, primase_name, defect_coords=defect_coords)

    # Create output prefix for QC plots
    import os
    output_prefix = output_file.replace('.csv', '_')
    
    # Step 2: Check corners
    corners_pass = check_corners(df, create_plot=True, output_prefix=output_prefix)
    if not corners_pass:
        print("\n❌ Gain REJECTED: Corners test failed")
        return None
    
    # Step 3: Check controls
    controls_pass, pos_mean, neg_mean, cv_df = check_controls(df, create_plot=True, output_prefix=output_prefix)
    if not controls_pass:
        print("\n⚠️  Warning: Controls may be saturated, but continuing...")
    
    # Step 3.5: Check saturation rate
    saturation_pass, saturation_stats = check_saturation(df, max_saturation_percent=max_saturation_percent,
                                      create_plot=True, output_prefix=output_prefix)
    if not saturation_pass:
        print("\n❌ Gain REJECTED: Saturation rate too high")
        return None
    
    # Step 4: Aggregate replicates
    df_agg = aggregate_replicates(df)
    
    # Step 5+: Compare filtering strategies
    output_prefix = output_file.replace('.csv', '_')
    compare_filtering_strategies(df_agg, output_prefix=output_prefix, 
                                 pos_mean=pos_mean, neg_mean=neg_mean)
    
    # Step 5: Filter outliers
    df_filtered = filter_outliers(df_agg, median_percentile, std_percentile)
    
    # Step 5.5: Visualize filtering
    # Create plot filename from output file
    import os
    plot_file = output_file.replace('.csv', '_filtering.png')
    plot_dir = os.path.dirname(plot_file)
    if plot_dir:
        os.makedirs(plot_dir, exist_ok=True)
    visualize_filtering(df_agg, df_filtered, output_file=plot_file)
    
    # Step 6: Save results
    save_results(df_filtered, output_file)
    
    # Step 7: Create summary CSV
    create_summary_csv(output_prefix, df, df_agg, df_filtered,
                      pos_mean, neg_mean, cv_df, saturation_stats)
    
    print("\n" + "="*70)
    print("✓ PIPELINE COMPLETED SUCCESSFULLY")
    print("="*70)
    
    return df_filtered


def create_summary_csv(output_prefix, df_raw, df_agg, df_filtered, 
                      pos_mean, neg_mean, cv_df, saturation_stats):
    """
    Create a comprehensive summary CSV of all pipeline findings.
    
    Args:
        output_prefix: Prefix for output filename
        df_raw: Raw DataFrame
        df_agg: Aggregated DataFrame  
        df_filtered: Filtered DataFrame
        pos_mean: Mean of positive controls
        neg_mean: Mean of negative controls
        cv_df: DataFrame with CV analysis of controls
        saturation_stats: Dictionary with saturation statistics
    """
    import pandas as pd
    import datetime
    
    summary_data = []
    
    # Metadata
    summary_data.append(['METADATA', '', ''])
    summary_data.append(['Analysis Date', datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'), ''])
    summary_data.append(['Output Prefix', output_prefix, ''])
    summary_data.append(['', '', ''])
    
    # Data Counts
    summary_data.append(['DATA COUNTS', 'Count', 'Description'])
    summary_data.append(['Raw Sequences', len(df_raw), 'Initial raw measurements'])
    summary_data.append(['Aggregated Sequences', len(df_agg), 'After aggregating replicates'])
    summary_data.append(['Filtered Sequences', len(df_filtered), 'After outlier filtering'])
    summary_data.append(['Removed by Filtering', len(df_agg) - len(df_filtered), 
                        f'{100*(len(df_agg)-len(df_filtered))/len(df_agg):.1f}% removed'])
    summary_data.append(['', '', ''])
    
    # Control Statistics
    summary_data.append(['CONTROL STATISTICS', 'Value', 'Unit'])
    if pos_mean is not None:
        summary_data.append(['Positive Control Mean', f'{pos_mean:.0f}', 'Signal'])
    if neg_mean is not None:
        summary_data.append(['Negative Control Mean', f'{neg_mean:.0f}', 'Signal'])
    if pos_mean is not None and neg_mean is not None:
        ratio = pos_mean / neg_mean if neg_mean > 0 else 0
        summary_data.append(['Pos/Neg Ratio', f'{ratio:.2f}', 'fold'])
    summary_data.append(['', '', ''])
    
    # CV Analysis
    if cv_df is not None and len(cv_df) > 0:
        summary_data.append(['CV ANALYSIS', 'Value', 'Unit'])
        summary_data.append(['Total Controls Analyzed', len(cv_df), 'count'])
        summary_data.append(['Median CV', f'{cv_df["cv"].median():.1f}', '%'])
        summary_data.append(['Mean CV', f'{cv_df["cv"].mean():.1f}', '%'])
        summary_data.append(['Max CV', f'{cv_df["cv"].max():.1f}', '%'])
        summary_data.append(['CV < 10%', (cv_df['cv'] < 10).sum(), f'{100*(cv_df["cv"] < 10).sum()/len(cv_df):.0f}%'])
        summary_data.append(['CV 10-20%', ((cv_df['cv'] >= 10) & (cv_df['cv'] < 20)).sum(), 
                           f'{100*((cv_df["cv"] >= 10) & (cv_df["cv"] < 20)).sum()/len(cv_df):.0f}%'])
        summary_data.append(['CV 20-30%', ((cv_df['cv'] >= 20) & (cv_df['cv'] < 30)).sum(),
                           f'{100*((cv_df["cv"] >= 20) & (cv_df["cv"] < 30)).sum()/len(cv_df):.0f}%'])
        summary_data.append(['CV > 30%', (cv_df['cv'] > 30).sum(),
                           f'{100*(cv_df["cv"] > 30).sum()/len(cv_df):.0f}%'])
        summary_data.append(['', '', ''])
    
    # Saturation Statistics
    if saturation_stats:
        summary_data.append(['SATURATION STATISTICS', 'Value', 'Unit'])
        for key, value in saturation_stats.items():
            if isinstance(value, float):
                summary_data.append([key, f'{value:.2f}', ''])
            else:
                summary_data.append([key, str(value), ''])
        summary_data.append(['', '', ''])
    
    # Signal Distribution
    summary_data.append(['SIGNAL DISTRIBUTION (Filtered)', 'Value', 'Unit'])
    summary_data.append(['Minimum', f'{df_filtered["median_of_medians"].min():.0f}', 'Signal'])
    summary_data.append(['25th Percentile', f'{df_filtered["median_of_medians"].quantile(0.25):.0f}', 'Signal'])
    summary_data.append(['Median', f'{df_filtered["median_of_medians"].median():.0f}', 'Signal'])
    summary_data.append(['75th Percentile', f'{df_filtered["median_of_medians"].quantile(0.75):.0f}', 'Signal'])
    summary_data.append(['Maximum', f'{df_filtered["median_of_medians"].max():.0f}', 'Signal'])
    summary_data.append(['Mean', f'{df_filtered["median_of_medians"].mean():.0f}', 'Signal'])
    summary_data.append(['STD', f'{df_filtered["median_of_medians"].std():.0f}', 'Signal'])
    cv_filtered = (df_filtered["median_of_medians"].std() / df_filtered["median_of_medians"].mean() * 100) \
                  if df_filtered["median_of_medians"].mean() > 0 else 0
    summary_data.append(['CV', f'{cv_filtered:.1f}', '%'])
    
    # Create DataFrame and save
    summary_df = pd.DataFrame(summary_data)
    output_file = f'{output_prefix}pipeline_summary.csv'
    summary_df.to_csv(output_file, index=False, header=False)
    
    print(f"\n📄 Pipeline summary saved: {output_file}")
    return output_file


# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def extract_gain_from_filename(filename):
    """
    Extract gain value from GPR filename.
    
    Example: '20250820_Mt_Sa_Ft_Ba_5uMprotein_488_500_50_results_1-4- Mt.gpr'
    Returns: 500
    """
    import re
    # Pattern: _488_XXX_ where XXX is the gain
    match = re.search(r'_488_(\d+)_', filename)
    if match:
        return int(match.group(1))
    return None


def process_primase_folder(primase_name, input_folder, output_base='data/Primase_QC',
                           median_percentile=95, std_percentile=90, max_saturation_percent=30):
    """
    Process all GPR files for a given primase.
    """
    import os
    import glob
    
    print("\n" + "="*70)
    print(f"PROCESSING PRIMASE: {primase_name}")
    print("="*70)
    
    # CREATE OUTPUT DIRECTORY
    output_dir = os.path.join(output_base, primase_name)
    os.makedirs(output_dir, exist_ok=True)
    print(f"Output directory: {output_dir}")
    
    # LOAD DEFECT COORDINATES FROM JSON (if exists)
    defect_coords = load_defect_coordinates(input_folder)
    
    # Find all GPR files in folder
    gpr_files = glob.glob(os.path.join(input_folder, '*.gpr'))
    
    if not gpr_files:
        print(f"⚠️ No GPR files found in {input_folder}")
        return {}
    
    print(f"Found {len(gpr_files)} GPR file(s)")
    
    results = {}
    
    # Process each GPR file
    gpr_files_with_gain = []
    for gpr_file in gpr_files:
        filename = os.path.basename(gpr_file)
        gain = extract_gain_from_filename(filename)
        if gain is not None:
            gpr_files_with_gain.append((gain, gpr_file))
        else:
            print(f"\n⚠️ Could not extract gain from: {filename}")
    
    gpr_files_with_gain.sort(key=lambda x: x[0], reverse=True)
    
    for gain, gpr_file in gpr_files_with_gain:
        filename = os.path.basename(gpr_file)
        
        print(f"\n{'─'*70}")
        print(f"Processing: {filename}")
        print(f"Gain: {gain}")
        print(f"{'─'*70}")
        
        output_file = os.path.join(output_dir, f'{primase_name}_{gain}_processed.csv')
        
        # Run pipeline WITH DEFECT FILTERING
        df_processed = run_pipeline(
            gpr_file=gpr_file,
            output_file=output_file,
            primase_name=primase_name,
            median_percentile=median_percentile,
            std_percentile=std_percentile,
            max_saturation_percent=max_saturation_percent,
            defect_coords=defect_coords  # <--- PASS DEFECTS
        )
        
        results[gain] = df_processed    
    # Summary
    print("\n" + "="*70)
    print(f"SUMMARY FOR {primase_name}")
    print("="*70)
    
    # Sort by gain descending (high to low)
    for gain in sorted(results.keys(), reverse=True):
        df = results[gain]
        if df is not None:
            print(f"Gain {gain}: ✓ PASS - {len(df):,} sequences")
        else:
            print(f"Gain {gain}: ✗ REJECTED")
    
    return results

# ============================================================================
#       Defected CHECK - LOAD DEFECT COORDINATES
# ============================================================================

def load_defect_coordinates(folder):
    """
    Load defect coordinates from JSON file in folder.
    
    Args:
        folder: Folder to search for JSON file
        
    Returns:
        list of tuples: [(column, row), ...] or None if no file found
    """
    import os
    import json
    import glob
    
    json_files = glob.glob(os.path.join(folder, '*.json'))
    
    if not json_files:
        print("ℹ️  No defect JSON file found - proceeding without defect filtering")
        return None
    
    if len(json_files) > 1:
        print(f"⚠️  Multiple JSON files found, using first: {json_files[0]}")
    
    json_file = json_files[0]
    print(f"✓ Loading defect coordinates from: {os.path.basename(json_file)}")
    
    with open(json_file, 'r') as f:
        defects = json.load(f)
    
    # Convert to set of tuples for fast lookup
    defect_coords = set((d['column'], d['row']) for d in defects)
    
    print(f"  Found {len(defect_coords)} defected positions")
    return defect_coords

# ============================================================================
# EXAMPLE USAGE
# ============================================================================

if __name__ == "__main__":
    # Example 1: Process single file
    # gpr_file = '20250820_Mt_Sa_Ft_Ba_5uMprotein_488_500_50_results_1-4- Mt.gpr'
    # output_file = 'Mt_500_processed.csv'
    # df_processed = run_pipeline(
    #     gpr_file=gpr_file,
    #     output_file=output_file,
    #     median_percentile=95,
    #     std_percentile=90
    # )
    
    results = process_primase_folder(
        primase_name='Yp_without_defects',
        input_folder='data/Yp_gpr_files',  
        output_base='data/Primase_QC',
        median_percentile=95,
        std_percentile=90,
        max_saturation_percent=25
    )
    
    print("\n" + "="*70)
    print("PROCESSING COMPLETE")
    print("="*70)
