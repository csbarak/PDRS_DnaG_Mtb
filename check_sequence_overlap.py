import pandas as pd
import os
import sys

def remove_overlapping_sequences(train_file, test_file):
    """
    Removes rows from training file that have the same sequence as any row in the test file.
    No cleaning, no processing, just direct removal.
    
    Parameters:
    -----------
    train_file : str
        Path to the training file that will be modified
    test_file : str
        Path to the test file
    """
    print(f"Loading files...")
    
    # Load files directly
    train_df = pd.read_csv(train_file)
    test_df = pd.read_csv(test_file)
    
    # Find sequence columns
    train_seq_col = None
    test_seq_col = None
    
    for col in train_df.columns:
        if 'seq' in col.lower():
            train_seq_col = col
            break
    
    for col in test_df.columns:
        if 'seq' in col.lower():
            test_seq_col = col
            break
    
    if not train_seq_col:
        train_seq_col = 'Sequence'  # Default column name
    
    if not test_seq_col:
        test_seq_col = 'Sequence'  # Default column name
    
    print(f"Using sequence columns: {train_seq_col} (train) and {test_seq_col} (test)")
    
    # Get the original row count
    original_count = len(train_df)
    
    # Create sets of sequences
    train_sequences = set(str(s).upper() for s in train_df[train_seq_col] if pd.notnull(s))
    test_sequences = set(str(s).upper() for s in test_df[test_seq_col] if pd.notnull(s))
    
    # Find overlapping sequences
    overlapping = train_sequences.intersection(test_sequences)
    overlap_count = len(overlapping)
    
    print(f"Found {overlap_count} overlapping sequences")
    
    if overlap_count > 0:
        # Make a backup of the original file
        backup_file = train_file + ".backup"
        train_df.to_csv(backup_file, index=False)
        print(f"Created backup of original file: {backup_file}")
        
        # Remove the overlapping sequences from train_df
        filtered_train = train_df[~train_df[train_seq_col].str.upper().isin(overlapping)]
        
        # Save back to the same file
        filtered_train.to_csv(train_file, index=False)
        
        print(f"Removed {original_count - len(filtered_train)} rows from training file")
        print(f"Updated file saved to: {train_file}")
        
        return overlap_count
    else:
        print("No overlapping sequences found. No changes made.")
        return 0

if __name__ == "__main__":
    # File paths
    project_path = os.path.dirname(os.path.abspath(__file__))
    train_file = os.path.join(project_path, "data", "mtb_val_new.csv")
    test_file = os.path.join(project_path, "data", "update_oligo_filtered.csv")
    
    # Check if files exist
    if not os.path.exists(train_file):
        print(f"Training file not found: {train_file}")
        sys.exit(1)
        
    if not os.path.exists(test_file):
        print(f"Test file not found: {test_file}")
        sys.exit(1)
    
    # Simply remove overlapping sequences
    overlap_count = remove_overlapping_sequences(train_file, test_file)
    
    # Print summary
    if overlap_count > 0:
        print("\nSUMMARY:")
        print(f"* Removed {overlap_count} overlapping sequences from training file")
        print("* The pipeline can now run without data leakage concerns")
    else:
        print("\nSUMMARY:")
        print("* No overlapping sequences found between training and test files")
        print("* No changes were made to the training file")
