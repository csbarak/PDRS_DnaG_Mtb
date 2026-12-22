"""Report, and on request remove, sequences shared by a training and a test file.

This script rewrites the training file in place. It used to do that the moment
it was run, with both paths hard coded, so running it by mistake silently
changed a data set. It now reports by default and only writes when asked:

    python check_sequence_overlap.py --train t.csv --test v.csv
    python check_sequence_overlap.py --train t.csv --test v.csv --write

A backup next to the training file is still written before any change.
"""

import argparse
import os
import sys

import pandas as pd


def remove_overlapping_sequences(train_file, test_file, write=False):
    """
    Report rows of the training file whose sequence also appears in the test
    file, and with write=True remove them from the training file in place.

    Parameters:
    -----------
    train_file : str
        Path to the training file. Only modified when write is True.
    test_file : str
        Path to the test file. Never modified.
    write : bool
        False (default) reports and changes nothing.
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
    
    if overlap_count > 0 and not write:
        print("Reporting only. Pass --write to remove these rows from the "
              "training file.")
        return overlap_count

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

def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--train", required=True,
                        help="training file; rewritten in place with --write")
    parser.add_argument("--test", required=True,
                        help="test file; never modified")
    parser.add_argument("--write", action="store_true",
                        help="actually remove the overlapping rows")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)

    for label, path in (("Training", args.train), ("Test", args.test)):
        if not os.path.exists(path):
            print(f"{label} file not found: {path}")
            return 1

    overlap_count = remove_overlapping_sequences(args.train, args.test,
                                                 write=args.write)

    print("\nSUMMARY:")
    if overlap_count == 0:
        print("* No overlapping sequences found between training and test files")
        print("* No changes were made to the training file")
    elif args.write:
        print(f"* Removed {overlap_count} overlapping sequences from the training file")
        print("* The pipeline can now run without data leakage concerns")
    else:
        print(f"* Found {overlap_count} overlapping sequences")
        print("* Nothing was changed. Run again with --write to remove them.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
