"""Report, and on request remove, sequences shared by training and validation.

This is a leakage check: a sequence that sits in both files would let the model
see at training time what it is later scored on. The fix is to drop it from
training, never from the held-out file.

The held-out file here is the VALIDATION set, not the test set. The test split
is sealed and nothing in this repository may read it, so this script refuses
any path that looks like one. Earlier the second file was called the test file
although it held the experimental oligos, which made the sealed split look like
a reasonable thing to pass.

This script rewrites the training file in place. It used to do that the moment
it was run, with both paths hard coded, so running it by mistake silently
changed a data set. It now reports by default and only writes when asked:

    python check_sequence_overlap.py --train X_train_data.csv --val X_val_data.csv
    python check_sequence_overlap.py --train X_train_data.csv --val X_val_data.csv --write

A backup next to the training file is still written before any change.
"""

import argparse
import os
import sys

import pandas as pd


SEALED = "_test_data"


def refuse_if_sealed(path, label):
    """The held-out test split must not be read, let alone rewritten."""
    if SEALED in os.path.basename(path):
        raise ValueError(
            f"refusing to touch the sealed test split as the {label} file: "
            f"{path}. This check belongs on the validation split; pass the "
            f"matching *_val_data.csv instead.")


def remove_overlapping_sequences(train_file, val_file, write=False):
    """
    Report rows of the training file whose sequence also appears in the
    validation file, and with write=True remove them from training in place.

    Parameters:
    -----------
    train_file : str
        Path to the training file. Only modified when write is True.
    val_file : str
        Path to the validation file. Never modified.
    write : bool
        False (default) reports and changes nothing.
    """
    refuse_if_sealed(train_file, "training")
    refuse_if_sealed(val_file, "validation")
    print(f"Loading files...")
    
    # Load files directly
    train_df = pd.read_csv(train_file)
    val_df = pd.read_csv(val_file)
    
    # Find sequence columns
    train_seq_col = None
    val_seq_col = None
    
    for col in train_df.columns:
        if 'seq' in col.lower():
            train_seq_col = col
            break
    
    for col in val_df.columns:
        if 'seq' in col.lower():
            val_seq_col = col
            break
    
    if not train_seq_col:
        train_seq_col = 'Sequence'  # Default column name
    
    if not val_seq_col:
        val_seq_col = 'Sequence'  # Default column name
    
    print(f"Using sequence columns: {train_seq_col} (train) and {val_seq_col} (val)")
    
    # Get the original row count
    original_count = len(train_df)
    
    # Create sets of sequences
    train_sequences = set(str(s).upper() for s in train_df[train_seq_col] if pd.notnull(s))
    val_sequences = set(str(s).upper() for s in val_df[val_seq_col] if pd.notnull(s))
    
    # Find overlapping sequences
    overlapping = train_sequences.intersection(val_sequences)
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
    parser.add_argument("--val", required=True,
                        help="validation file; never modified. The sealed test "
                             "split is refused.")
    parser.add_argument("--write", action="store_true",
                        help="actually remove the overlapping rows")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)

    # Refuse before anything else, so a sealed path is named as sealed even
    # when it is not on this machine.
    try:
        refuse_if_sealed(args.train, "training")
        refuse_if_sealed(args.val, "validation")
    except ValueError as exc:
        print(f"ERROR: {exc}")
        return 2

    for label, path in (("Training", args.train), ("Validation", args.val)):
        if not os.path.exists(path):
            print(f"{label} file not found: {path}")
            return 1

    try:
        overlap_count = remove_overlapping_sequences(args.train, args.val,
                                                     write=args.write)
    except ValueError as exc:
        print(f"ERROR: {exc}")
        return 2

    print("\nSUMMARY:")
    if overlap_count == 0:
        print("* No overlapping sequences found between training and validation")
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
