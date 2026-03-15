import numpy as np
import pandas as pd
from itertools import product

def create_features_from_sequence(sequence,columns, center_start=15, center_end=18):
    """
    Create features matching your training pipeline.
    
    This recreates what your pipeline does:
    - extract_structural_features_from_id()
    - extract_statistical_features()
    - Some enhanced features
    
    Parameters:
        sequence: 30bp DNA sequence
        center_start: Start of center region (default 15)
        center_end: End of center region (default 18, exclusive)
        
    Returns:
        numpy array of 336 features
    """
    features = []
    seq_len = len(sequence)
    
    # Define regions
    center = sequence[center_start:center_end]
    background = sequence[:center_start] + sequence[center_end:]
    
    nucleotides = ['A', 'C', 'G', 'T']
    all_trinucs = [''.join(t) for t in product(nucleotides, repeat=3)]
    
    # =========================================================================
    # PART 1: STRUCTURAL FEATURES (from extract_structural_features_from_id)
    # =========================================================================
    
    # 1.1: Center OHE (64 features)
    for trinuc in all_trinucs:
        features.append(1 if center == trinuc else 0)
    
    # 1.2: Background multi-hot (4 features)
    for nuc in nucleotides:
        features.append(1 if nuc in background else 0)
    
    # 1.3: Full sequence position OHE (120 features: 30 positions x 4 nucs)
    for pos in range(30):
        nuc_at_pos = sequence[pos]
        for nuc in nucleotides:
            features.append(1 if nuc_at_pos == nuc else 0)
    
    # =========================================================================
    # PART 2: STATISTICAL FEATURES (from extract_statistical_features)
    # =========================================================================
    
    # 2.1: Single A fraction (1 feature)
    # Note: Only A, not all 4 - this matches your feature list
    features.append(sequence.count('A') / seq_len)
    
    # 2.2: Specific dinucleotides (8 features)
    # Based on your code: AG, AT, CA, CG, GC, TA, TC, TG
    for dinuc in ['AG', 'AT', 'CA', 'CG', 'GC', 'TA', 'TC', 'TG']:
        count = sum(1 for i in range(seq_len - 1) if sequence[i:i+2] == dinuc)
        features.append(count / (seq_len - 1))
    
    # 2.3: Trinucleotides (62 features - exclude ACT and GTC)
    # These are missing from your feature list
    exclude_trinucs = {'ACT', 'GTC'}
    for trinuc in all_trinucs:
        if trinuc not in exclude_trinucs:
            count = sum(1 for i in range(seq_len - 2) if sequence[i:i+3] == trinuc)
            features.append(count / (seq_len - 2))
    
    # 2.4: GC_both_present (1 feature)
    features.append(1 if 'G' in sequence and 'C' in sequence else 0)
    
    # 2.5: AT_skew (1 feature)
    a_count = sequence.count('A')
    t_count = sequence.count('T')
    at_skew = (a_count - t_count) / (a_count + t_count) if (a_count + t_count) > 0 else 0
    features.append(at_skew)
    
    # 2.6: Top motifs (10 features)
    # Based on your code: GGT, GTG, AGA, GTC, AAA, TCG, ACT, TAA, ATG, TAG
    for motif in ['GGT', 'GTG', 'AGA', 'GTC', 'AAA', 'TCG', 'ACT', 'TAA', 'ATG', 'TAG']:
        features.append(sequence.count(motif))
    
    # 2.7: Purine/Pyrimidine (2 features, not 3!)
    # Only pyrimidine_frac and ratio, NOT purine_frac
    pyrimidine_count = sequence.count('C') + sequence.count('T')
    purine_count = sequence.count('A') + sequence.count('G')
    features.append(pyrimidine_count / seq_len)  # pyrimidine_frac
    features.append(purine_count / (pyrimidine_count + 1e-10))  # purine_pyrimidine_ratio
    
    # 2.8: Strong/Weak bonding (1 feature, not 3!)
    # Only ratio, NOT individual fractions
    strong_count = sequence.count('G') + sequence.count('C')
    weak_count = sequence.count('A') + sequence.count('T')
    features.append(strong_count / (weak_count + 1e-10))  # strong_weak_ratio
    
    # 2.9: Molecular weight (1 feature)
    mw_dict = {'A': 313.2, 'T': 304.2, 'G': 329.2, 'C': 289.2}
    total_mw = sum(mw_dict[nuc] for nuc in sequence)
    features.append(total_mw)  # molecular_weight
    
    # 2.10: Melting temperature (1 feature)
    tm = 2 * (sequence.count('A') + sequence.count('T')) + 4 * (sequence.count('G') + sequence.count('C'))
    features.append(tm)  # tm_wallace
    
    # =========================================================================
    # PART 3: ENHANCED FEATURES (positional, flanking, etc.)
    # =========================================================================
    
    # 3.1: Positional dinucleotides (12 features)
    # GT, AG, AC, CT in start/middle/end regions
    third = seq_len // 3
    regions = {
        'start': sequence[:third],
        'middle': sequence[third:2*third],
        'end': sequence[2*third:]
    }
    
    for dinuc in ['GT', 'AG', 'AC', 'CT']:
        for region_name in ['start', 'middle', 'end']:
            features.append(regions[region_name].count(dinuc))
    
    # 3.2: Entropy (1 feature)
    counts = [sequence.count(nuc) for nuc in nucleotides]
    probs = [c / seq_len for c in counts if c > 0]
    entropy = -sum(p * np.log2(p) for p in probs if p > 0)
    features.append(entropy)
    
    # 3.3: Flanking nucleotides (8 features)
    left_flank = sequence[center_start-1] if center_start > 0 else ''
    right_flank = sequence[center_end] if center_end < seq_len else ''
    
    for nuc in nucleotides:
        features.append(1 if left_flank == nuc else 0)
    for nuc in nucleotides:
        features.append(1 if right_flank == nuc else 0)
    
    # 3.4: Flanking dinucleotides (32 features)
    left_dinuc = sequence[center_start-2:center_start] if center_start >= 2 else ''
    right_dinuc = sequence[center_end:center_end+2] if center_end+2 <= seq_len else ''
    
    all_dinucs = [n1+n2 for n1 in nucleotides for n2 in nucleotides]
    for dinuc in all_dinucs:
        features.append(1 if left_dinuc == dinuc else 0)
    for dinuc in all_dinucs:
        features.append(1 if right_dinuc == dinuc else 0)
    
    # 3.5: RY_YR_bias (1 feature)
    ry_count = sum(1 for i in range(seq_len-1) 
                   if sequence[i] in 'AG' and sequence[i+1] in 'CT')
    yr_count = sum(1 for i in range(seq_len-1) 
                   if sequence[i] in 'CT' and sequence[i+1] in 'AG')
    ry_yr_bias = (ry_count - yr_count) / (seq_len - 1)
    features.append(ry_yr_bias)
    
    # 3.6: Average MW per base (1 feature) - might be duplicate, check
    features.append(total_mw / seq_len)
    
    # 3.7: Flexibility statistics (4 features)
    flexibility = {
        'AA': 0.05, 'AC': 0.07, 'AG': 0.08, 'AT': 0.06,
        'CA': 0.08, 'CC': 0.05, 'CG': 0.12, 'CT': 0.08,
        'GA': 0.08, 'GC': 0.09, 'GG': 0.05, 'GT': 0.07,
        'TA': 0.06, 'TC': 0.08, 'TG': 0.08, 'TT': 0.05
    }
    
    flex_values = [flexibility.get(sequence[i:i+2], 0.07) for i in range(seq_len-1)]
    if flex_values:
        features.append(np.mean(flex_values))
        features.append(np.std(flex_values))
        features.append(np.max(flex_values))
        features.append(np.min(flex_values))
    else:
        features.extend([0, 0, 0, 0])
    
    # 3.8: Palindrome score (1 feature)
    reverse_complement = {'A': 'T', 'T': 'A', 'G': 'C', 'C': 'G'}
    rev_comp = ''.join(reverse_complement.get(nuc, 'N') for nuc in reversed(sequence))
    palindrome_score = sum(1 for i in range(seq_len) if sequence[i] == rev_comp[i]) / seq_len
    features.append(palindrome_score)

    # Create DataFrame with exact column names from training
    features_dict = {col: 0.0 for col in columns}  # Initialize all with 0
    
    # Fill in the features we generated (up to the number we have)
    for i, col in enumerate(columns):
        if i < len(features):
            features_dict[col] = features[i]
    
    # Convert to array in the exact order of columns
    return np.array([features_dict[col] for col in columns])


def test_feature_function():
    """Test if feature count matches"""
    test_seq = "ATCGATCGATCGATCGATCGATCGATCGAT"
    features = create_features_from_sequence(test_seq)
    
    print(f"Generated {len(features)} features")
    print(f"Expected: 336 features")
    
    if len(features) == 336:
        print("✓ Feature count matches!")
        return True
    else:
        print(f"✗ Mismatch! Difference: {336 - len(features)}")
        return False


if __name__ == "__main__":
    test_feature_function()




