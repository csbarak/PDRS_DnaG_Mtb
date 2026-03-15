"""
Create a comprehensive summary of prediction rules from statistical tests.
This helps predict whether a new sequence will have high or low score.
"""

import pandas as pd
import os

def create_prediction_rules_summary(results_path):
    """
    Create a clear summary of what makes sequences strong or weak.
    
    Parameters:
    -----------
    results_path : str
        Path to statistical tests results directory
    """
    
    print("="*80)
    print("PREDICTION RULES SUMMARY")
    print("How to predict if a new sequence will have HIGH or LOW score")
    print("="*80)
    
    # Load results
    nuc_results = pd.read_csv(f"{results_path}/nucleotide_enrichment_test.csv")
    dinuc_results = pd.read_csv(f"{results_path}/dinucleotide_enrichment_test.csv")
    motif_results = pd.read_csv(f"{results_path}/motif_presence_enrichment_test.csv")
    
    # ========== HIGH SCORE PREDICTORS ==========
    print("\n" + "="*80)
    print("✅ PREDICTORS FOR HIGH SCORE")
    print("="*80)
    
    print("\n1️⃣ NUCLEOTIDE COMPOSITION:")
    print("-" * 80)
    for _, row in nuc_results.iterrows():
        if row['direction'] == 'HIGHER':
            print(f"   • High {row['nucleotide']} content {row['high_criteria']}")
            print(f"     → Average score when high: {row['mean_score_above']:.3f}")
            print(f"     → Average score when low:  {row['mean_score_below']:.3f}")
            print(f"     → Effect: {row['significance']} (Cliff's δ = {row['cliffs_delta']:.3f})")
            print()
    
    print("\n2️⃣ DINUCLEOTIDE CONTENT:")
    print("-" * 80)
    for _, row in dinuc_results.iterrows():
        if row['direction'] == 'HIGHER':
            print(f"   • High {row['dinucleotide']} content {row['high_criteria']}")
            print(f"     → Average score when high: {row['mean_score_above']:.3f}")
            print(f"     → Average score when low:  {row['mean_score_below']:.3f}")
            print(f"     → Effect: {row['significance']} (Cliff's δ = {row['cliffs_delta']:.3f})")
            print()
    
    print("\n3️⃣ STRONG MOTIFS (presence predicts high score):")
    print("-" * 80)
    strong_motifs = motif_results[motif_results['direction'] == 'HIGHER'].sort_values('cliffs_delta', ascending=False)
    if len(strong_motifs) > 0:
        print(f"   Top 10 strongest motifs to look for:")
        for i, (_, row) in enumerate(strong_motifs.head(10).iterrows(), 1):
            print(f"   {i:2d}. '{row['motif']}' → score +{row['diff_mean']:.3f} when present {row['significance']}")
            print(f"       (found in {row['presence_rate']:.1%} of sequences, δ={row['cliffs_delta']:.3f})")
    else:
        print("   No motifs significantly predict high scores")
    
    # ========== LOW SCORE PREDICTORS ==========
    print("\n\n" + "="*80)
    print("❌ PREDICTORS FOR LOW SCORE")
    print("="*80)
    
    print("\n1️⃣ NUCLEOTIDE COMPOSITION:")
    print("-" * 80)
    for _, row in nuc_results.iterrows():
        if row['direction'] == 'LOWER':
            print(f"   • High {row['nucleotide']} content {row['high_criteria']}")
            print(f"     → Average score when high: {row['mean_score_above']:.3f}")
            print(f"     → Average score when low:  {row['mean_score_below']:.3f}")
            print(f"     → Effect: {row['significance']} (Cliff's δ = {row['cliffs_delta']:.3f})")
            print()
    
    print("\n2️⃣ DINUCLEOTIDE CONTENT:")
    print("-" * 80)
    for _, row in dinuc_results.iterrows():
        if row['direction'] == 'LOWER':
            print(f"   • High {row['dinucleotide']} content {row['high_criteria']}")
            print(f"     → Average score when high: {row['mean_score_above']:.3f}")
            print(f"     → Average score when low:  {row['mean_score_below']:.3f}")
            print(f"     → Effect: {row['significance']} (Cliff's δ = {row['cliffs_delta']:.3f})")
            print()
    
    print("\n3️⃣ WEAK MOTIFS (presence predicts low score):")
    print("-" * 80)
    weak_motifs = motif_results[motif_results['direction'] == 'LOWER'].sort_values('cliffs_delta', ascending=True)
    if len(weak_motifs) > 0:
        print(f"   Top 10 weakest motifs to avoid:")
        for i, (_, row) in enumerate(weak_motifs.head(10).iterrows(), 1):
            print(f"   {i:2d}. '{row['motif']}' → score {row['diff_mean']:.3f} when present {row['significance']}")
            print(f"       (found in {row['presence_rate']:.1%} of sequences, δ={row['cliffs_delta']:.3f})")
    else:
        print("   No motifs significantly predict low scores")
    
    # ========== QUICK REFERENCE GUIDE ==========
    print("\n\n" + "="*80)
    print("📋 QUICK REFERENCE GUIDE")
    print("="*80)
    
    print("\n✅ For a HIGH SCORE sequence, you want:")
    high_nucs = nuc_results[nuc_results['direction'] == 'HIGHER']
    if len(high_nucs) > 0:
        for _, row in high_nucs.iterrows():
            print(f"   • {row['nucleotide']} {row['high_criteria']}")
    
    high_dinucs = dinuc_results[dinuc_results['direction'] == 'HIGHER']
    if len(high_dinucs) > 0:
        for _, row in high_dinucs.iterrows():
            print(f"   • {row['dinucleotide']} {row['high_criteria']}")
    
    if len(strong_motifs) > 0:
        top_3_strong = strong_motifs.head(3)['motif'].tolist()
        print(f"   • Motifs: {', '.join(top_3_strong)}")
    
    print("\n❌ For a LOW SCORE sequence, you'll likely see:")
    low_nucs = nuc_results[nuc_results['direction'] == 'LOWER']
    if len(low_nucs) > 0:
        for _, row in low_nucs.iterrows():
            print(f"   • {row['nucleotide']} {row['high_criteria']}")
    
    low_dinucs = dinuc_results[dinuc_results['direction'] == 'LOWER']
    if len(low_dinucs) > 0:
        for _, row in low_dinucs.iterrows():
            print(f"   • {row['dinucleotide']} {row['high_criteria']}")
    
    if len(weak_motifs) > 0:
        top_3_weak = weak_motifs.head(3)['motif'].tolist()
        print(f"   • Motifs: {', '.join(top_3_weak)}")
    
    # ========== SAVE SUMMARY TO FILE ==========
    print("\n\n" + "="*80)
    print("💾 Saving detailed summary to file...")
    print("="*80)
    
    summary_path = os.path.join(results_path, "PREDICTION_RULES_SUMMARY.txt")
    
    with open(summary_path, 'w', encoding='utf-8') as f:
        f.write("="*80 + "\n")
        f.write("PREDICTION RULES SUMMARY\n")
        f.write("How to predict if a new sequence will have HIGH or LOW score\n")
        f.write("="*80 + "\n\n")
        
        # High score predictors
        f.write("="*80 + "\n")
        f.write("✅ PREDICTORS FOR HIGH SCORE\n")
        f.write("="*80 + "\n\n")
        
        f.write("NUCLEOTIDE COMPOSITION:\n")
        f.write("-"*80 + "\n")
        for _, row in nuc_results.iterrows():
            if row['direction'] == 'HIGHER':
                f.write(f"• High {row['nucleotide']} content {row['high_criteria']}\n")
                f.write(f"  → Score when high: {row['mean_score_above']:.3f}\n")
                f.write(f"  → Score when low:  {row['mean_score_below']:.3f}\n")
                f.write(f"  → Significance: {row['significance']} (p={row['p_value']:.2e}, δ={row['cliffs_delta']:.3f})\n\n")
        
        f.write("\nDINUCLEOTIDE CONTENT:\n")
        f.write("-"*80 + "\n")
        for _, row in dinuc_results.iterrows():
            if row['direction'] == 'HIGHER':
                f.write(f"• High {row['dinucleotide']} content {row['high_criteria']}\n")
                f.write(f"  → Score when high: {row['mean_score_above']:.3f}\n")
                f.write(f"  → Score when low:  {row['mean_score_below']:.3f}\n")
                f.write(f"  → Significance: {row['significance']} (p={row['p_value']:.2e}, δ={row['cliffs_delta']:.3f})\n\n")
        
        f.write("\nSTRONG MOTIFS:\n")
        f.write("-"*80 + "\n")
        if len(strong_motifs) > 0:
            for i, (_, row) in enumerate(strong_motifs.head(10).iterrows(), 1):
                f.write(f"{i:2d}. '{row['motif']}' → +{row['diff_mean']:.3f} when present {row['significance']}\n")
                f.write(f"    Present in {row['presence_rate']:.1%}, δ={row['cliffs_delta']:.3f}\n")
        
        # Low score predictors
        f.write("\n\n" + "="*80 + "\n")
        f.write("❌ PREDICTORS FOR LOW SCORE\n")
        f.write("="*80 + "\n\n")
        
        f.write("NUCLEOTIDE COMPOSITION:\n")
        f.write("-"*80 + "\n")
        for _, row in nuc_results.iterrows():
            if row['direction'] == 'LOWER':
                f.write(f"• High {row['nucleotide']} content {row['high_criteria']}\n")
                f.write(f"  → Score when high: {row['mean_score_above']:.3f}\n")
                f.write(f"  → Score when low:  {row['mean_score_below']:.3f}\n")
                f.write(f"  → Significance: {row['significance']} (p={row['p_value']:.2e}, δ={row['cliffs_delta']:.3f})\n\n")
        
        f.write("\nDINUCLEOTIDE CONTENT:\n")
        f.write("-"*80 + "\n")
        for _, row in dinuc_results.iterrows():
            if row['direction'] == 'LOWER':
                f.write(f"• High {row['dinucleotide']} content {row['high_criteria']}\n")
                f.write(f"  → Score when high: {row['mean_score_above']:.3f}\n")
                f.write(f"  → Score when low:  {row['mean_score_below']:.3f}\n")
                f.write(f"  → Significance: {row['significance']} (p={row['p_value']:.2e}, δ={row['cliffs_delta']:.3f})\n\n")
        
        f.write("\nWEAK MOTIFS:\n")
        f.write("-"*80 + "\n")
        if len(weak_motifs) > 0:
            for i, (_, row) in enumerate(weak_motifs.head(10).iterrows(), 1):
                f.write(f"{i:2d}. '{row['motif']}' → {row['diff_mean']:.3f} when present {row['significance']}\n")
                f.write(f"    Present in {row['presence_rate']:.1%}, δ={row['cliffs_delta']:.3f}\n")
        
        # Quick reference
        f.write("\n\n" + "="*80 + "\n")
        f.write("📋 QUICK REFERENCE\n")
        f.write("="*80 + "\n\n")
        
        f.write("For HIGH SCORE:\n")
        for _, row in high_nucs.iterrows():
            f.write(f"  • {row['nucleotide']} {row['high_criteria']}\n")
        for _, row in high_dinucs.iterrows():
            f.write(f"  • {row['dinucleotide']} {row['high_criteria']}\n")
        if len(strong_motifs) > 0:
            f.write(f"  • Motifs: {', '.join(strong_motifs.head(5)['motif'].tolist())}\n")
        
        f.write("\nFor LOW SCORE:\n")
        for _, row in low_nucs.iterrows():
            f.write(f"  • {row['nucleotide']} {row['high_criteria']}\n")
        for _, row in low_dinucs.iterrows():
            f.write(f"  • {row['dinucleotide']} {row['high_criteria']}\n")
        if len(weak_motifs) > 0:
            f.write(f"  • Motifs: {', '.join(weak_motifs.head(5)['motif'].tolist())}\n")
    
    print(f"\n✅ Summary saved to: {summary_path}")
    print("="*80 + "\n")
    
    return summary_path

def predict_new_sequence(sequence, results_path):
    """
    Predict whether a new sequence will have high or low score.
    
    Parameters:
    -----------
    sequence : str
        DNA sequence to analyze
    results_path : str
        Path to statistical tests results
    """
    sequence = sequence.upper()
    seq_len = len(sequence)
    
    print("\n" + "="*80)
    print(f"PREDICTION FOR NEW SEQUENCE")
    print("="*80)
    print(f"Sequence: {sequence}")
    print(f"Length: {seq_len} bp\n")
    
    # Load results
    nuc_results = pd.read_csv(f"{results_path}/nucleotide_enrichment_test.csv")
    dinuc_results = pd.read_csv(f"{results_path}/dinucleotide_enrichment_test.csv")
    motif_results = pd.read_csv(f"{results_path}/motif_presence_enrichment_test.csv")
    
    # Calculate composition
    nuc_comp = {
        'A': sequence.count('A') / seq_len,
        'C': sequence.count('C') / seq_len,
        'G': sequence.count('G') / seq_len,
        'T': sequence.count('T') / seq_len
    }
    
    print("Nucleotide Composition:")
    for nuc, frac in nuc_comp.items():
        print(f"  {nuc}: {frac*100:.1f}%")
    
    dinuc_comp = {
        'GT': nuc_comp['G'] * nuc_comp['T'],
        'AG': nuc_comp['A'] * nuc_comp['G'],
        'AC': nuc_comp['A'] * nuc_comp['C'],
        'CT': nuc_comp['C'] * nuc_comp['T']
    }
    
    print("\nDinucleotide Content:")
    for dinuc, frac in dinuc_comp.items():
        print(f"  {dinuc}: {frac*100:.1f}%")
    
    # Check for motifs
    strong_motifs = motif_results[motif_results['direction'] == 'HIGHER']['motif'].tolist()
    found_motifs = [m for m in strong_motifs if m in sequence]
    
    print(f"\nStrong Motifs Found: {', '.join(found_motifs) if found_motifs else 'None'}")
    
    # Make prediction
    print("\n" + "-"*80)
    print("PREDICTION ANALYSIS:")
    print("-"*80)
    
    high_score_indicators = 0
    low_score_indicators = 0
    
    # Check nucleotides
    for _, row in nuc_results.iterrows():
        nuc = row['nucleotide']
        threshold = row['threshold_value']
        seq_frac = nuc_comp[nuc]
        
        if seq_frac > threshold:
            if row['direction'] == 'HIGHER':
                print(f"✅ {nuc} content ({seq_frac*100:.1f}%) > threshold ({threshold*100:.1f}%) → predicts HIGH score")
                high_score_indicators += 1
            else:
                print(f"❌ {nuc} content ({seq_frac*100:.1f}%) > threshold ({threshold*100:.1f}%) → predicts LOW score")
                low_score_indicators += 1
    
    # Check dinucleotides
    for _, row in dinuc_results.iterrows():
        dinuc = row['dinucleotide']
        threshold = row['threshold_value']
        seq_frac = dinuc_comp[dinuc]
        
        if seq_frac > threshold:
            if row['direction'] == 'HIGHER':
                print(f"✅ {dinuc} content ({seq_frac*100:.1f}%) > threshold ({threshold*100:.1f}%) → predicts HIGH score")
                high_score_indicators += 1
            else:
                print(f"❌ {dinuc} content ({seq_frac*100:.1f}%) > threshold ({threshold*100:.1f}%) → predicts LOW score")
                low_score_indicators += 1
    
    # Check motifs
    for motif in found_motifs:
        print(f"✅ Motif '{motif}' present → predicts HIGH score")
        high_score_indicators += 1
    
    print("\n" + "="*80)
    print(f"FINAL PREDICTION:")
    print(f"  High score indicators: {high_score_indicators}")
    print(f"  Low score indicators:  {low_score_indicators}")
    
    if high_score_indicators > low_score_indicators:
        print(f"\n  🎯 PREDICTED: HIGH SCORE (confidence: {high_score_indicators}/{high_score_indicators+low_score_indicators})")
    elif low_score_indicators > high_score_indicators:
        print(f"\n  🎯 PREDICTED: LOW SCORE (confidence: {low_score_indicators}/{high_score_indicators+low_score_indicators})")
    else:
        print(f"\n  🎯 PREDICTED: MEDIUM SCORE (mixed indicators)")
    
    print("="*80 + "\n")

if __name__ == "__main__":
    # Path to statistical tests results
    results_path = "results/primase_MT_500_OnT7_train_data/statistical_tests"
    
    # Create summary
    create_prediction_rules_summary(results_path)
    
    # Example predictions
    print("\n\n")
    print("="*80)
    print("TESTING ON EXAMPLE SEQUENCES")
    print("="*80)
    
    # High GT sequence
    predict_new_sequence("GGGTTGTGGTTTGGGGTGTGGTGGTGTGTT", results_path)
    
    # High AC sequence
    predict_new_sequence("AAAACCCAAACCCCAAACCCAAACCCAACA", results_path)
    
    # Balanced sequence
    predict_new_sequence("ATGCATGCATGCATGCATGCATGCATGCAT", results_path)
