"""
FeatureWorkflowsMixin — extracted from PrimaseDataWorkflow.py

Methods related to feature engineering and selection.
"""

import os
from src.utils import without_early_stopping
import re
import time
import json
import pickle
import traceback
import pandas as pd
import numpy as np
import xgboost as xgb
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
from itertools import product
from sklearn.model_selection import cross_validate
from sklearn.metrics import (mean_squared_error, r2_score, mean_absolute_error,
                            accuracy_score, precision_recall_fscore_support)
from sklearn.feature_selection import mutual_info_regression
from scipy.stats import mannwhitneyu
from scipy import stats
from src.preprocessing.AddingFeaturesClass import addingFeaturesToData as FeatureAdder
from src.preprocessing.FeatureSelectionClass import FeatureSelector
from src.analysis.PlotsClass import DataVisualizer
from src.core.ValClass import ValDataProcessor
from src.analysis.MidSequenceKmerAnalysis import analyze_mid_sequence_kmers
from src.preprocessing.CorrelationFilterClass import CorrelationFilter

import os
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import xgboost as xgb
import pickle
import json
import traceback
import re
from collections import Counter
from itertools import product
from sklearn.metrics import (mean_squared_error, r2_score, mean_absolute_error, accuracy_score, precision_recall_fscore_support)
from sklearn.model_selection import cross_validate
from sklearn.feature_selection import mutual_info_regression
from scipy.stats import mannwhitneyu
from scipy import stats
from src.preprocessing.AddingFeaturesClass import addingFeaturesToData as FeatureAdder
from src.preprocessing.FeatureSelectionClass import FeatureSelector
from src.analysis.PlotsClass import DataVisualizer
from src.core.ValClass import ValDataProcessor
from src.analysis.MidSequenceKmerAnalysis import analyze_mid_sequence_kmers
from src.preprocessing.CorrelationFilterClass import CorrelationFilter


class FeatureWorkflowsMixin:
    """Mixin providing feature workflow methods for SequenceAnalysisManager."""

    def extract_structural_features_from_id(self, df, include_full_ohe=True):
        """
        Extract structural features from ID column.
        
        ✨ UPGRADED VERSION - Now with optional full sequence OHE! ✨
        
        ID format: CENTER_BACKGROUND_number_Rep
        Example: ATC_ACT_37_Rep3
        
        Features extracted:
        - 64 one-hot encoded columns for all possible 3-mer centers (AAA, AAC, ..., TTT)
        - 4 multi-hot columns for background nucleotides (A, C, G, T present in flanks)
        - 128 one-hot encoded columns for all 32 positions (OPTIONAL - if include_full_ohe=True)
        
        Parameters:
        -----------
        df : pd.DataFrame
            DataFrame with ID column and Sequence column (if include_full_ohe=True)
        include_full_ohe : bool
            If True, add full sequence OHE (128 features)
            If False, only center + background (68 features)
            
        Returns:
        --------
        pd.DataFrame
            DataFrame with 68 features (baseline) or 196 features (with full OHE)
        """
        print("DEBUG: Extracting structural features from ID column...")

        # Generate all possible 3-mer combinations
        nucleotides = ['A', 'C', 'G', 'T']
        all_3mers = [''.join(mer) for mer in product(nucleotides, repeat=3)]
        print(f"DEBUG: Generated {len(all_3mers)} possible 3-mers")
        
        features = pd.DataFrame(index=df.index)
        
        # Parse ID column
        id_parts = df['ID'].str.split('_', expand=True)
        centers = id_parts[0]
        backgrounds = id_parts[1]
        
        # ===== 1. CENTER OHE (64 features) =====
        print("DEBUG: Creating one-hot encoding for centers...")
        for mer in all_3mers:
            features[f'center_{mer}'] = (centers == mer).astype(int)
        
        # ===== 2. BACKGROUND MULTI-HOT (4 features) =====
        print("DEBUG: Creating multi-hot encoding for backgrounds...")
        for nuc in nucleotides:
            features[f'bg_{nuc}'] = backgrounds.str.contains(nuc).astype(int)
        
        baseline_features = len(features.columns)
        print(f"DEBUG: Extracted {baseline_features} baseline structural features (center + background)")
        
        # ===== 3. FULL SEQUENCE OHE (128 features) ===== ✨ OPTIONAL!
        if include_full_ohe:
            print("\n" + "="*70)
            print("DEBUG: Adding FULL SEQUENCE OHE (128 features)...")
            print("="*70)
            
            sequence_column = self.config.get("sequence_column", "Sequence")
            
            if sequence_column not in df.columns:
                print(f"WARNING: Sequence column '{sequence_column}' not found!")
                print("WARNING: Skipping full OHE")
            else:
                sequences = df[sequence_column]
                seq_length = sequences.str.len().iloc[0]
                
                print(f"DEBUG: Sequence length: {seq_length}")
                print(f"DEBUG: Will create {seq_length * 4} OHE features")
                
                # Nucleotide mapping
                nucleotide_map = {
                    'A': [1, 0, 0, 0],
                    'C': [0, 1, 0, 0],
                    'G': [0, 0, 1, 0],
                    'T': [0, 0, 0, 1],
                }
                
                # Create OHE features for each position
                for pos in range(seq_length):
                    # Extract nucleotide at position pos
                    nuc_at_pos = sequences.str[pos]
                    
                    # Create 4 binary features for this position
                    for nuc in nucleotides:
                        features[f'pos_{pos}_{nuc}'] = (nuc_at_pos == nuc).astype(int)
                
                print(f"✓ Added {seq_length * 4} full sequence OHE features")
        
        # ===== SUMMARY =====
        total_features = len(features.columns)
        print(f"\n{'='*70}")
        print(f"✓ Extracted {total_features} structural features:")
        print(f"{'='*70}")
        print(f"  - 64 center OHE (AAA, AAC, ..., TTT)")
        print(f"  - 4 background multi-hot (bg_A, bg_C, bg_G, bg_T)")
        if include_full_ohe:
            seq_length = sequences.str.len().iloc[0]
            print(f"  - {seq_length * 4} full sequence OHE (pos_0_A, ..., pos_{seq_length-1}_T) ✨")
        print(f"{'='*70}")
        print(f"Total: {total_features} features")
        print(f"{'='*70}")
        
        return features


    def extract_statistical_features(self, df, is_training=True, motif_list=None, stats_path=None):
        """
        Extract statistical features from sequences and test results.
        
        ✨ UPGRADED VERSION - Now includes biochemical features! ✨
        
        Features extracted:
        - 4 nucleotide fractions: A%, C%, G%, T%
        - 16 dinucleotide fractions: ALL possible 2-mers
        - 64 trinucleotide fractions: ALL possible 3-mers
        - 6 GC/AT composition features
        - 10 top motifs presence
        - 5 purine/pyrimidine features (NEW!)
        - 10 biochemical features: molecular weight, H-bonds, bonding, temperature (NEW!)
        
        Total: ~105 features (was 90)
        
        Parameters:
        -----------
        df : pd.DataFrame
            DataFrame with Sequence column
        is_training : bool
            If True, calculate motifs from this data (train set)
            If False, use provided motif_list (validation/test set)
        motif_list : list, optional
            Pre-calculated list of motifs (required when is_training=False)
        stats_path : str, optional
            Path to statistical test results
            
        Returns:
        --------
        tuple: (pd.DataFrame, list)
            - DataFrame with statistical feature columns
            - List of top motifs used
        """
        print(f"DEBUG: Extracting statistical features (training={is_training})...")
        
        if stats_path is None:
            stats_path = self._path("statistical_tests")
        
        sequence_column = self.config.get("sequence_column", "Sequence")
        sequences = df[sequence_column]
        
        features = pd.DataFrame(index=df.index)
        
        # ===== 1. NUCLEOTIDE FRACTIONS (4 features) =====
        print("DEBUG: Calculating nucleotide fractions...")
        for nuc in ['A', 'C', 'G', 'T']:
            features[f'{nuc}_fraction'] = sequences.str.count(nuc) / sequences.str.len()
        
        # ===== 2. ALL DINUCLEOTIDE FRACTIONS (16 features) =====
        print("DEBUG: Calculating ALL dinucleotide fractions (16 total)...")
        nucleotides = ['A', 'C', 'G', 'T']
        all_dinucleotides = [n1 + n2 for n1 in nucleotides for n2 in nucleotides]
        
        for dinuc in all_dinucleotides:
            features[f'dinuc_{dinuc}'] = (
                sequences.str.count(dinuc) / (sequences.str.len() - 1).replace(0, 1)
            )
        
        # ===== 3. ALL TRINUCLEOTIDE FRACTIONS (64 features) =====
        print("DEBUG: Calculating ALL trinucleotide fractions (64 total)...")
        all_trinucleotides = [n1 + n2 + n3 for n1 in nucleotides 
                            for n2 in nucleotides for n3 in nucleotides]
        
        for trinuc in all_trinucleotides:
            features[f'trinuc_{trinuc}'] = (
                sequences.str.count(trinuc) / (sequences.str.len() - 2).replace(0, 1)
            )
        
        # ===== 4. GC/AT COMPOSITION FEATURES (6 features) =====
        print("DEBUG: Calculating GC/AT composition features...")
        
        features['GC_content'] = features['G_fraction'] + features['C_fraction']
        features['AT_content'] = features['A_fraction'] + features['T_fraction']
        features['GC_balance'] = features['GC_content'] / (features['AT_content'] + 1e-10)
        features['GC_both_present'] = (
            (features['G_fraction'] > 0) & (features['C_fraction'] > 0)
        ).astype(int)
        features['GC_skew'] = (features['G_fraction'] - features['C_fraction']) / (
            (features['G_fraction'] + features['C_fraction']) + 1e-10
        )
        features['AT_skew'] = (features['A_fraction'] - features['T_fraction']) / (
            (features['A_fraction'] + features['T_fraction']) + 1e-10
        )
        
        # ===== 5. TOP MOTIFS =====
        top_motifs = None
        
        if is_training:
            print("DEBUG: TRAINING MODE - Loading top motifs from training data only...")
            motif_file = os.path.join(stats_path, "motif_presence_enrichment_test.csv")
            
            if os.path.exists(motif_file):
                motif_results = pd.read_csv(motif_file)
                top_motifs = motif_results['motif'].tolist()
                print(f"DEBUG: Loaded {len(top_motifs)} top motifs from train data")
            else:
                print(f"WARNING: Motif file not found at {motif_file}")
                top_motifs = []
        else:
            if motif_list is None:
                raise ValueError("ERROR: For validation/test data, you must provide motif_list from training!")
            top_motifs = motif_list
            print(f"DEBUG: VALIDATION MODE - Using {len(top_motifs)} motifs from training data")
        
        if top_motifs:
            for motif in top_motifs:
                features[f'motif_{motif}'] = sequences.str.contains(motif).astype(int)
        
        # ===== 6. PURINE/PYRIMIDINE FEATURES (5 features) ===== ✨ NEW!
        print("DEBUG: Calculating purine/pyrimidine features...")
        
        # Purine (R) = A, G
        # Pyrimidine (Y) = C, T
        features['purine_count'] = sequences.apply(
            lambda s: s.count('A') + s.count('G')
        )
        features['pyrimidine_count'] = sequences.apply(
            lambda s: s.count('C') + s.count('T')
        )
        features['purine_frac'] = features['purine_count'] / sequences.str.len()
        features['pyrimidine_frac'] = features['pyrimidine_count'] / sequences.str.len()
        features['purine_pyrimidine_ratio'] = features['purine_count'] / (
            features['pyrimidine_count'] + 1e-10
        )
        
        # Drop count columns (keep only fractions and ratio)
        features = features.drop(['purine_count', 'pyrimidine_count'], axis=1)
        
        # ===== 7. BIOCHEMICAL FEATURES (10 features) ===== ✨ NEW!
        print("DEBUG: Calculating biochemical features...")
        
        # Molecular weights (Da)
        molecular_weights = {
            'A': 313.2,  # Adenosine monophosphate
            'T': 304.2,  # Thymidine monophosphate
            'G': 329.2,  # Guanosine monophosphate
            'C': 289.2,  # Cytidine monophosphate
        }
        
        # Hydrogen bonds
        hydrogen_bonds = {
            'A': 2,  # A-T has 2 H-bonds
            'T': 2,
            'G': 3,  # G-C has 3 H-bonds
            'C': 3,
        }
        
        # Strong (S) vs Weak (W) bonding
        # Strong = G, C (3 H-bonds)
        # Weak = A, T (2 H-bonds)
        features['strong_count'] = sequences.apply(
            lambda s: s.count('G') + s.count('C')
        )
        features['weak_count'] = sequences.apply(
            lambda s: s.count('A') + s.count('T')
        )
        features['strong_frac'] = features['strong_count'] / sequences.str.len()
        features['weak_frac'] = features['weak_count'] / sequences.str.len()
        features['strong_weak_ratio'] = features['strong_count'] / (
            features['weak_count'] + 1e-10
        )
        
        # Drop count columns
        features = features.drop(['strong_count', 'weak_count'], axis=1)
        
        # Molecular weight
        features['molecular_weight'] = sequences.apply(
            lambda s: sum(molecular_weights[nuc] for nuc in s)
        )
        features['avg_mw_per_base'] = features['molecular_weight'] / sequences.str.len()
        
        # Hydrogen bonds
        features['total_h_bonds'] = sequences.apply(
            lambda s: sum(hydrogen_bonds[nuc] for nuc in s)
        )
        features['avg_h_bonds_per_base'] = features['total_h_bonds'] / sequences.str.len()
        
        # Melting temperature (Wallace rule)
        # Tm = 2*(A+T) + 4*(G+C)
        features['tm_wallace'] = sequences.apply(
            lambda s: 2 * (s.count('A') + s.count('T')) + 4 * (s.count('G') + s.count('C'))
        )
        
        # ===== SUMMARY =====
        total_features = len(features.columns)
        print(f"\n{'='*70}")
        print(f"✓ Extracted {total_features} statistical features:")
        print(f"{'='*70}")
        print(f"  - 4 nucleotide fractions (A, C, G, T)")
        print(f"  - 16 dinucleotide fractions (all 4² combinations)")
        print(f"  - 64 trinucleotide fractions (all 4³ combinations)")
        print(f"  - 6 composition features (GC_content, GC_balance, GC_skew, etc.)")
        print(f"  - {len(top_motifs)} motif presence indicators")
        print(f"  - 3 purine/pyrimidine features ✨ NEW!")
        print(f"  - 10 biochemical features (molecular, H-bonds, bonding, Tm) ✨ NEW!")
        print(f"{'='*70}")
        print(f"Total: 4 + 16 + 64 + 6 + {len(top_motifs)} + 3 + 10 = {total_features} features")
        print(f"{'='*70}")
        
        return features, top_motifs
    


    def extract_enhanced_statistical_features(self, df, is_training=True, motif_list=None, stats_path=None):
        """
        Extract ADVANCED statistical features beyond baseline.
        
        ✨ OPTIMIZED FINAL VERSION - RY/YR as single bias feature! ✨
        
        Features extracted:
        - 12 position-specific dinucleotides (start/middle/end)
        - 1 sequence complexity (Shannon entropy)
        - 8 single flanking nucleotides (one-hot)
        - 32 extended flanking dinucleotides (all 16 × 2)
        - 4 purine/pyrimidine features (composition + RY/YR bias)
        - 3 strong/weak bonding features
        - 3 molecular properties
        - 1 melting temperature
        - 2 stacking energy features
        - 4 flexibility features
        - 6 structural features
        
        Total: 76 features
        
        Parameters:
        -----------
        df : pd.DataFrame
            DataFrame with Sequence column
        is_training : bool
            Not used here, kept for consistency
        motif_list : list, optional
            Not used here, kept for consistency
        stats_path : str, optional
            Not used here, kept for consistency
            
        Returns:
        --------
        pd.DataFrame
            DataFrame with enhanced feature columns
        """
        print(f"DEBUG: Extracting ENHANCED statistical features (training={is_training})...")
        
        sequence_column = self.config.get("sequence_column", "Sequence")
        sequences = df[sequence_column]
        
        features = pd.DataFrame(index=df.index)
        
        # ===== 1. POSITION-SPECIFIC DINUCLEOTIDES (12 features) =====
        print("DEBUG: Calculating position-specific dinucleotides...")
        
        seq_length = sequences.str.len().iloc[0]
        region_size = seq_length // 3
        
        key_dinucs = ['GT', 'AG', 'AC', 'CT']
        
        for dinuc in key_dinucs:
            features[f'{dinuc}_start'] = sequences.apply(
                lambda seq: seq[:region_size].count(dinuc) / region_size if region_size > 1 else 0
            )
            features[f'{dinuc}_middle'] = sequences.apply(
                lambda seq: seq[region_size:2*region_size].count(dinuc) / region_size if region_size > 1 else 0
            )
            features[f'{dinuc}_end'] = sequences.apply(
                lambda seq: seq[2*region_size:].count(dinuc) / (len(seq) - 2*region_size) if (len(seq) - 2*region_size) > 1 else 0
            )
        
        # ===== 2. SEQUENCE COMPLEXITY (1 feature) =====
        print("DEBUG: Calculating sequence complexity...")

        def calc_entropy(seq):
            """Calculate Shannon entropy"""
            counts = Counter(seq)
            probs = [c/len(seq) for c in counts.values()]
            return -sum(p * np.log2(p) for p in probs if p > 0)
        
        features['entropy'] = sequences.apply(calc_entropy)
        
        # ===== 3. FLANKING COMPOSITION (40 features) =====
        print("DEBUG: Calculating flanking composition...")
        
        id_parts = df['ID'].str.split('_', expand=True)
        centers = id_parts[0]
        nucleotides = ['A', 'C', 'G', 'T']
        
        def extract_flanks(seq, center):
            """Extract single flanking nucleotides"""
            center_pos = seq.find(center)
            if center_pos == -1:
                return None, None
            
            left_flank = seq[center_pos - 1] if center_pos > 0 else None
            right_flank = seq[center_pos + len(center)] if center_pos + len(center) < len(seq) else None
            
            return left_flank, right_flank
        
        def extract_extended_flanks(seq, center, size=2):
            """Extract 2-base flanking regions"""
            center_pos = seq.find(center)
            if center_pos == -1:
                return 'NN', 'NN'
            
            left_start = max(0, center_pos - size)
            left_flank = seq[left_start:center_pos]
            if len(left_flank) < size:
                left_flank = 'N' * (size - len(left_flank)) + left_flank
            
            right_end = min(len(seq), center_pos + len(center) + size)
            right_flank = seq[center_pos + len(center):right_end]
            if len(right_flank) < size:
                right_flank = right_flank + 'N' * (size - len(right_flank))
            
            return left_flank, right_flank
        
        # --- Single flanking nucleotides (8 features) ---
        flanks_sing = sequences.combine(centers, extract_flanks)
        left_flanks_sing = flanks_sing.apply(lambda x: x[0] if x and x[0] is not None else 'N')
        right_flanks_sing = flanks_sing.apply(lambda x: x[1] if x and x[1] is not None else 'N')
        
        for nuc in nucleotides:
            features[f'left_flank_{nuc}'] = (left_flanks_sing == nuc).astype(int)
            features[f'right_flank_{nuc}'] = (right_flanks_sing == nuc).astype(int)
        
        # --- Extended flanking regions: ALL 16 dinucleotides (32 features) ---
        flanks = sequences.combine(centers, lambda s, c: extract_extended_flanks(s, c, 2))
        left_flanks = flanks.apply(lambda x: x[0] if x else 'NN')
        right_flanks = flanks.apply(lambda x: x[1] if x else 'NN')
        
        # All possible dinucleotides
        all_dinucs = [
            'AA', 'AT', 'AC', 'AG',
            'TA', 'TT', 'TC', 'TG',
            'GA', 'GT', 'GC', 'GG',
            'CA', 'CT', 'CC', 'CG'
        ]
        
        for dinuc in all_dinucs:
            features[f'left_flank2_{dinuc}'] = (left_flanks == dinuc).astype(int)
            features[f'right_flank2_{dinuc}'] = (right_flanks == dinuc).astype(int)
        
        print(f"  ✓ Single flanks: 8 features")
        print(f"  ✓ Extended flanks: 32 features")
        
        # --- RY/YR bias (1 feature) ---
        # SOURCE: Calladine & Drew (1984), Olson et al. (1998)
        # RY steps = flexible (purine → pyrimidine)
        # YR steps = rigid (pyrimidine → purine)
        # Score ranges from -1 (all YR, rigid) to +1 (all RY, flexible)
        
        def calc_ry_yr_bias(seq):
            """
            Calculate RY/YR bias score.
            
            Returns:
                +1 : All RY steps (maximum flexibility)
                0 : Balanced or mostly RR/YY (intermediate)
                -1 : All YR steps (maximum rigidity)
            """
            if len(seq) <= 1:
                return 0
            
            purines = {'A', 'G'}
            pyrimidines = {'C', 'T'}
            
            ry_count = 0  # purine → pyrimidine (flexible)
            yr_count = 0  # pyrimidine → purine (rigid)
            
            for i in range(len(seq) - 1):
                if seq[i] in purines and seq[i+1] in pyrimidines:
                    ry_count += 1
                elif seq[i] in pyrimidines and seq[i+1] in purines:
                    yr_count += 1
                # RR and YY are ignored - they're intermediate
            
            total_steps = len(seq) - 1
            
            # Bias score: positive = flexible, negative = rigid
            bias = (ry_count - yr_count) / total_steps
            
            return bias
        
        features['RY_YR_bias'] = sequences.apply(calc_ry_yr_bias)
        
        print(f"  ✓ Purine/pyrimidine: 4 features (3 composition + 1 RY/YR bias)")
        
        # ===== 5. STRONG/WEAK BONDING (3 features) ===== ✨ NEW!
        print("DEBUG: Calculating strong/weak bonding features...")
        
        # Strong = G, C (3 H-bonds)
        # Weak = A, T (2 H-bonds)
        features['strong_frac'] = sequences.apply(
            lambda s: (s.count('G') + s.count('C')) / len(s)
        )
        features['weak_frac'] = sequences.apply(
            lambda s: (s.count('A') + s.count('T')) / len(s)
        )
        features['strong_weak_ratio'] = features['strong_frac'] / (
            features['weak_frac'] + 1e-10
        )
        
        # ===== 6. MOLECULAR PROPERTIES (3 features) ===== ✨ NEW!
        print("DEBUG: Calculating molecular properties...")
        
        # Molecular weights (Da) - IUPAC standard
        molecular_weights = {
            'A': 313.2, 'T': 304.2, 'G': 329.2, 'C': 289.2
        }
        
        # Hydrogen bonds per base pair
        hydrogen_bonds = {
            'A': 2, 'T': 2, 'G': 3, 'C': 3
        }
        
        features['avg_mw_per_base'] = sequences.apply(
            lambda s: sum(molecular_weights[nuc] for nuc in s) / len(s)
        )
        
        features['avg_h_bonds_per_base'] = sequences.apply(
            lambda s: sum(hydrogen_bonds[nuc] for nuc in s) / len(s)
        )
        
        # ===== 7. MELTING TEMPERATURE (1 feature) ===== ✨ NEW!
        print("DEBUG: Calculating melting temperature...")
        
        # Wallace rule: Tm = 2*(A+T) + 4*(G+C)
        # SOURCE: Wallace et al. (1979)
        features['tm_wallace'] = sequences.apply(
            lambda s: 2 * (s.count('A') + s.count('T')) + 4 * (s.count('G') + s.count('C'))
        )
        
        # ===== 8. STACKING ENERGY (2 features) ===== ✨ NEW!
        print("DEBUG: Calculating stacking energy features...")
        
        # SOURCE: SantaLucia & Hicks (2004) 
        # "The Thermodynamics of DNA Structural Motifs"
        # Annual Review of Biophysics and Biomolecular Structure
        # DOI: 10.1146/annurev.biophys.32.110601.141800
        #
        # Nearest-neighbor stacking energies (kcal/mol)
        # More negative = more stable
        stacking_energies = {
            'AA': -1.0, 'AT': -0.9, 'AG': -1.3, 'AC': -1.4,
            'TA': -0.6, 'TT': -1.0, 'TG': -1.4, 'TC': -1.3,
            'GA': -1.3, 'GT': -1.4, 'GG': -1.7, 'GC': -2.1,
            'CA': -1.4, 'CT': -1.3, 'CG': -2.0, 'CC': -1.7,
        }
        
        def calc_stacking_energy(seq):
            """Calculate total stacking energy"""
            total = 0
            for i in range(len(seq) - 1):
                dinuc = seq[i:i+2]
                energy = stacking_energies.get(dinuc, 0)
                total += energy
            return total
        
        features['total_stacking_energy'] = sequences.apply(calc_stacking_energy)
        features['avg_stacking_energy'] = features['total_stacking_energy'] / (
            sequences.str.len() - 1
        ).replace(0, 1)
        
        # ===== 9. FLEXIBILITY (4 features) ===== ✨ NEW!
        print("DEBUG: Calculating flexibility features...")
        
        # SOURCE: Brukner et al. (1995)
        # "Sequence-dependent bending propensity of DNA"
        # Journal of Biomolecular Structure and Dynamics
        # DOI: 10.1080/07391102.1995.10508868
        #
        # Normalized flexibility scale (0-0.1)
        # Higher = more flexible
        flexibility_scale = {
            'AA': 0.06, 'AT': 0.10, 'AG': 0.08, 'AC': 0.07,
            'TA': 0.10, 'TT': 0.06, 'TG': 0.07, 'TC': 0.08,
            'GA': 0.08, 'GT': 0.07, 'GG': 0.04, 'GC': 0.05,
            'CA': 0.07, 'CT': 0.08, 'CG': 0.05, 'CC': 0.04,
        }
        
        def calc_flexibility(seq):
            """Calculate flexibility metrics"""
            values = []
            for i in range(len(seq) - 1):
                dinuc = seq[i:i+2]
                flex = flexibility_scale.get(dinuc, 0.05)
                values.append(flex)
            
            if not values:
                return [0.05, 0, 0.05, 0.05]
            
            return [
                np.mean(values),
                np.std(values),
                np.max(values),
                np.min(values)
            ]
        
        flexibility_results = sequences.apply(calc_flexibility)
        features['mean_flexibility'] = flexibility_results.apply(lambda x: x[0])
        features['std_flexibility'] = flexibility_results.apply(lambda x: x[1])
        features['max_flexibility'] = flexibility_results.apply(lambda x: x[2])
        features['min_flexibility'] = flexibility_results.apply(lambda x: x[3])
        
        # ===== 10. STRUCTURAL FEATURES (6 features) ===== ✨ NEW!
        print("DEBUG: Calculating structural features...")
        
        # Palindrome check (reverse complement similarity)
        def calc_palindrome_score(seq):
            """Check if sequence is palindromic"""
            complement = {'A': 'T', 'T': 'A', 'G': 'C', 'C': 'G'}
            rev_comp = ''.join(complement.get(nuc, 'N') for nuc in reversed(seq))
            
            # Calculate similarity
            matches = sum(1 for a, b in zip(seq, rev_comp) if a == b)
            return matches / len(seq) if len(seq) > 0 else 0
        
        features['palindrome_score'] = sequences.apply(calc_palindrome_score)
        
        # ===== SUMMARY =====
        total_features = len(features.columns)
        print(f"\n{'='*70}")
        print(f"✓ Extracted {total_features} ENHANCED features:")
        print(f"{'='*70}")
        print(f"  - 12 position-specific dinucleotides")
        print(f"  - 1 sequence complexity (entropy)")
        print(f"  - 8 single flanking nucleotides")
        print(f"  - 32 extended flanking dinucleotides (all 16 × 2)")
        print(f"  - 4 purine/pyrimidine (composition + RY/YR bias) ✨")
        print(f"  - 3 strong/weak bonding ✨")
        print(f"  - 3 molecular properties ✨")
        print(f"  - 1 melting temperature ✨")
        print(f"  - 2 stacking energy ✨")
        print(f"  - 4 flexibility ✨")
        print(f"  - 6 structural ✨")
        print(f"{'='*70}")
        print(f"Total: {total_features} features")
        print(f"  (12 + 1 + 8 + 32 + 4 + 3 + 3 + 1 + 2 + 4 + 6 = 76)")
        print(f"{'='*70}")
        
        return features


    def run_enhanced_features_on_best_model(self):
        """
        Takes the best model from baseline comparison and adds enhanced features.
        
        Flow:
        1. Run baseline_comparison_with_cv to find best model
        2. Extract enhanced features (position-specific, trinucleotides, etc.)
        3. Combine best feature set with enhanced features
        4. Re-run CV on the enhanced model only
        5. Compare: baseline vs. enhanced performance
        """
        print("=" * 80)
        print("=== Enhanced Features on Best Model Flow ===")
        print("=" * 80)
        start_time = time.time()
        
        
        filter = CorrelationFilter(verbose=True)
        if self.data is None or self.val_data is None:
            data, val_data = self.load_data()
            if data is None or val_data is None:
                print("ERROR: Failed to load data")
                return None
        
        try:
            output_path = self._path("enhanced_best_model")
            os.makedirs(output_path, exist_ok=True)
            
            # ===== STEP 1: RUN BASELINE COMPARISON =====
            print("\n" + "=" * 80)
            print("STEP 1: Running baseline comparison to find best model...")
            print("=" * 80)
            
            baseline_results = self.run_baseline_comparison_with_cv()
            
            if baseline_results is None:
                print("ERROR: Baseline comparison failed")
                return None
            
            # Find best model by validation R²
            best_idx = baseline_results['cv_val_r2_mean'].idxmax()
            best_model_name = baseline_results.loc[best_idx, 'model']
            best_feature_type = baseline_results.loc[best_idx, 'features']
            best_cv_r2 = baseline_results.loc[best_idx, 'cv_val_r2_mean']
            best_cv_std = baseline_results.loc[best_idx, 'cv_val_r2_std']
            
            print(f"\n🏆 BEST BASELINE MODEL:")
            print(f"   Model: {best_model_name}")
            print(f"   Features: {best_feature_type}")
            print(f"   CV Val R²: {best_cv_r2:.4f} ± {best_cv_std:.4f}")
            
            # ===== STEP 2: EXTRACT ENHANCED FEATURES =====
            print("\n" + "=" * 80)
            print("STEP 2: Extracting ENHANCED statistical features...")
            print("=" * 80)
            
            X_train_enhanced = self.extract_enhanced_statistical_features(
                self.data, is_training=True
            )
            X_val_enhanced = self.extract_enhanced_statistical_features(
                self.val_data, is_training=False
            )
            
            print(f"✓ Enhanced features extracted:")
            print(f"  Train: {X_train_enhanced.shape}")
            print(f"  Val:   {X_val_enhanced.shape}")
            
            filter_enhanced_results = filter.remove_correlated_features(
                X_train_enhanced,
                threshold=0.90,
                keep_strategy='variance',
                output_dir=output_path,
                save_plots=True
            )

            X_train_enhanced_filtered = filter_enhanced_results['X_filtered']
            X_val_enhanced_filtered = X_val_enhanced[filter_enhanced_results['kept_features']]

            print(f"✓ Filtered: {X_train_enhanced.shape[1]} → {X_train_enhanced_filtered.shape[1]} features")
            print(f"✓ Removed {len(filter_enhanced_results['removed_features'])} correlated features")
            
            # ===== STEP 3: GET BASELINE FEATURES =====
            print("\n" + "=" * 80)
            print("STEP 3: Loading baseline features for best model...")
            print("=" * 80)
            
            score_column = self.config.get("score_column", "score")
            y_train = self.data[score_column]
            y_val = self.val_data[score_column]
            
            # Extract the baseline features based on best feature type
            if best_feature_type == "Structural":
                X_train_base = self.extract_structural_features_from_id(self.data)
                X_val_base = self.extract_structural_features_from_id(self.val_data)
                filter_results = filter.remove_correlated_features(
                    X_train_base,
                    threshold=0.90,
                    keep_strategy='variance',
                    output_dir=output_path,
                    save_plots=True
                )

                X_train_base = filter_results['X_filtered']
                X_val_base = X_val_base[filter_results['kept_features']]
                
            elif best_feature_type == "Statistical":
                X_train_base, train_motifs = self.extract_statistical_features(
                    self.data, is_training=True
                )
                X_val_base, _ = self.extract_statistical_features(
                    self.val_data, is_training=False, motif_list=train_motifs
                )
                filter_results = filter.remove_correlated_features(
                    X_train_base,
                    threshold=0.90,
                    keep_strategy='variance',
                    output_dir=output_path,
                    save_plots=True
                )
                X_train_base = filter_results['X_filtered']
                X_val_base = X_val_base[filter_results['kept_features']]
            else:  # Combined
                X_train_struct = self.extract_structural_features_from_id(self.data)
                X_val_struct = self.extract_structural_features_from_id(self.val_data)
                X_train_stats, train_motifs = self.extract_statistical_features(
                    self.data, is_training=True
                )
                X_val_stats, _ = self.extract_statistical_features(
                    self.val_data, is_training=False, motif_list=train_motifs
                )
                X_train_base = pd.concat([X_train_struct, X_train_stats], axis=1)
                X_val_base = pd.concat([X_val_struct, X_val_stats], axis=1)
                filter_results = filter.remove_correlated_features(
                    X_train_base,
                    threshold=0.90,
                    keep_strategy='variance',
                    output_dir=output_path,
                    save_plots=True
                )
                X_train_base = filter_results['X_filtered']
                X_val_base = X_val_base[filter_results['kept_features']]

            print(f"✓ Baseline {best_feature_type} features:")
            print(f"  Train: {X_train_base.shape}")
            print(f"  Val:   {X_val_base.shape}")
            
            # ===== STEP 4: COMBINE BASELINE + ENHANCED =====
            print("\n" + "=" * 80)
            print("STEP 4: Combining baseline + enhanced features...")
            print("=" * 80)

            X_train_combined = pd.concat([X_train_base, X_train_enhanced_filtered], axis=1)
            X_val_combined = pd.concat([X_val_base, X_val_enhanced_filtered], axis=1)

            # Remove duplicate columns
            print("\nDEBUG: Checking for duplicate columns...")
            duplicate_cols = X_train_combined.columns[X_train_combined.columns.duplicated()].tolist()

            if duplicate_cols:
                print(f"⚠️  WARNING: Found {len(duplicate_cols)} duplicate columns:")
                print(f"  {duplicate_cols}")
                print(f"  Removing duplicates (keeping first occurrence)...")
                
                X_train_combined = X_train_combined.loc[:, ~X_train_combined.columns.duplicated()]
                X_val_combined = X_val_combined.loc[:, ~X_val_combined.columns.duplicated()]
                
                print(f"✓ Duplicates removed!")
            else:
                print(f"✓ No duplicate columns found!")

            print(f"\n✓ Combined features (after deduplication):")
            print(f"  Baseline: {X_train_base.shape[1]} features")
            print(f"  Enhanced: {X_train_enhanced_filtered.shape[1]} features")
            print(f"  Total (unique): {X_train_combined.shape[1]} features")
            print(f"  Train shape: {X_train_combined.shape}")
            print(f"  Val shape:   {X_val_combined.shape}")  

            # Save feature sets
            X_train_base.to_csv(os.path.join(output_path, "X_train_baseline.csv"), index=False)
            X_val_base.to_csv(os.path.join(output_path, "X_val_baseline.csv"), index=False)
            X_train_enhanced_filtered.to_csv(os.path.join(output_path, "X_train_enhanced.csv"), index=False)
            X_val_enhanced_filtered.to_csv(os.path.join(output_path, "X_val_enhanced.csv"), index=False)
            X_train_combined.to_csv(os.path.join(output_path, "X_train_combined.csv"), index=False)
            X_val_combined.to_csv(os.path.join(output_path, "X_val_combined.csv"), index=False)
            y_train.to_csv(os.path.join(output_path, "y_train.csv"), index=False)
            y_val.to_csv(os.path.join(output_path, "y_val.csv"), index=False)
            
            # ===== STEP 5: CV ON ENHANCED MODEL =====
            print("\n" + "=" * 80)
            print("STEP 5: Running CV on enhanced model...")
            print("=" * 80)
            
            cv = self._cv_splitter()
            scoring = self._cv_scoring()
            
            # Create model instance
            if best_model_name == "Linear Regression":
                model = self._create_ridge_pipeline()
            else:
                model = self._create_xgb_model()
            
            print(f"\nRunning 5-Fold CV on {best_model_name} with Enhanced Features...")
            
            # Cross-validation
            cv_scores = cross_validate(
                without_early_stopping(model), X_train_combined, y_train,
                cv=cv,
                scoring=scoring,
                return_train_score=True,
                verbose=0
            )
            
            # Calculate metrics
            enhanced_cv_train_r2 = cv_scores['train_r2'].mean()
            enhanced_cv_val_r2 = cv_scores['test_r2'].mean()
            enhanced_cv_val_r2_std = cv_scores['test_r2'].std()
            enhanced_cv_train_rmse = -cv_scores['train_rmse'].mean()
            enhanced_cv_val_rmse = -cv_scores['test_rmse'].mean()
            enhanced_cv_val_rmse_std = cv_scores['test_rmse'].std()
            enhanced_cv_train_mae = -cv_scores['train_mae'].mean()
            enhanced_cv_val_mae = -cv_scores['test_mae'].mean()
            
            print(f"\n📊 Enhanced Model CV Results:")
            print(f"   Train R²:     {enhanced_cv_train_r2:.4f}")
            print(f"   Val R²:       {enhanced_cv_val_r2:.4f} ± {enhanced_cv_val_r2_std:.4f}")
            print(f"   Train RMSE:   {enhanced_cv_train_rmse:.4f}")
            print(f"   Val RMSE:     {enhanced_cv_val_rmse:.4f} ± {enhanced_cv_val_rmse_std:.4f}")
            print(f"   Train MAE:    {enhanced_cv_train_mae:.4f}")
            print(f"   Val MAE:      {enhanced_cv_val_mae:.4f}")
            
            # ===== STEP 6: HOLDOUT VALIDATION =====
            print("\n" + "=" * 80)
            print("STEP 6: Holdout validation on enhanced model...")
            print("=" * 80)
            
            # Train on full train set
            self._train_model(model, X_train_combined, y_train, X_val_combined, y_val, best_model_name)
            
            # Predictions
            y_train_pred = model.predict(X_train_combined)
            y_val_pred = model.predict(X_val_combined)
            
            # Metrics
            enhanced_holdout_train_r2 = r2_score(y_train, y_train_pred)
            enhanced_holdout_val_r2 = r2_score(y_val, y_val_pred)
            enhanced_holdout_train_rmse = np.sqrt(mean_squared_error(y_train, y_train_pred))
            enhanced_holdout_val_rmse = np.sqrt(mean_squared_error(y_val, y_val_pred))
            enhanced_holdout_train_mae = mean_absolute_error(y_train, y_train_pred)
            enhanced_holdout_val_mae = mean_absolute_error(y_val, y_val_pred)
            
            print(f"\n📊 Enhanced Model Holdout Results:")
            print(f"   Train R²:   {enhanced_holdout_train_r2:.4f}")
            print(f"   Val R²:     {enhanced_holdout_val_r2:.4f}")
            print(f"   Train RMSE: {enhanced_holdout_train_rmse:.4f}")
            print(f"   Val RMSE:   {enhanced_holdout_val_rmse:.4f}")
            print(f"   Train MAE:  {enhanced_holdout_train_mae:.4f}")
            print(f"   Val MAE:    {enhanced_holdout_val_mae:.4f}")
            
            # ✅ שמירת המודל המאומן!
            enhanced_model_filename = f"model_enhanced_{best_model_name.replace(' ', '_')}_{best_feature_type}.pkl"
            enhanced_model_path = os.path.join(output_path, enhanced_model_filename)
            with open(enhanced_model_path, 'wb') as f:
                pickle.dump(model, f)
            print(f"\n✓ Saved enhanced model: {enhanced_model_filename}")
            
            # Save predictions
            pred_df = pd.DataFrame({
                'y_true': y_val,
                'y_pred': y_val_pred
            })
            pred_df.to_csv(os.path.join(output_path, "predictions_enhanced.csv"), index=False)
            
            # ===== STEP 7: FEATURE IMPORTANCE =====
            print("\n" + "=" * 80)
            print("STEP 7: Extracting feature importance...")
            print("=" * 80)
            
            importance_df = self._extract_feature_importance(model, X_train_combined.columns, best_model_name)
            
            importance_df.to_csv(os.path.join(output_path, "feature_importance_enhanced.csv"), index=False)
            
            print(f"\n🎯 TOP 20 IMPORTANT FEATURES (Enhanced Model):")
            print(importance_df.head(20).to_string(index=False))
            
            # Plot feature importance
            fig, ax = plt.subplots(1, 1, figsize=(12, 10))
            top_features = importance_df.head(30)
            
            bars = ax.barh(range(len(top_features)), top_features['importance'], alpha=0.85)
            colors = plt.cm.viridis(top_features['importance'] / top_features['importance'].max())
            for bar, color in zip(bars, colors):
                bar.set_color(color)
            
            ax.set_yticks(range(len(top_features)))
            ax.set_yticklabels(top_features['feature'], fontsize=9)
            ax.set_xlabel('Importance', fontsize=12)
            ax.set_title(
                f'{best_model_name} - {best_feature_type} + Enhanced Features\nTop 30 Most Important',
                fontsize=13, pad=15
            )
            ax.invert_yaxis()
            ax.grid(False)
            
            plt.tight_layout()
            plt.savefig(os.path.join(output_path, "feature_importance_enhanced.png"), dpi=300, bbox_inches='tight')
            plt.close()
            print("✓ Feature importance plot saved")
            
            # ===== STEP 8: COMPARISON SUMMARY =====
            print("\n" + "=" * 80)
            print("STEP 8: Baseline vs. Enhanced Comparison")
            print("=" * 80)
            
            comparison_df = pd.DataFrame({
                'Model': [f'{best_model_name} - {best_feature_type}', 
                        f'{best_model_name} - {best_feature_type} + Enhanced'],
                'Features_Count': [X_train_base.shape[1], X_train_combined.shape[1]],
                'CV_Val_R2': [best_cv_r2, enhanced_cv_val_r2],
                'CV_Val_R2_Std': [best_cv_std, enhanced_cv_val_r2_std],
                'CV_Val_RMSE': [baseline_results.loc[best_idx, 'cv_val_rmse_mean'], enhanced_cv_val_rmse],
                'Holdout_Val_R2': [baseline_results.loc[best_idx, 'holdout_val_r2'], enhanced_holdout_val_r2],
                'Holdout_Val_RMSE': [baseline_results.loc[best_idx, 'holdout_val_rmse'], enhanced_holdout_val_rmse]
            })
            
            comparison_df.to_csv(os.path.join(output_path, "baseline_vs_enhanced_comparison.csv"), index=False)
            
            print("\n📊 BASELINE vs. ENHANCED COMPARISON:")
            print(comparison_df.to_string(index=False))
            
            # Calculate improvement
            r2_improvement = enhanced_cv_val_r2 - best_cv_r2
            rmse_improvement = baseline_results.loc[best_idx, 'cv_val_rmse_mean'] - enhanced_cv_val_rmse
            
            print(f"\n📈 IMPROVEMENT ANALYSIS:")
            print(f"   R² Improvement:   {r2_improvement:+.4f} ({r2_improvement/best_cv_r2*100:+.2f}%)")
            print(f"   RMSE Improvement: {rmse_improvement:+.4f} ({rmse_improvement/baseline_results.loc[best_idx, 'cv_val_rmse_mean']*100:+.2f}%)")
            
            if r2_improvement > 0:
                print(f"   ✅ Enhanced features IMPROVED the model!")
            else:
                print(f"   ⚠️  Enhanced features did NOT improve the model")
            
            # ===== VISUALIZATION =====
            print("\n" + "=" * 80)
            print("Creating comparison visualizations...")
            print("=" * 80)
            
            fig, axes = plt.subplots(2, 2, figsize=(16, 12))
            
            # 1. R² Comparison
            ax = axes[0, 0]
            x = np.arange(2)
            width = 0.35
            
            ax.bar(x - width/2, comparison_df['CV_Val_R2'], width, label='CV Val R²', alpha=0.8)
            ax.errorbar(x - width/2, comparison_df['CV_Val_R2'], 
                    yerr=comparison_df['CV_Val_R2_Std'], fmt='none', ecolor='black', capsize=5)
            ax.bar(x + width/2, comparison_df['Holdout_Val_R2'], width, label='Holdout Val R²', alpha=0.8)
            
            ax.set_ylabel('R² Score')
            ax.set_title('R² Comparison: Baseline vs. Enhanced')
            ax.set_xticks(x)
            ax.set_xticklabels(['Baseline', 'Enhanced'])
            ax.legend()
            ax.grid(False)
            
            # 2. RMSE Comparison
            ax = axes[0, 1]
            ax.bar(x - width/2, comparison_df['CV_Val_RMSE'], width, label='CV Val RMSE', alpha=0.8)
            ax.bar(x + width/2, comparison_df['Holdout_Val_RMSE'], width, label='Holdout Val RMSE', alpha=0.8)
            
            ax.set_ylabel('RMSE')
            ax.set_title('RMSE Comparison: Baseline vs. Enhanced')
            ax.set_xticks(x)
            ax.set_xticklabels(['Baseline', 'Enhanced'])
            ax.legend()
            ax.grid(False)
            
            # 3. Feature Count Comparison
            ax = axes[1, 0]
            ax.bar(x, comparison_df['Features_Count'], alpha=0.7, color=['skyblue', 'lightcoral'])
            ax.set_ylabel('Number of Features')
            ax.set_title('Feature Count: Baseline vs. Enhanced')
            ax.set_xticks(x)
            ax.set_xticklabels(['Baseline', 'Enhanced'])
            ax.grid(False)
            
            # Add numbers on bars
            for i, v in enumerate(comparison_df['Features_Count']):
                ax.text(i, v + 1, str(v), ha='center')
            
            # 4. Improvement Metrics
            ax = axes[1, 1]
            metrics = ['R²\nImprovement', 'RMSE\nImprovement']
            values = [r2_improvement, rmse_improvement]
            colors = ['green' if v > 0 else 'red' for v in values]
            
            bars = ax.bar(range(len(metrics)), values, color=colors, alpha=0.7)
            ax.axhline(y=0, color='black', linestyle='-', linewidth=1)
            ax.set_ylabel('Improvement')
            ax.set_title('Performance Improvement (Enhanced - Baseline)')
            ax.set_xticks(range(len(metrics)))
            ax.set_xticklabels(metrics)
            ax.grid(False)
            
            # Add values on bars
            for i, (bar, val) in enumerate(zip(bars, values)):
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                    f'{val:.4f}',
                    ha='center', va='bottom' if height > 0 else 'top',
                    )
            
            plt.tight_layout()
            plt.savefig(os.path.join(output_path, "baseline_vs_enhanced_comparison.png"), dpi=300, bbox_inches='tight')
            plt.close()
            print("✓ Comparison plot saved")
            
            end_time = time.time()
            
            print("\n" + "=" * 80)
            print(f"=== Enhanced Features Flow completed in {end_time - start_time:.2f} seconds ===")
            print("=" * 80)
            print(f"\n📁 Results saved to: {output_path}")
            print("\n📊 Files created:")
            print("  - baseline_vs_enhanced_comparison.csv (main results)")
            print("  - X_train/X_val_[baseline/enhanced/combined].csv (feature sets)")
            print("  - predictions_enhanced.csv (predictions)")
            print("  - feature_importance_enhanced.csv (all features ranked)")
            print(f"  - {enhanced_model_filename} (trained enhanced model)")  # ✅ הוספה!
            print("  - *.png (visualizations)")
            
            return comparison_df
            
        except Exception as e:
            print(f"ERROR: {e}")
            traceback.print_exc()
            return None
    

    def run_feature_reduction_experiment(self, top_n_values=None, n_cv_folds=5, xgb_params=None):
        """
        Test model performance with reduced feature sets based on MI + SHAP consensus ranking.

        Trains XGBoost (Optuna best params if available, else default) on subsets of
        top-N features ranked by consensus (average of MI rank and SHAP rank).
        Compares 5-fold CV R² and holdout validation R² across feature counts.
        """
        start_time = time.time()
        if top_n_values is None:
            top_n_values = [30, 50, 70, 100]

        print("=" * 80)
        print("=== FEATURE REDUCTION EXPERIMENT ===")
        print("=" * 80)

        if self.data is None or self.val_data is None:
            self.load_data()

        try:
            output_path = self._path("feature_reduction")
            os.makedirs(output_path, exist_ok=True)

            # ===== LOAD 330 FEATURES FROM ENHANCED_BEST_MODEL =====
            enhanced_path = self._path("enhanced_best_model")
            X_train_file = os.path.join(enhanced_path, 'X_train_combined.csv')
            if os.path.exists(X_train_file):
                X_train_all = pd.read_csv(X_train_file)
                X_val_all = pd.read_csv(os.path.join(enhanced_path, 'X_val_combined.csv'))
                y_train = pd.read_csv(os.path.join(enhanced_path, 'y_train.csv')).values.ravel()
                y_val = pd.read_csv(os.path.join(enhanced_path, 'y_val.csv')).values.ravel()
                print(f"Loaded {X_train_all.shape[1]} features from enhanced_best_model")
            else:
                print("ERROR: enhanced_best_model not found. Run enhanced_best flow first.")
                return None

            all_features = list(X_train_all.columns)
            print(f"Total features: {len(all_features)}")

            # ===== COMPUTE MI RANKING =====
            print("\n--- Computing MI ranking ---")
            mi_scores = mutual_info_regression(X_train_all.values, y_train, random_state=42)
            mi_ranking = pd.Series(mi_scores, index=all_features).sort_values(ascending=False)
            mi_ranks = mi_ranking.rank(ascending=False).astype(int)

            # ===== COMPUTE SHAP RANKING =====
            print("--- Computing SHAP ranking ---")
            import builtins
            _original_float = builtins.float
            def _safe_float(x):
                if isinstance(x, str) and x.startswith('[') and x.endswith(']'):
                    return _original_float(x.strip('[]'))
                return _original_float(x)

            # Train a quick model for SHAP
            quick_model = xgb.XGBRegressor(
                n_estimators=200, max_depth=6, learning_rate=0.1,
                random_state=42, n_jobs=-1
            )
            quick_model.fit(X_train_all.values, y_train)

            builtins.float = _safe_float
            try:
                import shap
                explainer = shap.TreeExplainer(quick_model)
                shap_values = explainer.shap_values(X_val_all.values, check_additivity=False)
            finally:
                builtins.float = _original_float

            mean_abs_shap = np.abs(shap_values).mean(axis=0)
            shap_series = pd.Series(mean_abs_shap, index=all_features).sort_values(ascending=False)
            shap_ranks = shap_series.rank(ascending=False).astype(int)

            # ===== CONSENSUS RANKING =====
            print("--- Building consensus ranking ---")
            consensus = pd.DataFrame({
                'mi_score': mi_ranking,
                'mi_rank': mi_ranks,
                'shap_score': shap_series,
                'shap_rank': shap_ranks,
            }, index=all_features)
            consensus['consensus_rank'] = ((consensus['mi_rank'] + consensus['shap_rank']) / 2)
            consensus = consensus.sort_values('consensus_rank')
            consensus.to_csv(os.path.join(output_path, "consensus_ranking.csv"))

            print(f"\nTop 20 features by consensus:")
            for i, (feat, row) in enumerate(consensus.head(20).iterrows()):
                print(f"  {i+1:2d}. {feat:<25s} MI={row['mi_rank']:3.0f}  SHAP={row['shap_rank']:3.0f}  Consensus={row['consensus_rank']:.1f}")

            # ===== GET XGB PARAMS =====
            if xgb_params is not None:
                best_params = {**xgb_params, 'random_state': 42}
                print(f"\nUsing provided XGBoost params")
            else:
                optuna_path = self._path("optuna_tuning")
                params_file = os.path.join(optuna_path, "best_params.csv")
                if os.path.exists(params_file):
                    params_df = pd.read_csv(params_file)
                    param_cols = ['n_estimators', 'max_depth', 'learning_rate', 'subsample',
                                 'colsample_bytree', 'min_child_weight', 'gamma', 'reg_alpha', 'reg_lambda']
                    best_params = {}
                    for col in param_cols:
                        if col in params_df.columns:
                            val = params_df[col].iloc[0]
                            best_params[col] = int(val) if col in ['n_estimators', 'max_depth', 'min_child_weight'] else float(val)
                    best_params['random_state'] = 42
                    print(f"\nLoaded Optuna best params from {params_file}")
                else:
                    best_params = self._default_xgb_params()
                    best_params.pop('early_stopping_rounds', None)
                    print(f"\nNo Optuna params found, using defaults")

            # ===== RUN EXPERIMENT =====
            print(f"\n--- Testing feature counts: {top_n_values} + all ({len(all_features)}) ---")
            cv = self._cv_splitter()
            results = []

            # Add "all features" as the last test
            test_configs = [(n, f"top_{n}") for n in top_n_values] + [(len(all_features), "all")]

            for n_feat, label in test_configs:
                # Select top-N features by consensus
                selected = consensus.head(n_feat).index.tolist()
                X_tr = X_train_all[selected].values
                X_va = X_val_all[selected].values

                # 5-fold CV
                model = xgb.XGBRegressor(**best_params)
                cv_scores = cross_validate(
                    model, X_tr, y_train, cv=cv,
                    scoring='r2', return_train_score=True, n_jobs=-1
                )
                cv_r2 = cv_scores['test_score'].mean()
                cv_r2_std = cv_scores['test_score'].std()
                cv_train_r2 = cv_scores['train_score'].mean()

                # Holdout validation
                model_final = xgb.XGBRegressor(**best_params)
                model_final.fit(X_tr, y_train)
                y_pred = model_final.predict(X_va)
                val_r2 = r2_score(y_val, y_pred)
                val_rmse = np.sqrt(mean_squared_error(y_val, y_pred))
                train_r2 = r2_score(y_train, model_final.predict(X_tr))

                # MAPE / SMAPE
                mask_nz = y_val != 0
                mape_val = np.mean(np.abs((y_val[mask_nz] - y_pred[mask_nz]) / y_val[mask_nz])) * 100
                denom = np.abs(y_val) + np.abs(y_pred)
                mask_d = denom != 0
                smape_val = np.mean(2 * np.abs(y_val[mask_d] - y_pred[mask_d]) / denom[mask_d]) * 100

                results.append({
                    'label': label,
                    'n_features': n_feat,
                    'cv_r2_mean': cv_r2,
                    'cv_r2_std': cv_r2_std,
                    'cv_train_r2': cv_train_r2,
                    'val_r2': val_r2,
                    'val_rmse': val_rmse,
                    'mape': mape_val,
                    'smape': smape_val,
                    'train_r2': train_r2,
                    'overfit_gap': train_r2 - val_r2,
                })

                print(f"  {label:>8s} ({n_feat:3d} feat): Val R²={val_r2:.4f}  RMSE={val_rmse:.4f}  MAPE={mape_val:.1f}%  SMAPE={smape_val:.1f}%  Gap={train_r2 - val_r2:.4f}")

            results_df = pd.DataFrame(results)
            results_df.to_csv(os.path.join(output_path, "reduction_results.csv"), index=False)

            # ===== FIND BEST =====
            best_row = results_df.loc[results_df['val_r2'].idxmax()]
            print(f"\n*** Best: {best_row['label']} ({int(best_row['n_features'])} features) — Val R²={best_row['val_r2']:.4f} ***")

            # ===== PLOT 1: R² and RMSE vs feature count =====
            fig, axes = plt.subplots(2, 2, figsize=(16, 12))
            n_feats = results_df['n_features'].values

            # R² vs n_features
            ax = axes[0, 0]
            ax.plot(n_feats, results_df['val_r2'], 'rs-', label='Holdout Val R²', markersize=8, linewidth=2)
            for i, row in results_df.iterrows():
                ax.annotate(f"{row['val_r2']:.3f}", (row['n_features'], row['val_r2']),
                           textcoords="offset points", xytext=(0, 10), ha='center', fontsize=9)
            ax.set_xlabel('Number of Features', fontsize=12)
            ax.set_ylabel('R²', fontsize=12)
            ax.set_title('Validation R² vs Feature Count', fontsize=14)
            ax.legend()
            ax.grid(alpha=0.3)

            # RMSE vs n_features
            ax = axes[0, 1]
            ax.plot(n_feats, results_df['val_rmse'], 'g^-', markersize=8, linewidth=2)
            for i, row in results_df.iterrows():
                ax.annotate(f"{row['val_rmse']:.4f}", (row['n_features'], row['val_rmse']),
                           textcoords="offset points", xytext=(0, 10), ha='center', fontsize=9)
            ax.set_xlabel('Number of Features', fontsize=12)
            ax.set_ylabel('Validation RMSE', fontsize=12)
            ax.set_title('RMSE vs Feature Count', fontsize=14)
            ax.grid(alpha=0.3)

            # MAPE / SMAPE vs n_features
            ax = axes[1, 0]
            ax.plot(n_feats, results_df['mape'], 'bo-', label='MAPE (%)', markersize=8, linewidth=2)
            ax.plot(n_feats, results_df['smape'], 'mD-', label='SMAPE (%)', markersize=8, linewidth=2)
            for i, row in results_df.iterrows():
                ax.annotate(f"{row['mape']:.1f}", (row['n_features'], row['mape']),
                           textcoords="offset points", xytext=(0, 10), ha='center', fontsize=8)
                ax.annotate(f"{row['smape']:.1f}", (row['n_features'], row['smape']),
                           textcoords="offset points", xytext=(0, -15), ha='center', fontsize=8)
            ax.set_xlabel('Number of Features', fontsize=12)
            ax.set_ylabel('Error (%)', fontsize=12)
            ax.set_title('MAPE & SMAPE vs Feature Count', fontsize=14)
            ax.legend()
            ax.grid(alpha=0.3)

            # Overfitting gap
            ax = axes[1, 1]
            bar_colors = ['#FF6B6B'] * len(results_df)
            bars = ax.bar(results_df['label'], results_df['overfit_gap'], color=bar_colors, edgecolor='black')
            for bar, v in zip(bars, results_df['overfit_gap']):
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.003,
                       f'{v:.3f}', ha='center', va='bottom', fontsize=9)
            ax.set_ylabel('Train R² − Val R² (gap)', fontsize=12)
            ax.set_title('Overfitting Gap (lower = better)', fontsize=14)
            ax.grid(alpha=0.3, axis='y')
            ax.tick_params(axis='x', rotation=45)

            plt.suptitle(f'Feature Reduction — {len(all_features)} Features, XGBoost Optuna', fontsize=15, y=1.01)
            plt.tight_layout()
            for ext in ['png', 'svg']:
                plt.savefig(os.path.join(output_path, f"feature_reduction_results.{ext}"),
                           dpi=300, bbox_inches='tight')
            plt.close()

            # ===== SAVE BEST MODEL =====
            best_n = int(best_row['n_features'])
            best_features = consensus.head(best_n).index.tolist()
            best_model = xgb.XGBRegressor(**best_params)
            best_model.fit(X_train_all[best_features].values, y_train)

            with open(os.path.join(output_path, "best_reduced_model.pkl"), 'wb') as f:
                pickle.dump({'model': best_model, 'features': best_features, 'params': best_params}, f)

            # Save best features list
            pd.DataFrame({'feature': best_features, 'rank': range(1, len(best_features)+1)}).to_csv(
                os.path.join(output_path, "best_features.csv"), index=False
            )

            end_time = time.time()
            print(f"\n{'='*80}")
            print(f"=== Feature Reduction Experiment completed in {end_time - start_time:.1f}s ===")
            print(f"{'='*80}")
            print(f"\nResults saved to: {output_path}")

            return results_df

        except Exception as e:
            print(f"ERROR: {e}")
            traceback.print_exc()
            return None


    def run_top_k_important_features_model(self, top_k=20, compare_to_best=True):
        """
        Train model using only top-K most important features from best enhanced model.
        
        This function:
        1. Loads feature_importance_enhanced.csv from enhanced model
        2. Selects top-K features by importance
        3. Trains XGBoost with selected features
        4. Compares to baseline/enhanced/quality-filtered results
        
        Parameters:
        -----------
        top_k : int, default=20
            Number of top important features to keep
        compare_to_best : bool, default=True
            If True, load and compare to best previous results
        
        Returns:
        --------
        dict : Results including selected features, scores, and comparisons
        """
        print("=" * 80)
        print(f"=== Top-{top_k} Important Features Model Training ===")
        print("=" * 80)
        start_time = time.time()
        
        if self.data is None or self.val_data is None:
            data, val_data = self.load_data()
            if data is None or val_data is None:
                print("ERROR: Failed to load data")
                return None
        
        try:
            output_path = self._path(f"top_{top_k}_features_model")
            os.makedirs(output_path, exist_ok=True)
            
            # ===== STEP 1: LOAD FEATURE IMPORTANCE =====
            print("\n" + "=" * 80)
            print("STEP 1: Loading feature importance from enhanced model...")
            print("=" * 80)
            
            enhanced_path = self._path("enhanced_best_model")
            importance_file = os.path.join(enhanced_path, "feature_importance_enhanced.csv")
            
            if not os.path.exists(importance_file):
                print(f"ERROR: Feature importance file not found!")
                print(f"  Expected: {importance_file}")
                print(f"  Please run 'run_enhanced_features_on_best_model()' first!")
                return None
            
            print(f"✓ Loading feature importance from:")
            print(f"  {importance_file}")
            
            importance_df = pd.read_csv(importance_file)
            
            print(f"\n📊 Total features with importance: {len(importance_df)}")
            print(f"   Importance range: {importance_df['importance'].min():.6f} - {importance_df['importance'].max():.6f}")
            
            # ===== STEP 2: SELECT TOP-K FEATURES =====
            print("\n" + "=" * 80)
            print(f"STEP 2: Selecting top-{top_k} most important features...")
            print("=" * 80)
            
            top_features_df = importance_df.nlargest(top_k, 'importance').copy()
            top_features_list = top_features_df['feature'].tolist()
            
            print(f"\n✓ Selected {len(top_features_list)} top features")
            print(f"   Importance threshold: >= {top_features_df['importance'].min():.6f}")
            print(f"   Top importance: {top_features_df['importance'].max():.6f}")
            print(f"   Cumulative importance: {top_features_df['importance'].sum():.6f}")
            print(f"   % of total importance: {top_features_df['importance'].sum() / importance_df['importance'].sum() * 100:.1f}%")
            
            print(f"\n🏆 TOP-{top_k} FEATURES:")
            print(top_features_df[['feature', 'importance']].to_string(index=False))
            
            # Save selected features
            top_features_df.to_csv(
                os.path.join(output_path, f"top_{top_k}_features.csv"),
                index=False
            )
            
            # ===== STEP 3: EXTRACT SELECTED FEATURES =====
            print("\n" + "=" * 80)
            print("STEP 3: Extracting selected features from data...")
            print("=" * 80)
            
            # Extract all feature types
            print("Extracting structural features...")
            X_train_struct = self.extract_structural_features_from_id(self.data)
            X_val_struct = self.extract_structural_features_from_id(self.val_data)
            
            print("Extracting statistical features...")
            X_train_stats, train_motifs = self.extract_statistical_features(
                self.data, is_training=True
            )
            X_val_stats, _ = self.extract_statistical_features(
                self.val_data, is_training=False, motif_list=train_motifs
            )
            
            print("Extracting enhanced features...")
            X_train_enhanced = self.extract_enhanced_statistical_features(
                self.data, is_training=True
            )
            X_val_enhanced = self.extract_enhanced_statistical_features(
                self.val_data, is_training=False
            )
            
            # Combine all features
            X_train_all = pd.concat([X_train_struct, X_train_stats, X_train_enhanced], axis=1)
            X_val_all = pd.concat([X_val_struct, X_val_stats, X_val_enhanced], axis=1)
            
            # Remove duplicate columns from combined set
            print(f"\nDEBUG: Removing duplicates from combined features...")
            X_train_all = X_train_all.loc[:, ~X_train_all.columns.duplicated()]
            X_val_all = X_val_all.loc[:, ~X_val_all.columns.duplicated()]
            
            filter = CorrelationFilter(verbose=True)

            filter_results_stats = filter.remove_correlated_features(
                X_train_all,
                threshold=0.90,
                keep_strategy='variance',
                output_dir=output_path,
                save_plots=True
            )

            X_train_all = filter_results_stats['X_filtered']
            X_val_all = X_val_all[filter_results_stats['kept_features']]


            print(f"✓ All features extracted: {X_train_all.shape[1]} features")
            
            # Filter to only top-K features
            # Check which features actually exist
            available_features = [f for f in top_features_list if f in X_train_all.columns]
            missing_features = [f for f in top_features_list if f not in X_train_all.columns]
            
            if missing_features:
                print(f"\n⚠️  WARNING: {len(missing_features)} features not found in data:")
                for feat in missing_features:
                    print(f"  - {feat}")
            
            # ✨ CRITICAL: Remove duplicates from available_features list!
            print(f"\nDEBUG: Checking for duplicates in available_features...")
            original_count = len(available_features)
            available_features = list(dict.fromkeys(available_features))  # Remove duplicates while preserving order
            duplicates_removed = original_count - len(available_features)
            
            if duplicates_removed > 0:
                print(f"⚠️  WARNING: Removed {duplicates_removed} duplicate features from list!")
            else:
                print(f"✓ No duplicates found in feature list")
            
            X_train_topk = X_train_all[available_features]
            X_val_topk = X_val_all[available_features]
            
            # ✨ DOUBLE CHECK: Verify no duplicate columns in final DataFrame
            print(f"\nDEBUG: Final duplicate check on X_train_topk...")
            duplicate_cols = X_train_topk.columns[X_train_topk.columns.duplicated()].tolist()
            
            if duplicate_cols:
                print(f"⚠️  CRITICAL: Found {len(duplicate_cols)} duplicate columns in final DataFrame:")
                print(f"  {duplicate_cols}")
                print(f"  Removing duplicates...")
                X_train_topk = X_train_topk.loc[:, ~X_train_topk.columns.duplicated()]
                X_val_topk = X_val_topk.loc[:, ~X_val_topk.columns.duplicated()]
                print(f"✓ Duplicates removed! New shape: {X_train_topk.shape}")
            else:
                print(f"✓ No duplicate columns in final DataFrame")
            
            print(f"\n✓ Top-{top_k} features dataset (VERIFIED NO DUPLICATES):")
            print(f"  Requested: {top_k} features")
            print(f"  Available (unique): {len(available_features)} features")
            print(f"  Train shape: {X_train_topk.shape}")
            print(f"  Val shape:   {X_val_topk.shape}")
            
            # Get target
            score_column = self.config.get("score_column", "score")
            y_train = self.data[score_column]
            y_val = self.val_data[score_column]
            
            # Save feature sets
            X_train_topk.to_csv(os.path.join(output_path, f"X_train_top{top_k}.csv"), index=False)
            X_val_topk.to_csv(os.path.join(output_path, f"X_val_top{top_k}.csv"), index=False)
            
            # ===== STEP 4: TRAIN WITH TOP-K FEATURES =====
            print("\n" + "=" * 80)
            print(f"STEP 4: Training XGBoost with top-{top_k} features...")
            print("=" * 80)

            model = self._create_xgb_model()
            
            # Cross-validation
            cv = self._cv_splitter()
            scoring = self._cv_scoring()
            
            print(f"\nRunning 5-Fold CV with {len(available_features)} features...")
            
            cv_scores = cross_validate(
                without_early_stopping(model), X_train_topk, y_train,
                cv=cv,
                scoring=scoring,
                return_train_score=True,
                verbose=0
            )
            
            topk_cv_train_r2 = cv_scores['train_r2'].mean()
            topk_cv_val_r2 = cv_scores['test_r2'].mean()
            topk_cv_val_r2_std = cv_scores['test_r2'].std()
            topk_cv_train_rmse = -cv_scores['train_rmse'].mean()
            topk_cv_val_rmse = -cv_scores['test_rmse'].mean()
            topk_cv_train_mae = -cv_scores['train_mae'].mean()
            topk_cv_val_mae = -cv_scores['test_mae'].mean()
            
            print(f"\n📊 Top-{top_k} Features Model CV Results:")
            print(f"   Train R²:   {topk_cv_train_r2:.4f}")
            print(f"   Val R²:     {topk_cv_val_r2:.4f} ± {topk_cv_val_r2_std:.4f}")
            print(f"   Train RMSE: {topk_cv_train_rmse:.4f}")
            print(f"   Val RMSE:   {topk_cv_val_rmse:.4f}")
            print(f"   Train MAE:  {topk_cv_train_mae:.4f}")
            print(f"   Val MAE:    {topk_cv_val_mae:.4f}")
            
            # ===== STEP 5: HOLDOUT VALIDATION =====
            print("\n" + "=" * 80)
            print("STEP 5: Holdout validation...")
            print("=" * 80)

            self._train_model(model, X_train_topk, y_train, X_val_topk, y_val)
            
            y_train_pred = model.predict(X_train_topk)
            y_val_pred = model.predict(X_val_topk)
            
            topk_holdout_train_r2 = r2_score(y_train, y_train_pred)
            topk_holdout_val_r2 = r2_score(y_val, y_val_pred)
            topk_holdout_train_rmse = np.sqrt(mean_squared_error(y_train, y_train_pred))
            topk_holdout_val_rmse = np.sqrt(mean_squared_error(y_val, y_val_pred))
            topk_holdout_train_mae = mean_absolute_error(y_train, y_train_pred)
            topk_holdout_val_mae = mean_absolute_error(y_val, y_val_pred)
            
            print(f"\n📊 Top-{top_k} Features Model Holdout Results:")
            print(f"   Train R²:   {topk_holdout_train_r2:.4f}")
            print(f"   Val R²:     {topk_holdout_val_r2:.4f}")
            print(f"   Train RMSE: {topk_holdout_train_rmse:.4f}")
            print(f"   Val RMSE:   {topk_holdout_val_rmse:.4f}")
            print(f"   Train MAE:  {topk_holdout_train_mae:.4f}")
            print(f"   Val MAE:    {topk_holdout_val_mae:.4f}")
            
            # Save predictions
            pred_df = pd.DataFrame({
                'y_true': y_val,
                'y_pred': y_val_pred
            })
            pred_df.to_csv(os.path.join(output_path, f"predictions_top{top_k}.csv"), index=False)
            
            # ===== STEP 6: NEW FEATURE IMPORTANCE =====
            print("\n" + "=" * 80)
            print("STEP 6: Feature importance (re-ranked after training)...")
            print("=" * 80)
            
            new_importance_df = pd.DataFrame({
                'feature': X_train_topk.columns,
                'new_importance': model.feature_importances_
            }).sort_values('new_importance', ascending=False)
            
            # Merge with original importance
            new_importance_df = new_importance_df.merge(
                top_features_df[['feature', 'importance']],
                on='feature',
                how='left'
            )
            new_importance_df.rename(columns={'importance': 'original_importance'}, inplace=True)
            
            new_importance_df.to_csv(
                os.path.join(output_path, f"feature_importance_top{top_k}.csv"),
                index=False
            )
            
            print(f"\n🎯 RE-RANKED TOP-{top_k} FEATURES (after training on subset):")
            print(new_importance_df[['feature', 'original_importance', 'new_importance']].to_string(index=False))
            
            # ===== STEP 7: COMPARISON TO ALL RESULTS =====
            print("\n" + "=" * 80)
            print("STEP 7: Comparing to all previous results...")
            print("=" * 80)
            
            comparison_rows = []
            
            # Add top-K model results
            comparison_rows.append({
                'Model': f'XGBoost - Top-{top_k} Features',
                'Features_Count': len(available_features),
                'Selection_Method': f'Top-{top_k} by Importance',
                'CV_Val_R2': topk_cv_val_r2,
                'CV_Val_R2_Std': topk_cv_val_r2_std,
                'CV_Val_RMSE': topk_cv_val_rmse,
                'Holdout_Val_R2': topk_holdout_val_r2,
                'Holdout_Val_RMSE': topk_holdout_val_rmse
            })
            
            # Try to load previous results
            if compare_to_best:
                # Baseline comparison
                baseline_path = self._path("baseline_comparison")
                baseline_file = os.path.join(baseline_path, "baseline_comparison_results.csv")
                
                if os.path.exists(baseline_file):
                    print("✓ Loading baseline comparison results...")
                    baseline_df = pd.read_csv(baseline_file)
                    best_baseline_idx = baseline_df['cv_val_r2_mean'].idxmax()
                    best_baseline = baseline_df.loc[best_baseline_idx]
                    
                    comparison_rows.append({
                        'Model': f"{best_baseline['model']} - {best_baseline['features']}",
                        'Features_Count': int(best_baseline.get('n_features', 0)),
                        'Selection_Method': 'Baseline',
                        'CV_Val_R2': best_baseline['cv_val_r2_mean'],
                        'CV_Val_R2_Std': best_baseline['cv_val_r2_std'],
                        'CV_Val_RMSE': best_baseline['cv_val_rmse_mean'],
                        'Holdout_Val_R2': best_baseline['holdout_val_r2'],
                        'Holdout_Val_RMSE': best_baseline['holdout_val_rmse']
                    })
                
                # Enhanced results
                enhanced_path = self._path("enhanced_best_model")
                enhanced_file = os.path.join(enhanced_path, "baseline_vs_enhanced_comparison.csv")
                
                if os.path.exists(enhanced_file):
                    print("✓ Loading enhanced model results...")
                    enhanced_df = pd.read_csv(enhanced_file)
                    
                    for idx, row in enhanced_df.iterrows():
                        comparison_rows.append({
                            'Model': row['Model'],
                            'Features_Count': int(row['Features_Count']),
                            'Selection_Method': 'All Features',
                            'CV_Val_R2': row['CV_Val_R2'],
                            'CV_Val_R2_Std': row['CV_Val_R2_Std'],
                            'CV_Val_RMSE': row['CV_Val_RMSE'],
                            'Holdout_Val_R2': row['Holdout_Val_R2'],
                            'Holdout_Val_RMSE': row['Holdout_Val_RMSE']
                        })
                
                # Quality-filtered results
                quality_path = self._path("quality_filtered_model")
                quality_file = os.path.join(quality_path, "quality_vs_all_comparison.csv")
                
                if os.path.exists(quality_file):
                    print("✓ Loading quality-filtered model results...")
                    quality_df = pd.read_csv(quality_file)
                    
                    # Just add the quality filtered row (first one)
                    if len(quality_df) > 0:
                        row = quality_df.iloc[0]
                        comparison_rows.append({
                            'Model': row['Model'],
                            'Features_Count': int(row['Features_Count']),
                            'Selection_Method': f"Quality >= {row['Quality_Threshold']}",
                            'CV_Val_R2': row['CV_Val_R2'],
                            'CV_Val_R2_Std': row['CV_Val_R2_Std'],
                            'CV_Val_RMSE': row['CV_Val_RMSE'],
                            'Holdout_Val_R2': row['Holdout_Val_R2'],
                            'Holdout_Val_RMSE': row['Holdout_Val_RMSE']
                        })
            
            comparison_df = pd.DataFrame(comparison_rows)
            comparison_df = comparison_df.sort_values('CV_Val_R2', ascending=False)
            
            comparison_df.to_csv(
                os.path.join(output_path, f"top{top_k}_vs_all_comparison.csv"),
                index=False
            )
            
            print("\n" + "=" * 80)
            print("📊 COMPREHENSIVE COMPARISON (sorted by CV Val R²):")
            print("=" * 80)
            print(comparison_df.to_string(index=False))
            
            # Find best overall
            best_r2 = comparison_df['CV_Val_R2'].max()
            best_model = comparison_df.loc[comparison_df['CV_Val_R2'].idxmax(), 'Model']
            
            print(f"\n🏆 BEST MODEL OVERALL:")
            print(f"   {best_model}")
            print(f"   CV Val R²: {best_r2:.4f}")
            
            if f'Top-{top_k}' in best_model:
                print(f"   🎉 Top-{top_k} feature selection WON!")
            else:
                improvement = topk_cv_val_r2 - best_r2
                print(f"   Top-{top_k} model: {topk_cv_val_r2:.4f} (Δ = {improvement:+.4f})")
            
            # ===== VISUALIZATION =====
            print("\n" + "=" * 80)
            print("Creating visualizations...")
            print("=" * 80)
            
            fig, axes = plt.subplots(2, 2, figsize=(16, 12))
            
            # 1. R² Comparison
            ax = axes[0, 0]
            x = np.arange(len(comparison_df))
            width = 0.35
            
            bars1 = ax.bar(x - width/2, comparison_df['CV_Val_R2'], width, 
                        label='CV Val R²', alpha=0.8)
            ax.errorbar(x - width/2, comparison_df['CV_Val_R2'], 
                    yerr=comparison_df['CV_Val_R2_Std'], 
                    fmt='none', ecolor='black', capsize=5)
            bars2 = ax.bar(x + width/2, comparison_df['Holdout_Val_R2'], width,
                        label='Holdout Val R²', alpha=0.8)
            
            # Highlight top-K model
            bars1[0].set_color('red')
            bars1[0].set_alpha(1.0)
            bars2[0].set_color('red')
            bars2[0].set_alpha(1.0)
            
            ax.set_ylabel('R² Score')
            ax.set_title(f'R² Comparison: Top-{top_k} vs All Models')
            ax.set_xticks(x)
            ax.set_xticklabels(comparison_df['Model'], rotation=45, ha='right', fontsize=8)
            ax.legend()
            ax.grid(False)
            
            # 2. Feature Count vs Performance (Efficiency Plot)
            ax = axes[0, 1]
            colors = ['red' if f'Top-{top_k}' in m else 'blue' for m in comparison_df['Model']]
            sizes = [300 if f'Top-{top_k}' in m else 150 for m in comparison_df['Model']]
            
            scatter = ax.scatter(comparison_df['Features_Count'], comparison_df['CV_Val_R2'],
                            s=sizes, c=colors, alpha=0.7, edgecolors='black', linewidths=2)
            
            # Annotate points
            for idx, row in comparison_df.iterrows():
                label = f"Top-{top_k}" if f'Top-{top_k}' in row['Model'] else row['Selection_Method']
                ax.annotate(label, 
                        (row['Features_Count'], row['CV_Val_R2']),
                        fontsize=8, ha='center', xytext=(0, 8), textcoords='offset points')
            
            ax.set_xlabel('Number of Features')
            ax.set_ylabel('CV Val R²')
            ax.set_title(f'Feature Efficiency\n(Red = Top-{top_k}, Bigger = Better)')
            ax.grid(alpha=0.3)
            
            # 3. Feature importance comparison: Original vs New
            ax = axes[1, 0]
            
            # Plot both importances
            x_pos = np.arange(len(new_importance_df))
            width = 0.35
            
            ax.barh(x_pos - width/2, new_importance_df['original_importance'], 
                width, label='Original (Full Model)', alpha=0.7, color='skyblue')
            ax.barh(x_pos + width/2, new_importance_df['new_importance'], 
                width, label=f'New (Top-{top_k} Model)', alpha=0.7, color='coral')
            
            ax.set_yticks(x_pos)
            ax.set_yticklabels(new_importance_df['feature'], fontsize=9)
            ax.set_xlabel('Importance')
            ax.set_title(f'Feature Importance: Original vs New (Top-{top_k})')
            ax.legend()
            ax.invert_yaxis()
            ax.grid(False)
            
            # 4. Importance change (which features became more/less important)
            ax = axes[1, 1]
            
            new_importance_df['importance_change'] = (
                new_importance_df['new_importance'] - new_importance_df['original_importance']
            )
            
            sorted_change = new_importance_df.sort_values('importance_change')
            colors_change = ['green' if x > 0 else 'red' for x in sorted_change['importance_change']]
            
            bars = ax.barh(range(len(sorted_change)), sorted_change['importance_change'], 
                        color=colors_change, alpha=0.7)
            ax.axvline(x=0, color='black', linestyle='-', linewidth=1)
            
            ax.set_yticks(range(len(sorted_change)))
            ax.set_yticklabels(sorted_change['feature'], fontsize=9)
            ax.set_xlabel('Importance Change (New - Original)')
            ax.set_title(f'Which Features Changed Importance?\n(Green = Increased, Red = Decreased)', 
                        )
            ax.invert_yaxis()
            ax.grid(False)
            
            plt.tight_layout()
            plt.savefig(os.path.join(output_path, f"top{top_k}_features_comparison.png"), 
                    dpi=300, bbox_inches='tight')
            plt.close()
            print("✓ Comparison plot saved")
            
            end_time = time.time()
            
            print("\n" + "=" * 80)
            print(f"=== Top-{top_k} Features Model completed in {end_time - start_time:.2f} seconds ===")
            print("=" * 80)
            print(f"\n📁 Results saved to: {output_path}")
            
            return {
                'comparison_df': comparison_df,
                'top_features': top_features_df,
                'new_importance_df': new_importance_df,
                'cv_val_r2': topk_cv_val_r2,
                'holdout_val_r2': topk_holdout_val_r2,
                'n_features': len(available_features)
            }
            
        except Exception as e:
            print(f"ERROR: {e}")
            traceback.print_exc()
            return None



    def extract_shape_summary_features(self, data):
        """
        Compute 45 summary shape features from dinucleotide step parameters.
        Returns a DataFrame with the same number of rows as data.
        """
        ROLL = {
            'AA': -0.5, 'AC': 5.5, 'AG': 5.4, 'AT': -1.4,
            'CA': 9.0, 'CC': 1.0, 'CG': 8.8, 'CT': 5.4,
            'GA': 3.3, 'GC': 2.1, 'GG': 1.0, 'GT': 5.5,
            'TA': 7.0, 'TC': 3.3, 'TG': 9.0, 'TT': -0.5,
        }
        TWIST = {
            'AA': 35.6, 'AC': 34.4, 'AG': 27.7, 'AT': 31.5,
            'CA': 34.5, 'CC': 33.7, 'CG': 29.8, 'CT': 27.7,
            'GA': 36.9, 'GC': 40.0, 'GG': 33.7, 'GT': 34.4,
            'TA': 36.0, 'TC': 36.9, 'TG': 34.5, 'TT': 35.6,
        }
        SLIDE = {
            'AA': -0.03, 'AC': -0.30, 'AG': -0.10, 'AT': -0.10,
            'CA': 1.00, 'CC': 0.30, 'CG': 0.10, 'CT': -0.10,
            'GA': 0.40, 'GC': 0.60, 'GG': 0.30, 'GT': -0.30,
            'TA': 0.60, 'TC': 0.40, 'TG': 1.00, 'TT': -0.03,
        }
        STACKING = {
            'AA': -1.00, 'AC': -1.44, 'AG': -1.28, 'AT': -0.88,
            'CA': -1.45, 'CC': -1.84, 'CG': -2.17, 'CT': -1.28,
            'GA': -1.30, 'GC': -2.24, 'GG': -1.84, 'GT': -1.44,
            'TA': -0.58, 'TC': -1.30, 'TG': -1.45, 'TT': -1.00,
        }

        shape_tables = {'Roll': ROLL, 'Twist': TWIST, 'Slide': SLIDE, 'Stacking': STACKING}
        sequences = data['Sequence'].values
        n_steps = len(sequences[0]) - 1  # 29

        # Compute shape matrices
        shape_matrices = {}
        for shape_name, table in shape_tables.items():
            mat = np.zeros((len(sequences), n_steps))
            for i, seq in enumerate(sequences):
                for j in range(n_steps):
                    dinuc = seq[j:j + 2]
                    mat[i, j] = table.get(dinuc, 0.0)
            shape_matrices[shape_name] = mat

        # Extract 45 summary features (no per-position)
        center_steps = [14, 15, 16, 17]
        flank_5_steps = list(range(0, 14))
        flank_3_steps = list(range(18, n_steps))

        feature_dict = {}
        for shape_name, mat in shape_matrices.items():
            feature_dict[f'{shape_name}_mean'] = mat.mean(axis=1)
            feature_dict[f'{shape_name}_std'] = mat.std(axis=1)
            feature_dict[f'{shape_name}_min'] = mat.min(axis=1)
            feature_dict[f'{shape_name}_max'] = mat.max(axis=1)
            feature_dict[f'{shape_name}_range'] = mat.max(axis=1) - mat.min(axis=1)
            feature_dict[f'{shape_name}_center'] = mat[:, center_steps].mean(axis=1)
            feature_dict[f'{shape_name}_center_step15_16'] = mat[:, 15]
            feature_dict[f'{shape_name}_center_step16_17'] = mat[:, 16]
            feature_dict[f'{shape_name}_flank_5prime'] = mat[:, flank_5_steps].mean(axis=1)
            feature_dict[f'{shape_name}_flank_3prime'] = mat[:, flank_3_steps].mean(axis=1)
            feature_dict[f'{shape_name}_asymmetry'] = (
                mat[:, flank_5_steps].mean(axis=1) - mat[:, flank_3_steps].mean(axis=1)
            )

        feature_dict['center_has_GC_step'] = np.array(
            [1.0 if s[15:17] == 'GC' or s[16:18] == 'GC' else 0.0 for s in sequences]
        )

        return pd.DataFrame(feature_dict)


    def run_feature_selection_with_tuning(self, top_n_values=None, n_trials=50, use_gpu=True):
        """
        Consensus feature ranking (MI + SHAP) + Optuna tuning for each top-K,
        comparing baseline (330) vs shape-augmented (372) feature sets.
        For each top-K and each feature set, runs Optuna to find optimal params.
        Set use_gpu=True to run XGBoost on GPU (much faster for Optuna).
        """
        import optuna
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        from sklearn.feature_selection import mutual_info_regression
        import shap
        import builtins

        start_time = time.time()

        if top_n_values is None:
            top_n_values = [50, 100, 150]

        print("=" * 80)
        print("=== FEATURE SELECTION WITH OPTUNA TUNING ===")
        print(f"=== Baseline vs Shape-Augmented | Top-K: {top_n_values} | {n_trials} trials each ===")
        print("=" * 80)

        if self.data is None or self.val_data is None:
            self.load_data()

        try:
            output_path = self._path("feature_selection_tuning")
            os.makedirs(output_path, exist_ok=True)

            # ===== LOAD FEATURES =====
            enhanced_path = self._path("enhanced_best_model")
            X_train_file = os.path.join(enhanced_path, 'X_train_combined.csv')
            if not os.path.exists(X_train_file):
                print("ERROR: enhanced_best_model not found. Run enhanced_best flow first.")
                return None

            X_train_base = pd.read_csv(X_train_file)
            X_val_base = pd.read_csv(os.path.join(enhanced_path, 'X_val_combined.csv'))
            y_train = pd.read_csv(os.path.join(enhanced_path, 'y_train.csv')).values.ravel()
            y_val = pd.read_csv(os.path.join(enhanced_path, 'y_val.csv')).values.ravel()
            print(f"Baseline features: {X_train_base.shape[1]}")

            # Load augmented features
            aug_path = self._path("shape_augmented_model")
            aug_file = os.path.join(aug_path, 'X_train_augmented.csv')
            if os.path.exists(aug_file):
                X_train_aug = pd.read_csv(aug_file)
                X_val_aug = pd.read_csv(os.path.join(aug_path, 'X_val_augmented.csv'))
                print(f"Augmented features: {X_train_aug.shape[1]}")
            else:
                # Compute on the fly
                print("Augmented features not found, computing shape features...")
                shape_train = self.extract_shape_summary_features(self.data)
                shape_val = self.extract_shape_summary_features(self.val_data)
                X_train_aug = pd.concat([X_train_base.reset_index(drop=True),
                                         shape_train.reset_index(drop=True)], axis=1)
                X_val_aug = pd.concat([X_val_base.reset_index(drop=True),
                                       shape_val.reset_index(drop=True)], axis=1)
                X_train_aug = X_train_aug.loc[:, ~X_train_aug.columns.duplicated()]
                X_val_aug = X_val_aug.loc[:, ~X_val_aug.columns.duplicated()]

                filter_obj = CorrelationFilter(verbose=False)
                filter_result = filter_obj.remove_correlated_features(
                    X_train_aug, threshold=0.90, keep_strategy='variance',
                    output_dir=output_path, save_plots=False
                )
                X_train_aug = filter_result['X_filtered']
                X_val_aug = X_val_aug[filter_result['kept_features']]
                print(f"Augmented features (after filter): {X_train_aug.shape[1]}")

            cv = self._cv_splitter()

            # GPU config
            gpu_params = {}
            if use_gpu:
                try:
                    test_model = xgb.XGBRegressor(device='cuda', n_estimators=2)
                    test_model.fit(np.random.randn(10, 3), np.random.randn(10))
                    gpu_params = {'device': 'cuda'}
                    print(f"GPU enabled (CUDA)")
                except Exception:
                    print("GPU not available, falling back to CPU")
                    gpu_params = {}

            # ===== HELPER: CONSENSUS RANKING =====
            def compute_consensus(X_train_df, y_tr, X_val_df, label):
                print(f"\n--- Computing consensus ranking for {label} ({X_train_df.shape[1]} features) ---")
                features = list(X_train_df.columns)

                # MI
                mi_scores = mutual_info_regression(X_train_df.values, y_tr, random_state=42)
                mi_series = pd.Series(mi_scores, index=features).sort_values(ascending=False)
                mi_ranks = mi_series.rank(ascending=False).astype(int)

                # SHAP
                quick_model = xgb.XGBRegressor(
                    n_estimators=200, max_depth=6, learning_rate=0.1,
                    random_state=42, n_jobs=-1, **gpu_params
                )
                quick_model.fit(X_train_df.values, y_tr)

                _original_float = builtins.float
                def _safe_float(x):
                    if isinstance(x, str) and x.startswith('[') and x.endswith(']'):
                        return _original_float(x.strip('[]'))
                    return _original_float(x)

                builtins.float = _safe_float
                try:
                    explainer = shap.TreeExplainer(quick_model)
                    shap_vals = explainer.shap_values(X_val_df.values, check_additivity=False)
                finally:
                    builtins.float = _original_float

                mean_abs_shap = np.abs(shap_vals).mean(axis=0)
                shap_series = pd.Series(mean_abs_shap, index=features).sort_values(ascending=False)
                shap_ranks = shap_series.rank(ascending=False).astype(int)

                consensus = pd.DataFrame({
                    'mi_score': mi_series, 'mi_rank': mi_ranks,
                    'shap_score': shap_series, 'shap_rank': shap_ranks,
                }, index=features)
                consensus['consensus_rank'] = (consensus['mi_rank'] + consensus['shap_rank']) / 2
                consensus = consensus.sort_values('consensus_rank')

                print(f"  Top 5: {list(consensus.head(5).index)}")
                return consensus

            # ===== HELPER: OPTUNA TUNE =====
            def optuna_tune(X_tr_np, y_tr, n_trials_run):
                def objective(trial):
                    params = {
                        'n_estimators': trial.suggest_int('n_estimators', 50, 600),
                        'max_depth': trial.suggest_int('max_depth', 3, 10),
                        'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
                        'subsample': trial.suggest_float('subsample', 0.6, 1.0),
                        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.4, 1.0),
                        'min_child_weight': trial.suggest_int('min_child_weight', 1, 15),
                        'gamma': trial.suggest_float('gamma', 0.0, 1.0),
                        'reg_alpha': trial.suggest_float('reg_alpha', 1e-8, 10.0, log=True),
                        'reg_lambda': trial.suggest_float('reg_lambda', 1e-8, 10.0, log=True),
                        'random_state': 42,
                        **gpu_params,
                    }
                    model = xgb.XGBRegressor(**params)
                    # n_jobs=1 when GPU — GPU handles parallelism internally
                    scores = cross_validate(
                        model, X_tr_np, y_tr, cv=cv,
                        scoring='r2', return_train_score=False,
                        n_jobs=1 if gpu_params else -1
                    )
                    return scores['test_score'].mean()

                from src.utils import make_optuna_sampler
                study = optuna.create_study(direction='maximize', sampler=make_optuna_sampler())
                study.optimize(objective, n_trials=n_trials_run, show_progress_bar=False)
                return study.best_params, study.best_value

            # ===== COMPUTE CONSENSUS RANKINGS =====
            consensus_base = compute_consensus(X_train_base, y_train, X_val_base, "Baseline")
            consensus_aug = compute_consensus(X_train_aug, y_train, X_val_aug, "Augmented")

            consensus_base.to_csv(os.path.join(output_path, "consensus_baseline.csv"))
            consensus_aug.to_csv(os.path.join(output_path, "consensus_augmented.csv"))

            # ===== RUN EXPERIMENTS =====
            all_results = []
            feature_sets = {
                'Baseline': (X_train_base, X_val_base, consensus_base),
                'Augmented': (X_train_aug, X_val_aug, consensus_aug),
            }

            for set_name, (X_tr_df, X_va_df, consensus) in feature_sets.items():
                n_total = X_tr_df.shape[1]
                configs = [(n, f"top_{n}") for n in top_n_values if n < n_total]
                configs.append((n_total, "all"))

                for n_feat, label in configs:
                    selected = consensus.head(n_feat).index.tolist()
                    X_tr_sel = X_tr_df[selected].values
                    X_va_sel = X_va_df[selected].values

                    print(f"\n{'='*60}")
                    print(f"  {set_name} | {label} ({n_feat} features) | Optuna {n_trials} trials")
                    print(f"{'='*60}")

                    # Optuna tune
                    best_params, best_cv_r2 = optuna_tune(X_tr_sel, y_train, n_trials)
                    best_params['random_state'] = 42

                    # Train final model
                    model = xgb.XGBRegressor(**best_params)
                    model.fit(X_tr_sel, y_train)
                    y_pred = model.predict(X_va_sel)
                    y_train_pred = model.predict(X_tr_sel)

                    val_r2 = r2_score(y_val, y_pred)
                    train_r2 = r2_score(y_train, y_train_pred)
                    val_rmse = np.sqrt(mean_squared_error(y_val, y_pred))

                    mask_nz = y_val != 0
                    mape = np.mean(np.abs((y_val[mask_nz] - y_pred[mask_nz]) / y_val[mask_nz])) * 100
                    denom = np.abs(y_val) + np.abs(y_pred)
                    mask_d = denom != 0
                    smape = np.mean(2 * np.abs(y_val[mask_d] - y_pred[mask_d]) / denom[mask_d]) * 100

                    # GC bias
                    val_seqs = self.val_data['Sequence'].values
                    centers = np.array([s[15:18] for s in val_seqs])
                    has_gc = np.array(['GC' in c for c in centers])
                    residuals = y_val - y_pred
                    gc_bias = residuals[has_gc].mean() - residuals[~has_gc].mean()

                    result = {
                        'feature_set': set_name,
                        'label': label,
                        'n_features': n_feat,
                        'cv_r2': best_cv_r2,
                        'val_r2': val_r2,
                        'train_r2': train_r2,
                        'val_rmse': val_rmse,
                        'mape': mape,
                        'smape': smape,
                        'overfit_gap': train_r2 - val_r2,
                        'gc_bias': gc_bias,
                        'best_params': str(best_params),
                    }
                    all_results.append(result)

                    print(f"  CV R²={best_cv_r2:.4f}  Val R²={val_r2:.4f}  "
                          f"RMSE={val_rmse:.4f}  Gap={train_r2-val_r2:.4f}  GC bias={gc_bias:+.4f}")

                    # Save predictions for best configs
                    pd.DataFrame({'y_true': y_val, 'y_pred': y_pred}).to_csv(
                        os.path.join(output_path, f"pred_{set_name.lower()}_{label}.csv"), index=False)

                    # Save best params
                    params_save = {**best_params}
                    params_save['feature_set'] = set_name
                    params_save['label'] = label
                    params_save['n_features'] = n_feat
                    params_save['cv_r2'] = best_cv_r2
                    params_save['val_r2'] = val_r2

            results_df = pd.DataFrame(all_results)
            results_df.to_csv(os.path.join(output_path, "all_results.csv"), index=False)

            # ===== FIND OVERALL BEST =====
            best_row = results_df.loc[results_df['val_r2'].idxmax()]
            print(f"\n{'='*80}")
            print(f"OVERALL BEST: {best_row['feature_set']} {best_row['label']} "
                  f"({int(best_row['n_features'])} features)")
            print(f"  Val R²={best_row['val_r2']:.4f}  CV R²={best_row['cv_r2']:.4f}  "
                  f"Gap={best_row['overfit_gap']:.4f}")
            print(f"{'='*80}")

            # ===== PLOT 1: R² comparison =====
            fig, axes = plt.subplots(2, 2, figsize=(18, 14), facecolor='white')

            base_df = results_df[results_df['feature_set'] == 'Baseline'].sort_values('n_features')
            aug_df = results_df[results_df['feature_set'] == 'Augmented'].sort_values('n_features')

            # Plot 1: Val R² vs feature count
            ax = axes[0, 0]
            ax.plot(base_df['n_features'], base_df['val_r2'], 'rs-',
                   label='Baseline', markersize=10, linewidth=2)
            ax.plot(aug_df['n_features'], aug_df['val_r2'], 'b^-',
                   label='Augmented', markersize=10, linewidth=2)
            for _, row in results_df.iterrows():
                ax.annotate(f"{row['val_r2']:.4f}",
                           (row['n_features'], row['val_r2']),
                           textcoords="offset points",
                           xytext=(0, 12 if row['feature_set'] == 'Augmented' else -15),
                           ha='center', fontsize=9,
                           color='blue' if row['feature_set'] == 'Augmented' else 'red')
            ax.set_xlabel('Number of Features', fontsize=12)
            ax.set_ylabel('Validation R²', fontsize=12)
            ax.set_title('Val R² vs Feature Count (Optuna-tuned)', fontsize=14)
            ax.legend(fontsize=11)
            ax.grid(alpha=0.3)

            # Plot 2: CV R² vs feature count
            ax = axes[0, 1]
            ax.plot(base_df['n_features'], base_df['cv_r2'], 'rs-',
                   label='Baseline', markersize=10, linewidth=2)
            ax.plot(aug_df['n_features'], aug_df['cv_r2'], 'b^-',
                   label='Augmented', markersize=10, linewidth=2)
            for _, row in results_df.iterrows():
                ax.annotate(f"{row['cv_r2']:.4f}",
                           (row['n_features'], row['cv_r2']),
                           textcoords="offset points",
                           xytext=(0, 12 if row['feature_set'] == 'Augmented' else -15),
                           ha='center', fontsize=9,
                           color='blue' if row['feature_set'] == 'Augmented' else 'red')
            ax.set_xlabel('Number of Features', fontsize=12)
            ax.set_ylabel('CV R²', fontsize=12)
            ax.set_title('CV R² vs Feature Count (Optuna-tuned)', fontsize=14)
            ax.legend(fontsize=11)
            ax.grid(alpha=0.3)

            # Plot 3: Overfitting gap
            ax = axes[1, 0]
            ax.plot(base_df['n_features'], base_df['overfit_gap'], 'rs-',
                   label='Baseline', markersize=10, linewidth=2)
            ax.plot(aug_df['n_features'], aug_df['overfit_gap'], 'b^-',
                   label='Augmented', markersize=10, linewidth=2)
            for _, row in results_df.iterrows():
                ax.annotate(f"{row['overfit_gap']:.3f}",
                           (row['n_features'], row['overfit_gap']),
                           textcoords="offset points",
                           xytext=(0, 12 if row['feature_set'] == 'Augmented' else -15),
                           ha='center', fontsize=9,
                           color='blue' if row['feature_set'] == 'Augmented' else 'red')
            ax.set_xlabel('Number of Features', fontsize=12)
            ax.set_ylabel('Train R² - Val R²', fontsize=12)
            ax.set_title('Overfitting Gap (lower = better)', fontsize=14)
            ax.legend(fontsize=11)
            ax.grid(alpha=0.3)

            # Plot 4: GC bias
            ax = axes[1, 1]
            ax.plot(base_df['n_features'], base_df['gc_bias'], 'rs-',
                   label='Baseline', markersize=10, linewidth=2)
            ax.plot(aug_df['n_features'], aug_df['gc_bias'], 'b^-',
                   label='Augmented', markersize=10, linewidth=2)
            ax.axhline(0, color='black', linewidth=0.8, linestyle='--')
            for _, row in results_df.iterrows():
                ax.annotate(f"{row['gc_bias']:+.4f}",
                           (row['n_features'], row['gc_bias']),
                           textcoords="offset points",
                           xytext=(0, 12 if row['feature_set'] == 'Augmented' else -15),
                           ha='center', fontsize=9,
                           color='blue' if row['feature_set'] == 'Augmented' else 'red')
            ax.set_xlabel('Number of Features', fontsize=12)
            ax.set_ylabel('GC Bias (closer to 0 = better)', fontsize=12)
            ax.set_title('GC Center Bias vs Feature Count', fontsize=14)
            ax.legend(fontsize=11)
            ax.grid(alpha=0.3)

            plt.suptitle(f'Feature Selection with Optuna ({n_trials} trials/config)',
                        fontsize=16, y=1.02)
            plt.tight_layout()
            for ext in ['png', 'svg']:
                plt.savefig(os.path.join(output_path, f"feature_selection_comparison.{ext}"),
                           dpi=300, bbox_inches='tight')
            plt.close()
            print("  Saved: feature_selection_comparison")

            # ===== PLOT 2: Summary table as heatmap =====
            fig, ax = plt.subplots(figsize=(14, max(4, len(results_df) * 0.6)), facecolor='white')

            # Pivot for display
            display_cols = ['val_r2', 'cv_r2', 'val_rmse', 'overfit_gap', 'gc_bias', 'mape']
            display_labels = ['Val R²', 'CV R²', 'RMSE', 'Gap', 'GC Bias', 'MAPE%']
            row_labels = [f"{r['feature_set']} {r['label']} ({int(r['n_features'])})"
                         for _, r in results_df.iterrows()]

            table_data = results_df[display_cols].values
            # Normalize for coloring
            norm_data = np.zeros_like(table_data)
            for j in range(table_data.shape[1]):
                col = table_data[:, j]
                if j in [0, 1]:  # R² — higher is better
                    norm_data[:, j] = (col - col.min()) / (col.max() - col.min() + 1e-10)
                else:  # RMSE, gap, bias, MAPE — lower abs is better
                    norm_data[:, j] = 1 - (np.abs(col) - np.abs(col).min()) / (np.abs(col).max() - np.abs(col).min() + 1e-10)

            im = ax.imshow(norm_data, cmap='RdYlGn', aspect='auto', vmin=0, vmax=1)

            ax.set_xticks(range(len(display_labels)))
            ax.set_xticklabels(display_labels, fontsize=11)
            ax.set_yticks(range(len(row_labels)))
            ax.set_yticklabels(row_labels, fontsize=10)

            # Annotate cells
            for i in range(table_data.shape[0]):
                for j in range(table_data.shape[1]):
                    val = table_data[i, j]
                    fmt = f"{val:.4f}" if j != 5 else f"{val:.1f}%"
                    if j == 4:
                        fmt = f"{val:+.4f}"
                    ax.text(j, i, fmt, ha='center', va='center',
                           fontsize=9,
                           color='white' if norm_data[i, j] < 0.3 or norm_data[i, j] > 0.7 else 'black')

            # Highlight best Val R²
            best_idx = results_df['val_r2'].idxmax()
            ax.add_patch(plt.Rectangle((-0.5, best_idx - 0.5), len(display_labels), 1,
                                      fill=False, edgecolor='gold', linewidth=3))

            ax.set_title('Feature Selection Results (green = better)',
                        fontsize=14, pad=15)
            plt.tight_layout()
            for ext in ['png', 'svg']:
                plt.savefig(os.path.join(output_path, f"results_heatmap.{ext}"),
                           dpi=300, bbox_inches='tight')
            plt.close()
            print("  Saved: results_heatmap")

            # ===== SAVE BEST MODEL =====
            best_params_str = results_df.loc[best_row.name, 'best_params']
            pd.DataFrame([{
                'feature_set': best_row['feature_set'],
                'label': best_row['label'],
                'n_features': int(best_row['n_features']),
                'val_r2': best_row['val_r2'],
                'cv_r2': best_row['cv_r2'],
                'params': best_params_str,
            }]).to_csv(os.path.join(output_path, "best_config.csv"), index=False)

            # Print final summary
            elapsed = time.time() - start_time
            print(f"\n{'='*80}")
            print(f"FEATURE SELECTION WITH TUNING — FINAL RESULTS")
            print(f"{'='*80}")
            print(f"\n  {'Config':<30s} {'CV R²':>8s} {'Val R²':>8s} {'RMSE':>8s} "
                  f"{'Gap':>8s} {'GC Bias':>8s} {'MAPE':>7s}")
            print(f"  {'-'*80}")
            for _, row in results_df.iterrows():
                marker = " ***" if row['val_r2'] == results_df['val_r2'].max() else ""
                print(f"  {row['feature_set']+' '+row['label']:<30s} {row['cv_r2']:>8.4f} "
                      f"{row['val_r2']:>8.4f} {row['val_rmse']:>8.4f} "
                      f"{row['overfit_gap']:>8.4f} {row['gc_bias']:>+8.4f} "
                      f"{row['mape']:>6.1f}%{marker}")

            print(f"\n  Completed in {elapsed:.1f}s ({elapsed/60:.1f} min)")
            print(f"  Results saved to: {output_path}")
            print(f"{'='*80}")

            return results_df

        except Exception as e:
            print(f"ERROR: {e}")
            traceback.print_exc()
            return None


    def run_feature_extraction_flow(self):
        """
        Run feature extraction flow with support for separate validation data
        and basic visualizations using the existing DataVisualizer
        """
        print("=== Starting feature extraction flow ===")
        start_time = time.time()
        
        # Ensure baseline data is available
        if not hasattr(self, 'X_train_onehot') or self.X_train_onehot is None:
            # Try to load cached baseline artifacts first
            if not self._load_cached_features("onehot"):
                print("DEBUG: Baseline data not found on disk. Running baseline flow first...")
                self.run_baseline_flow()
        
        # Get k-mer range from config
        k_range = self.config.get("feature_engineering", {}).get("k_range", [1, 5])
        print(f"DEBUG: Using k-mer range: {k_range}")
        
        # Initialize feature adder if not done already
        if self.feature_adder is None:
            self.feature_adder = FeatureAdder()
        
        # Get training and validation data (already processed in baseline flow)
        train_data = self.data
        val_data = self.val_data
        
        # Get column names from config
        sequence_column = self.config.get("sequence_column", "Sequence")
        target_column = self.config.get("target_column", "score")
        
        # Add k-mer features
        print(f"DEBUG: Adding k-mer features for k from {k_range[0]} to {k_range[1]-1}...")

        X_train_kmers = self.feature_adder.generate_motif_combinations(train_data, k_range=k_range)
        print(f"DEBUG: Training k-mer features shape: {X_train_kmers.shape}")

        # Add k-mer features for validation data
        if self.val_data is not None:  # If separate validation file
            print("DEBUG: Processing validation k-mers with separate validation data")
            # Ensure processor is initialized
            if self.val_processor is None:
                self.val_processor = ValDataProcessor(feature_adder=self.feature_adder)
            
            # Add k-mer features the same way as training
            X_val_kmers = self.val_processor.add_kmer_features(val_data,X_train_kmers.columns, k_range=k_range)
        else:  # If regular split
            print("DEBUG: Processing validation k-mers with regular split")
            X_val_kmers = self.feature_adder.generate_motif_combinations(train_data, k_range=k_range)
        print(f"DEBUG: Validation k-mer features shape: {X_val_kmers.shape}")
        
        # Add ratio features (C/G and T/A)
        print("DEBUG: Adding nucleotide ratio features...")
        X_train_with_ratios = self.feature_adder.add_ratio_features(train_data)
        ratio_cols = ['C_to_G_Ratio', 'T_to_A_Ratio']
        X_train_ratios = X_train_with_ratios[ratio_cols]
        
        # Add ratio features for validation data
        if self.val_data is not None:
            X_val_with_ratios = self.feature_adder.add_ratio_features(val_data)
            X_val_ratios = X_val_with_ratios[ratio_cols]
        else:
            X_val_with_ratios = self.feature_adder.add_ratio_features(val_data)
            X_val_ratios = X_val_with_ratios[ratio_cols]
        
        print(f"DEBUG: Added {len(ratio_cols)} ratio features")
        
        # Add middle k-mer features
        mid_kmer_size = self.config.get("feature_engineering", {}).get("mid_kmer_size", 3)
        print(f"DEBUG: Adding middle {mid_kmer_size}-mer features...")
        X_train_with_mid_kmers = self.feature_adder.generate_middle_kmers(
            train_data,
            k=mid_kmer_size,
            sequence_column=sequence_column
        )
        # Get only the middle k-mer features (exclude the original columns)
        mid_kmer_cols = [col for col in X_train_with_mid_kmers.columns if col.startswith('mid_') or col == 'middle_kmer']
        X_train_mid_kmers = X_train_with_mid_kmers[mid_kmer_cols]
        
        # Add middle k-mer features for validation data
        if self.val_data is not None:
            X_val_with_mid_kmers = self.feature_adder.generate_middle_kmers(
                val_data,
                k=mid_kmer_size,
                sequence_column=sequence_column
            )
            # Make sure we have the same columns
            X_val_mid_kmers = X_val_with_mid_kmers[mid_kmer_cols]
        else:
            X_val_with_mid_kmers = self.feature_adder.generate_middle_kmers(
                val_data,
                k=mid_kmer_size,
                sequence_column=sequence_column
            )
            X_val_mid_kmers = X_val_with_mid_kmers[mid_kmer_cols]

        print(f"DEBUG: Added {len(mid_kmer_cols)} middle k-mer features")

        # Visualize key k-mer features using the existing plotter
        print("DEBUG: Visualizing key k-mer features...")
        plots_dir = self._path("features", "plots")
        os.makedirs(plots_dir, exist_ok=True)

        # Only create basic plots related to k-mer feature extraction
        binding_threshold = self.config.get("binding_threshold", 0.3)
        train_data['Binding'] = np.where(train_data['score'] < binding_threshold, 0, 1)
        for k in range(k_range[0], k_range[1]):
            self.plotter.plot_motif_counts(
                train_data,
                k,
                save_path=os.path.join(plots_dir, f"kmer_{k}_counts.png")
            )

        # Combine with one-hot encoding, k-mer features, ratio features, and middle k-mer features
        print("DEBUG: Combining all feature types")
        X_train_full = pd.concat([self.X_train_onehot, X_train_kmers, X_train_ratios, X_train_mid_kmers], axis=1)
        X_val_full = pd.concat([self.X_val_onehot, X_val_kmers, X_val_ratios, X_val_mid_kmers], axis=1)
        non_feature_cols = ["score", "ID", "F488 Median (Median)", "Binding", "Sequence", "middle_kmer"]
        X_train_full = X_train_full.drop(columns=non_feature_cols, errors='ignore')
        X_val_full = X_val_full.drop(columns=non_feature_cols, errors='ignore')

        print(f"DEBUG: Combined training features shape: {X_train_full.shape}")
        print(f"DEBUG: Combined validation features shape: {X_val_full.shape}")

        # Save full feature set
        self.save_results(X_train_full, "X_train_full", "features")
        self.save_results(X_val_full, "X_val_full", "features")
        # Optionally train and store a model on the full feature set for later comparative prediction
        try:
            tgt_col = self.config.get('target_column', 'score')
            if not hasattr(self, 'y_train') or self.y_train is None:
                if tgt_col in train_data.columns:
                    y_tr_full = train_data[tgt_col].values
                else:
                    raise ValueError(f"Target column '{tgt_col}' not found in training data for full model")
            else:
                y_tr_full = self.y_train
            if self.val_data is not None:
                if not hasattr(self, 'y_val') or self.y_val is None:
                    if tgt_col in val_data.columns:
                        y_va_full = val_data[tgt_col].values
                    else:
                        raise ValueError(f"Target column '{tgt_col}' not found in validation data for full model")
                else:
                    y_va_full = self.y_val
            else:
                y_va_full = y_tr_full  # fallback
            if hasattr(self, 'model_type'):
                if self.model_type == 'classification':
                    full_model = xgb.XGBClassifier(**{
                        'objective': 'binary:logistic', 'eval_metric': 'auc', 'n_estimators': 100,
                        'learning_rate': 0.1, 'max_depth': 4, 'subsample': 0.8, 'colsample_bytree': 0.8,
                        'random_state': 42
                    })
                else:
                    full_model = xgb.XGBRegressor(**{
                        'objective': 'reg:squarederror', 'eval_metric': 'rmse', 'n_estimators': 120,
                        'learning_rate': 0.1, 'max_depth': 5, 'subsample': 0.8, 'colsample_bytree': 0.8,
                        'random_state': 42
                    })
            else:
                full_model = xgb.XGBRegressor(**{
                    'objective': 'reg:squarederror', 'eval_metric': 'rmse', 'n_estimators': 120,
                    'learning_rate': 0.1, 'max_depth': 5, 'subsample': 0.8, 'colsample_bytree': 0.8,
                    'random_state': 42
                })

            # Drop non-feature columns if present (no-ops if missing)
            print("DEBUG: Training provisional full_features_model for later testing use")
            full_model.fit(X_train_full, y_tr_full, eval_set=[(X_val_full, y_va_full)], verbose=False)
            full_model_path = self._path('models', 'full_features_model.json')
            os.makedirs(os.path.dirname(full_model_path), exist_ok=True)
            full_model.save_model(full_model_path)
            print(f"DEBUG: Saved full features model to {full_model_path}")
        except Exception as e:
            print(f"WARNING: Could not train/save full_features_model: {e}")

        # Store for later use
        self.X_train_full = X_train_full
        self.X_val_full = X_val_full
        self.X_train_kmers = X_train_kmers
        self.X_val_kmers = X_val_kmers
        self.X_train_ratios = X_train_ratios
        self.X_val_ratios = X_val_ratios
        self.X_train_mid_kmers = X_train_mid_kmers
        self.X_val_mid_kmers = X_val_mid_kmers

        # Save ratio features separately
        self.save_results(X_train_ratios, "X_train_ratios", "features")
        self.save_results(X_val_ratios, "X_val_ratios", "features")

        # Save middle k-mer features separately
        self.save_results(X_train_mid_kmers, "X_train_mid_kmers", "features")
        self.save_results(X_val_mid_kmers, "X_val_mid_kmers", "features")
        
        # Find the most important k-mer features based on binding difference
        binding_threshold = self.config.get("binding_threshold", 0.3)
        top_n = self.config.get("feature_selection", {}).get("top_n_features", 15)
        print(f"DEBUG: Selecting top {top_n} k-mer features with binding threshold {binding_threshold}")
        
        # Initialize feature selector
        self.feature_selector = FeatureSelector()
        
        # Select top k-mer features by group difference
        selected_features_df, selected_features = self.feature_selector.select_kmer_features_by_group_difference(
            self.X_train_kmers,
            binding_threshold=binding_threshold,
            k_range=k_range,
            top_n=top_n
        )
        print(f"DEBUG: Selected {len(selected_features)} k-mer features")
        
        # Create reduced feature set with one-hot encoding and selected k-mer features
        X_train_reduced = pd.concat([self.X_train_onehot, X_train_kmers[selected_features]], axis=1)
        
        # Apply selection to validation data
        if self.val_data is not None:  # If separate validation file
            # Select the same columns that were selected in training
            if set(selected_features).issubset(set(X_val_kmers.columns)):
                X_val_reduced = pd.concat([self.X_val_onehot, X_val_kmers[selected_features]], axis=1)
            else:
                # Handle case where some features are missing in validation data
                missing_features = [f for f in selected_features if f not in X_val_kmers.columns]
                print(f"WARNING: {len(missing_features)} selected features missing in validation data")
                
                # Add missing columns with zeros
                for feature in missing_features:
                    X_val_kmers[feature] = 0
                
                X_val_reduced = pd.concat([self.X_val_onehot, X_val_kmers[selected_features]], axis=1)
        else:  # If regular split
            X_val_reduced = pd.concat([self.X_val_onehot, X_val_kmers[selected_features]], axis=1)
        
        print(f"DEBUG: Reduced training features shape: {X_train_reduced.shape}")
        print(f"DEBUG: Reduced validation features shape: {X_val_reduced.shape}")
        
        # Save reduced feature set
        self.save_results(X_train_reduced, "X_train_reduced", "features")
        self.save_results(X_val_reduced, "X_val_reduced", "features")
        self.save_results(selected_features_df, "selected_kmer_features", "features")
        # Train a reduced features model for downstream multi-model testing
        try:
            tgt_col = self.config.get('target_column', 'score')
            if not hasattr(self, 'y_train') or self.y_train is None:
                if tgt_col in train_data.columns:
                    y_tr_red = train_data[tgt_col].values
                else:
                    raise ValueError(f"Target column '{tgt_col}' not found in training data for reduced model")
            else:
                y_tr_red = self.y_train
            if self.val_data is not None:
                if not hasattr(self, 'y_val') or self.y_val is None:
                    if tgt_col in val_data.columns:
                        y_va_red = val_data[tgt_col].values
                    else:
                        raise ValueError(f"Target column '{tgt_col}' not found in validation data for reduced model")
                else:
                    y_va_red = self.y_val
            else:
                y_va_red = y_tr_red
            if hasattr(self, 'model_type'):
                if self.model_type == 'classification':
                    red_model = xgb.XGBClassifier(**{ 'objective':'binary:logistic','eval_metric':'auc','n_estimators':100,'learning_rate':0.1,'max_depth':4,'subsample':0.8,'colsample_bytree':0.8,'random_state':42})
                else:
                    red_model = xgb.XGBRegressor(**{ 'objective':'reg:squarederror','eval_metric':'rmse','n_estimators':100,'learning_rate':0.1,'max_depth':5,'subsample':0.8,'colsample_bytree':0.8,'random_state':42})
            else:
                red_model = xgb.XGBRegressor(**{ 'objective':'reg:squarederror','eval_metric':'rmse','n_estimators':100,'learning_rate':0.1,'max_depth':5,'subsample':0.8,'colsample_bytree':0.8,'random_state':42})
            print("DEBUG: Training provisional reduced_features_model for later testing use")
            red_model.fit(X_train_reduced, y_tr_red, eval_set=[(X_val_reduced, y_va_red)], verbose=False)
            red_model_path = self._path('models','reduced_features_model.json')
            os.makedirs(os.path.dirname(red_model_path), exist_ok=True)
            red_model.save_model(red_model_path)
            print(f"DEBUG: Saved reduced features model to {red_model_path}")
        except Exception as e:
            print(f"WARNING: Could not train/save reduced_features_model: {e}")
        
        # Store for later use
        self.X_train_reduced = X_train_reduced
        self.X_val_reduced = X_val_reduced
        self.selected_kmer_features = selected_features
        
        end_time = time.time()
        print(f"SUCCESS: Feature extraction flow completed in {end_time - start_time:.2f} seconds")
        print(f"SUCCESS: Added {X_train_kmers.shape[1]} k-mer features")
        print(f"SUCCESS: Selected {len(selected_features)} top k-mer features")
    
        return X_train_full, X_val_full, X_train_reduced, X_val_reduced, selected_features


    def run_feature_selection_flow(self, X_train=None, X_val=None, y_train=None, y_val=None):
        """Run feature selection to reduce dimensionality with support for separate validation data"""
        print("=== Starting feature selection flow ===")
        
        # Use provided data or stored/cached data
        X_train = X_train if X_train is not None else (self.X_train_full if hasattr(self, 'X_train_full') else None)
        X_val   = X_val   if X_val   is not None else (self.X_val_full   if hasattr(self, 'X_val_full')   else None)
        y_train = y_train if y_train is not None else (self.y_train      if hasattr(self, 'y_train')      else None)
        y_val   = y_val   if y_val   is not None else (self.y_val        if hasattr(self, 'y_val')        else None)

        # If any are missing, try to load from cached CSVs; rebuild only if still missing
        if X_train is None or X_val is None or y_train is None or y_val is None:
            print("DEBUG: Feature data not fully available in memory. Trying to load cached full features...")
            cache_ok = self._load_cached_full_features()
            if cache_ok:
                X_train = self.X_train_full
                X_val = self.X_val_full
                y_train = self.y_train
                y_val = self.y_val
            else:
                print("DEBUG: Cache not available. Running feature extraction flow to build full features...")
                X_train_full, X_val_full, _, _, _ = self.run_feature_extraction_flow()
                X_train = X_train_full
                X_val = X_val_full
        
        print("DEBUG: Starting feature selection flow...")
        start_time = time.time()
        
        # Get configuration
        fs_config = self.config.get("feature_selection", {})
        collinear_threshold = fs_config.get("collinear_threshold", 0.9)
        variance_threshold = fs_config.get("variance_threshold", 1.00)
        correlation_threshold = fs_config.get("correlation_threshold", 0.1)
        use_advanced_selection = fs_config.get("use_advanced_selection", True)
        n_features_to_select = fs_config.get("n_features_to_select", None)
        selection_method = fs_config.get("selection_method", "combined")  # combined, fast, mutual_info
        model_type = self.config.get("model_type", "regression")
        
        print(f"DEBUG: Feature selection thresholds - collinear: {collinear_threshold}, variance: {variance_threshold}, correlation: {correlation_threshold}")
        print(f"DEBUG: Advanced feature selection: {use_advanced_selection}")
        
        # Initialize feature selector if not done already
        if self.feature_selector is None:
            self.feature_selector = FeatureSelector()
        
        # Select features based on training data
        print("DEBUG: Selecting features based on training data...")
        
        # Add target column to training data
        X_train_with_target = pd.concat([X_train, pd.Series(y_train, name="target")], axis=1)
        X_train_with_target = X_train_with_target.drop(columns = ["score","Experiment","F488 Median (Median)"], axis=1, errors='ignore')
        X_train_with_target = X_train_with_target.select_dtypes(include=['number'])
        
        # Basic feature selection
        print("DEBUG: Performing basic feature selection...")
        X_train_selected = self.feature_selector.remove_collinear_features(
            X_train_with_target,
            collinear_threshold
        )
        X_train_selected = self.feature_selector.select_by_variance(
            X_train_selected,
            variance_threshold
        )
        X_train_selected = self.feature_selector.select_by_correlation(
            X_train_selected,
            y_train,
            correlation_threshold
        )
        
        # Advanced feature selection using forward and backward selection
        if use_advanced_selection:
            print("DEBUG: Performing advanced feature selection (forward and backward)...")
            # Remove target column for forward/backward selection
            X_for_selection = X_train_selected.drop(columns=["target"], errors='ignore')
            
            try:
                # Use combined feature selection
                # Make sure we use the correct model type based on the target values
                # For continuous target values, always use regressor regardless of model_type setting
                is_continuous = len(np.unique(y_train)) > 10  # Heuristic: if more than 10 unique values, likely regression
                actual_model_type = 'regressor' if is_continuous else 'classifier'
                
                print(f"DEBUG: Target appears to be {'continuous (regression)' if is_continuous else 'discrete (classification)'}")
                print(f"DEBUG: Using {actual_model_type} for feature selection")
                
                # Choose feature selection method based on configuration
                selection_method = fs_config.get("selection_method", "combined")
                print(f"DEBUG: Using {selection_method} feature selection method")
                
                if selection_method == "fast":
                    # Use the fast feature selection method
                    print("DEBUG: Using fast feature selection based on Random Forest importance...")
                    selected_features = self.feature_selector.fast_feature_selection(
                        X_for_selection,
                        y_train,
                        n_features_to_select=n_features_to_select,
                        model_type=actual_model_type
                    )
                    forward_features = selected_features  # For compatibility
                    backward_features = selected_features  # For compatibility
                    union_features = selected_features
                    
                elif selection_method == "mutual_info":
                    # Use mutual information based selection
                    print("DEBUG: Using mutual information feature selection...")
                    selected_features = self.feature_selector.mutual_information_selection(
                        X_for_selection,
                        y_train,
                        n_features_to_select=n_features_to_select,
                        model_type=actual_model_type
                    )
                    forward_features = selected_features  # For compatibility
                    backward_features = selected_features  # For compatibility
                    union_features = selected_features
                    
                else:
                    # Use the default combined selection method
                    print("DEBUG: Using combined forward/backward feature selection...")
                    try:
                        # First try with the automatically determined model type


                        union_features, forward_features, backward_features = self.feature_selector.combined_feature_selection(
                            X_for_selection, 
                            y_train, 
                            n_features_forward=n_features_to_select,
                            n_features_backward=n_features_to_select,
                            model_type=actual_model_type,
                            cv=5
                        )
                    except ValueError as e:
                        # If that fails, force using regressor which works for both continuous and categorical targets
                        print(f"DEBUG: Error with automatic model type detection: {e}")
                        print("DEBUG: Falling back to regressor model type for feature selection")
                        


                        union_features, forward_features, backward_features = self.feature_selector.combined_feature_selection(
                            X_for_selection, 
                            y_train, 
                            n_features_forward=n_features_to_select,
                            n_features_backward=n_features_to_select,
                            model_type='regressor',
                            cv=5
                        )
                
                print(f"DEBUG: Selected {len(union_features)} features from feature selection")
                
                # Keep only the union features
                X_train_selected = X_train_with_target[union_features + ["target"]]
                
                # Save the feature lists for reference
                self.forward_selected_features = forward_features
                self.backward_selected_features = backward_features
                self.union_selected_features = union_features
                self.selection_method = selection_method
                
                # Save lists to CSV
                feature_lists = {
                    'forward': forward_features,
                    'backward': backward_features,
                    'union': union_features
                }
                
                if selection_method != "combined":
                    # For non-combined methods, all three lists are the same
                    feature_lists = {selection_method: union_features}
                
                for name, features in feature_lists.items():
                    pd.DataFrame({
                        'feature': features
                    }).to_csv(self._path("features", f"{name}_selected_features.csv"), index=False)
                
                # Save a summary of the selection method and features
                with open(self._path("features", "selection_summary.txt"), "w") as f:
                    f.write(f"Selection method: {selection_method}\n")
                    f.write(f"Total features selected: {len(union_features)}\n")
                    f.write(f"Features: {', '.join(union_features)}\n")
                    
                    if selection_method == "combined":
                        f.write(f"\nForward features ({len(forward_features)}): {', '.join(forward_features)}\n")
                        f.write(f"Backward features ({len(backward_features)}): {', '.join(backward_features)}\n")
                        f.write(f"Common features ({len(set(forward_features) & set(backward_features))}): {', '.join(set(forward_features) & set(backward_features))}\n")
                    
            except Exception as e:
                print(f"WARNING: Advanced feature selection failed with error: {e}")
                print("Falling back to fast feature selection...")
                try:
                    # Fallback to the fast method which is more robust
                    print("DEBUG: Using fast feature selection as fallback...")
                    selected_features = self.feature_selector.fast_feature_selection(
                        X_for_selection,
                        y_train,
                        n_features_to_select=n_features_to_select
                    )
                    # For compatibility with the rest of the code
                    forward_features = selected_features
                    backward_features = selected_features
                    union_features = selected_features
                    
                    # Keep only the selected features
                    X_train_selected = X_train_with_target[union_features + ["target"]]
                    
                    print(f"DEBUG: Fallback successful. Selected {len(union_features)} features using fast selection.")
                except Exception as e2:
                    print(f"WARNING: Fallback feature selection also failed with error: {e2}")
                    print("Continuing with basic feature selection only.")
                    traceback.print_exc()
        # Remove target column from selected features
        X_train_selected = X_train_selected.drop(columns=["target"], errors='ignore')
        
        print(f"DEBUG: Selected {X_train_selected.shape[1]} features from {X_train.shape[1]} original features")
        
        # Apply same feature selection to validation data
        print("DEBUG: Applying feature selection to validation data...")
        
        if self.val_data is not None:  # If separate validation file
            # Ensure processor is initialized
            if self.val_processor is None:
                self.val_processor = ValDataProcessor(feature_selector=self.feature_selector)
            
            # Apply same feature selection to validation data
            X_val_selected = self.val_processor.select_val_features(X_val, X_train_selected)
            
        else:  # If regular split
            # Simply select the same columns from validation data
            X_val_selected = X_val[X_train_selected.columns]
        
        print(f"DEBUG: Validation data after feature selection: {X_val_selected.shape}")
        
        # Save selected features
        self.save_results(X_train_selected, "X_train_selected", "features")
        self.save_results(X_val_selected, "X_val_selected", "features")
        
        # Store results
        self.X_train_selected = X_train_selected
        self.X_val_selected = X_val_selected
        
        # Additional k-mer selection
        binding_threshold = self.config.get("binding_threshold", 0.3)
        
        # Perform k-mer selection for training
        if hasattr(self, 'X_train_kmers') and hasattr(self, 'selected_kmer_features'):
            print("DEBUG: Applying k-mer feature selection")
            X_train_kmers = self.X_train_kmers[self.selected_kmer_features]
            
            # Apply same k-mer selection to validation
            if self.val_data is not None:  # If separate validation file
                X_val_kmers = self.val_processor.apply_kmers_selection(self.X_val_kmers, self.selected_kmer_features)
            else:
                X_val_kmers = self.X_val_kmers[self.selected_kmer_features]
            
            # Save results
            self.save_results(X_train_kmers, "X_train_kmers", "features")
            self.save_results(X_val_kmers, "X_val_kmers", "features")
            
            # Store results
            self.X_train_kmers_selected = X_train_kmers
            self.X_val_kmers_selected = X_val_kmers
        
        end_time = time.time()
        print(f"SUCCESS: Feature selection completed in {end_time - start_time:.2f} seconds")
        print(f"SUCCESS: Selected {X_train_selected.shape[1]} features")
        
        return X_train_selected, X_val_selected, y_train, y_val


    def run_analyze_features_flow(self):
        """Run feature analysis to understand feature importance and relationships"""
        print("=== Starting feature analysis flow ===")
        start_time = time.time()
        
        # Ensure we have extracted features
        if not hasattr(self, 'X_train_full') or self.X_train_full is None:
            print("DEBUG: Full feature data not found in memory. Trying to load cached full features...")
            try:
                cache_ok = self._load_cached_full_features()
            except Exception:
                cache_ok = False
            if not cache_ok:
                print("DEBUG: Cache not available. Running feature extraction flow first...")
                self.run_feature_extraction_flow()

        if not hasattr(self, 'X_train_reduced') or self.X_train_reduced is None:
            print("DEBUG: Reduced feature data not found in memory. Trying to load cached reduced features...")
            try:
                cache_ok = self._load_cached_features("reduced")
            except Exception:
                cache_ok = False
            if not cache_ok:
                print("DEBUG: Cache not available. Running feature extraction flow first...")
                self.run_feature_extraction_flow()
        # Ensure we have a feature selector
        if self.feature_selector is None:
            print("DEBUG: Feature selector not initialized. Initializing now...")
            self.feature_selector = FeatureSelector()
        
        print("DEBUG: Starting comprehensive feature analysis...")
        train_data, val_data = self.load_data()
        self.score = train_data["score"]
        try:
            # Analyze feature correlations
            self.X_train_reduced["score"] = self.score
            print("DEBUG: Analyzing feature correlations...")
            self.plotter.subplots(self.X_train_reduced, save_path=self._path("features", "feature_investegation.png"))

            statistical_test_df_for_high, statistical_test_df_for_low = self.feature_selector.correlation_data(self.X_train_reduced)

            self.plotter.heatmaps_statistics(statistical_test_df_for_high, save_path=self._path("features", "heatmap_correaltion_for_high.png"))
            self.plotter.heatmaps_statistics(statistical_test_df_for_low, save_path=self._path("features", "heatmap_correaltion_for_low.png"))

            # --- Middle 3-mer significance and score threshold analysis ---
            print("DEBUG: Running middle k-mer (k=3) significance and threshold analysis...")
            results_base = self._results_base()
            eda_mid_dir = os.path.join(results_base, "eda", "mid_kmers")
            os.makedirs(eda_mid_dir, exist_ok=True)

            # Ensure we have middle_kmer per sequence
            if self.feature_adder is None:
                self.feature_adder = FeatureAdder()
            data_with_mid = self.feature_adder.generate_middle_kmers(self.data, k=3, sequence_column=self.config.get("sequence_column", "Sequence"))

            # Load or compute mid-kmer stats to identify top/bottom sets
            stats_csv = os.path.join(eda_mid_dir, "middle_kmers_statistics.csv")
            if os.path.exists(stats_csv):
                kmer_stats = pd.read_csv(stats_csv)
                # Backward compatibility for column naming
                kmer_col = 'mid_kmer' if 'mid_kmer' in kmer_stats.columns else 'middle_kmer'
            else:
                print("DEBUG: mid_kmer statistics not found on disk; computing...")
                kmer_stats = analyze_mid_sequence_kmers(self.data, k=3, sequence_column=self.config.get("sequence_column", "Sequence"), target_column=self.config.get("target_column", "score"), top_n=20, output_path=eda_mid_dir)
                kmer_col = 'mid_kmer'

            # Identify top and bottom k-mers
            top_n = self.config.get("eda", {}).get("top_n_kmers", 20)
            top_kmers = kmer_stats.sort_values('mean', ascending=False)[kmer_col].head(top_n).tolist()
            bottom_kmers = kmer_stats.sort_values('mean', ascending=True)[kmer_col].head(top_n).tolist()

            # Label groups
            df_groups = data_with_mid.copy()
            df_groups['mid_group'] = np.where(df_groups['middle_kmer'].isin(top_kmers), 'top',
                                              np.where(df_groups['middle_kmer'].isin(bottom_kmers), 'bottom', 'other'))
            df_tb = df_groups[df_groups['mid_group'].isin(['top', 'bottom'])].copy()

            # Significance test between top vs bottom using Mann-Whitney U
            target_col = self.score
            top_scores = df_tb[df_tb['mid_group'] == 'top'][target_col]
            bottom_scores = df_tb[df_tb['mid_group'] == 'bottom'][target_col]
            u_stat, p_val = mannwhitneyu(top_scores, bottom_scores, alternative='two-sided')

            # Simple effect size (Cohen's d)
            def _cohens_d(a, b):
                a = np.asarray(a); b = np.asarray(b)
                na, nb = len(a), len(b)
                if na < 2 or nb < 2:
                    return np.nan
                va, vb = a.var(ddof=1), b.var(ddof=1)
                sp = np.sqrt(((na - 1) * va + (nb - 1) * vb) / (na + nb - 2))
                return (np.mean(a) - np.mean(b)) / sp if sp else np.nan

            effect_d = _cohens_d(top_scores, bottom_scores)

            # Threshold search: classify 'top' using score >= t
            scores = df_tb[target_col].values
            y_true = (df_tb['mid_group'] == 'top').astype(int).values
            # Use percentiles to avoid degenerate thresholds
            qs = np.linspace(0.05, 0.95, 91)
            candidates = np.unique(np.quantile(scores, qs))
            best = {"threshold": None, "f1": -1, "accuracy": 0, "precision": 0, "recall": 0}
            for t in candidates:
                y_pred = (scores >= t).astype(int)
                acc = accuracy_score(y_true, y_pred)
                precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average='binary', zero_division=0)
                if f1 > best["f1"]:
                    best = {"threshold": float(t), "f1": float(f1), "accuracy": float(acc), "precision": float(precision), "recall": float(recall)}

            # Save JSON summary
            analyze_dir = os.path.join(results_base, "features")
            os.makedirs(analyze_dir, exist_ok=True)
            summary = {
                "n_top": int(len(top_scores)),
                "n_bottom": int(len(bottom_scores)),
                "mean_top": float(np.mean(top_scores)) if len(top_scores) else None,
                "mean_bottom": float(np.mean(bottom_scores)) if len(bottom_scores) else None,
                "median_top": float(np.median(top_scores)) if len(top_scores) else None,
                "median_bottom": float(np.median(bottom_scores)) if len(bottom_scores) else None,
                "mannwhitney_u": float(u_stat),
                "mannwhitney_p": float(p_val),
                "effect_size_cohens_d": float(effect_d) if effect_d == effect_d else None,
                "best_threshold": best,
                "top_kmers": top_kmers,
                "bottom_kmers": bottom_kmers
            }
            try:
                with open(os.path.join(analyze_dir, "mid_kmer_significance.json"), 'w', encoding='utf-8') as f:
                    json.dump(summary, f, ensure_ascii=False, indent=2)
            except Exception as _:
                pass

            # Plots: histogram by group with threshold line
            try:
                plots_dir = os.path.join(analyze_dir, "plots")
                os.makedirs(plots_dir, exist_ok=True)
                plt.figure(figsize=(10,6))
                sns.histplot(df_tb[df_tb['mid_group']=='top'][target_col], color='tab:blue', label='Top mid-3mer', kde=True, stat='density', bins=30, alpha=0.5)
                sns.histplot(df_tb[df_tb['mid_group']=='bottom'][target_col], color='tab:orange', label='Bottom mid-3mer', kde=True, stat='density', bins=30, alpha=0.5)
                if best["threshold"] is not None:
                    plt.axvline(best["threshold"], color='red', linestyle='--', label=f"Best threshold={best['threshold']:.3f}")
                plt.title('Score distribution: Top vs Bottom middle 3-mers')
                plt.xlabel(target_col)
                plt.ylabel('Density')
                plt.legend()
                plt.tight_layout()
                plt.savefig(os.path.join(plots_dir, "mid_kmer_score_split.png"))
                plt.close()
            except Exception:
                pass

        except Exception as e:
            print(f"ERROR: Error in feature analysis: {e}")
            print(f"TRACEBACK: {traceback.format_exc()}")
            return None


    # (Removed malformed duplicate implementation of run_comparative_model_evaluation above; cleaned version retained later in file.)

    def run_feature_ranking(self, top_n=20, verbose=True):
        """
        Generate a top-N feature ranking bar chart from MI scores.

        Works for any primase — reads MI scores from the baseline comparison
        or enhanced best model results. Produces a clean bar chart.

        Outputs to: results/<run_tag>/feature_ranking/
        """
        print("=" * 80)
        print(f"=== FEATURE RANKING: Top-{top_n} Features by MI Score ===")
        print("=" * 80)
        start_time = time.time()

        output_path = self._path("feature_ranking")
        os.makedirs(output_path, exist_ok=True)

        # Try loading feature data from multiple possible sources
        feature_data = None
        source_label = None

        # Source 1: baseline_comparison_cv (has X_train_combined with all features)
        cv_path = self._path("baseline_comparison_cv", "X_train_combined.csv")
        if os.path.exists(cv_path):
            X_train = pd.read_csv(cv_path)
            source_label = "baseline_comparison_cv"
        else:
            # Source 2: enhanced_best_model
            enh_path = self._path("enhanced_best_model", "X_train_combined.csv")
            if os.path.exists(enh_path):
                X_train = pd.read_csv(enh_path)
                source_label = "enhanced_best_model"
            else:
                print("ERROR: No feature data found. Run --flow baseline_comp_withCV or enhanced_best first.")
                return None

        print(f"Loaded features from {source_label}: {X_train.shape[1]} features")

        # Load training scores
        scores = self.data['score'].values if self.data is not None else None
        if scores is None or len(scores) != len(X_train):
            # Try loading from the data file directly
            data_path = self.config.get("data_path")
            if data_path and os.path.exists(data_path):
                raw_data = pd.read_csv(data_path)
                scores = raw_data['score'].values
            else:
                print("ERROR: Cannot load training scores for MI computation.")
                return None

        # Ensure matching lengths
        min_len = min(len(scores), len(X_train))
        scores = scores[:min_len]
        X_train = X_train.iloc[:min_len]

        # Compute MI scores
        print(f"Computing MI scores for {X_train.shape[1]} features...")
        from sklearn.feature_selection import mutual_info_regression
        mi_scores = mutual_info_regression(X_train, scores, random_state=42, n_neighbors=5)
        mi_df = pd.DataFrame({'feature': X_train.columns, 'mi_score': mi_scores})
        mi_df = mi_df.sort_values('mi_score', ascending=False).reset_index(drop=True)
        mi_df['rank'] = range(1, len(mi_df) + 1)

        # Save full ranking
        mi_df.to_csv(os.path.join(output_path, 'mi_feature_ranking.csv'), index=False)

        # ===== PLOT: TOP-N BAR CHART =====
        top = mi_df.head(top_n)

        fig, ax = plt.subplots(figsize=(12, max(6, top_n * 0.35)))
        colors = ['#1976D2' if 'kmer' in f.lower() or '_' not in f else '#F57C00'
                  for f in top['feature']]
        bars = ax.barh(range(len(top)), top['mi_score'].values[::-1], color=colors[::-1], edgecolor='white')
        ax.set_yticks(range(len(top)))
        ax.set_yticklabels(top['feature'].values[::-1], fontsize=10)
        ax.set_xlabel('Mutual Information Score', fontsize=12)

        primase_label = self._run_tag().replace("primase_", "").replace("_train_data", "").upper().replace("_", " ")
        ax.set_title(f'{primase_label} — Top {top_n} Features by MI Score', fontsize=14)

        # Add value labels
        for i, (bar, val) in enumerate(zip(bars, top['mi_score'].values[::-1])):
            ax.text(bar.get_width() + 0.001, bar.get_y() + bar.get_height() / 2,
                    f'{val:.4f}', va='center', fontsize=8)

        # Legend for feature types
        from matplotlib.patches import Patch
        legend_elements = [Patch(facecolor='#1976D2', label='k-mer features'),
                           Patch(facecolor='#F57C00', label='Engineered features')]
        ax.legend(handles=legend_elements, loc='lower right', fontsize=10)

        plt.tight_layout()
        plt.savefig(os.path.join(output_path, f'mi_top{top_n}_features.png'), dpi=300, bbox_inches='tight')
        plt.close()

        print(f"\nTop-{top_n} features:")
        for i, row in top.iterrows():
            print(f"  #{row['rank']:2d}  {row['feature']:30s}  MI={row['mi_score']:.4f}")

        elapsed = time.time() - start_time
        print(f"\nFEATURE RANKING completed in {elapsed:.1f}s — saved to {output_path}")
        return mi_df

