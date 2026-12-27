"""Sequence optimization by steepest-ascent hill climbing.

WHAT THIS IS, AND WHAT IT IS NOT

This module is named `simple_rl` and its class is `SimpleRLGenerator`, but the search it
performs is NOT reinforcement learning. The names are kept because archived result files,
output columns (`RL_Median`) and figure filenames refer to them, and renaming them would
break the published artifacts. The algorithm itself is plain steepest-ascent hill climbing:

  1. Start from a sequence.
  2. Enumerate EVERY single-nucleotide neighbour of the free positions
     (27 free positions x 3 substitutions = 81 neighbours when the 3-nt centre is fixed).
  3. Score them all with the trained model and take the argmax.
  4. Move there only if it is STRICTLY better; otherwise stop at a local optimum.

There is no reward signal, no value function, no policy, no exploration/exploitation
tradeoff and no temporal credit assignment. Nothing is learned during the search: the model
is frozen and is used only as a scoring oracle. An "episode" here is one restart of this
deterministic climb from a fresh random start, not an episode in the reinforcement-learning
sense.

Describe this as greedy local search, or steepest-ascent hill climbing, in anything written
for other people. See docs/PIPELINE.md and REPRODUCE.md for the same statement.
"""
import numpy as np
import pandas as pd
from typing import List, Dict, Callable, Tuple
import warnings
warnings.filterwarnings('ignore')


class SimpleRLGenerator:
    """
    Steepest-ascent hill climbing over sequence space, using the trained model as a frozen
    scoring oracle. Not reinforcement learning; see the module docstring for why the name
    stays.

    Three strategies:
    1. Fixed center + optimize background
    2. Fixed background + optimize center
    3. Full optimization
    """
    
    def __init__(self,
                 model,
                 columns,
                 feature_function: Callable,
                 seq_length: int = 30,
                 center_start: int = 15,
                 center_end: int = 18,
                 seed: int = 42):
        """
        Initialize RL with YOUR model.

        Parameters:
            model: Your trained model (e.g., XGBoost) with .predict() method
            feature_function: Your feature engineering function
            seq_length: Sequence length
            center_start: Center start position
            center_end: Center end position (exclusive)
            seed: Random seed for reproducible candidate generation
        """
        self.model = model
        self.feature_function = feature_function
        self.seq_length = seq_length
        self.center_start = center_start
        self.center_end = center_end
        self.center_length = center_end - center_start
        self.columns = columns
        self.seed = seed
        # Re-seed numpy at init so RL output depends only on the seed, not on
        # which other flows ran beforehand.
        np.random.seed(seed)

        self.nucleotides = list('ACGT')
        
        print("RL Generator initialized:")
        print(f"  Using your trained model")
        print(f"  Sequence length: {seq_length}")
        print(f"  Center: {center_start}:{center_end}")
    
    def _predict_score(self, sequence: str) -> float:
        """Use YOUR model to predict score."""
        # Check if model is ClusterPredictor (has predict_from_sequence method)
        if hasattr(self.model, 'predict_from_sequence'):
            return self.model.predict_from_sequence(sequence, self.feature_function, self.columns)
        else:
            # Regular model
            features = self.feature_function(sequence, self.columns)
            if len(features.shape) == 1:
                features = features.reshape(1, -1)
            return self.model.predict(features)[0]
    
    def _predict_batch(self, sequences: List[str]) -> np.ndarray:
        """Predict scores for multiple sequences."""
        features_list = [self.feature_function(seq, self.columns) for seq in sequences]
        features = np.array(features_list)
        return self.model.predict(features)
    def _predict_median(self, sequence: str, n_evaluations: int = 5) -> float:
        """
        Evaluate sequence multiple times and return MEDIAN.
        More robust than single prediction!
        
        For ClusterPredictor: evaluates same sequence multiple times
        For regular models: adds tiny noise to features
        
        Note: With ClusterPredictor, same sequence = same cluster = same prediction,
        so we optimize by doing single prediction instead of n_evaluations.
        """
        if hasattr(self.model, 'predict_from_sequence'):
            # ClusterPredictor: same sequence always gives same result
            # So just predict once (optimization!)
            return self._predict_score(sequence)
        else:
            # Regular model: add noise to features for robustness
            scores = []
            features = self.feature_function(sequence, self.columns)
            
            for _ in range(n_evaluations):
                if _ == 0:
                    # First one without noise
                    score = self.model.predict(features.reshape(1, -1))[0]
                else:
                    # Others with tiny noise
                    noise = np.random.normal(0, 0.01, features.shape)
                    noisy_features = features + noise
                    score = self.model.predict(noisy_features.reshape(1, -1))[0]
                scores.append(score)
            
            return np.median(scores)    
        
    def _mutate_position(self, sequence: str, position: int) -> List[str]:
        """Generate all possible mutations at a position."""
        mutations = []
        current_nuc = sequence[position]
        for nuc in self.nucleotides:
            if nuc != current_nuc:
                mutated = sequence[:position] + nuc + sequence[position+1:]
                mutations.append(mutated)
        return mutations
    
    def _get_neighbors(self, sequence: str, allowed_positions: List[int]) -> List[str]:
        """Get all 1-mutation neighbors at allowed positions."""
        neighbors = []
        for pos in allowed_positions:
            neighbors.extend(self._mutate_position(sequence, pos))
        return neighbors
    
    def strategy_1_fixed_center(self, 
                                center: str,
                                n_episodes: int = 20,
                                max_steps: int = 100,
                                verbose: bool = True) -> List[Dict]:
        """
        Strategy 1: Fix center, optimize background using RL.
        
        Parameters:
            center: Fixed center (e.g., 'GTC')
            n_episodes: Number of runs
            max_steps: Max optimization steps per run
            verbose: Print progress
            
        Returns:
            List of results
        """
        if verbose:
            print(f"\n{'='*80}")
            print(f"STRATEGY 1: Fixed Center = '{center}'")
            print(f"{'='*80}")
        
        if len(center) != self.center_length:
            raise ValueError(f"Center must be {self.center_length}bp")
        
        results = []
        
        # Positions to optimize (everything except center)
        bg_positions = (
            list(range(self.center_start)) + 
            list(range(self.center_end, self.seq_length))
        )
        
        for episode in range(n_episodes):
            # Random background
            left = ''.join(np.random.choice(self.nucleotides, self.center_start))
            right = ''.join(np.random.choice(self.nucleotides, 
                                            self.seq_length - self.center_end))
            sequence = left + center + right
            
            initial_score = self._predict_median(sequence)
            best_score = initial_score
            
            # Greedy hill climbing
            for step in range(max_steps):
                neighbors = self._get_neighbors(sequence, bg_positions)
                scores = [self._predict_median(n) for n in neighbors]
                
                best_idx = np.argmax(scores)
                best_neighbor_score = scores[best_idx]
                
                if best_neighbor_score > best_score:
                    sequence = neighbors[best_idx]
                    best_score = best_neighbor_score
                else:
                    break
            
            final_score = self._predict_median(sequence)
            
            results.append({
                'episode': episode,
                'strategy': 'strategy_1_fixed_center',
                'center': center,
                'initial_score': initial_score,
                'final_score': final_score,
                'improvement': final_score - initial_score,
                'sequence': sequence,
                'steps': step + 1
            })
            
            if verbose:
                print(f"Ep {episode+1:2d}: {initial_score:.4f} → {final_score:.4f} "
                      f"(Δ={final_score-initial_score:+.4f}, {step+1} steps)")
        
        return results
    

    def strategy_1_fixed_center_minimize(self, 
                                     center: str,
                                     n_episodes: int = 20,
                                     max_steps: int = 100,
                                     verbose: bool = True) -> List[Dict]:
        """
        Strategy 1 REVERSE: Fix center, find WORST background using RL.
        (Hill climbing DOWNWARDS to minimize score)
        
        Parameters:
            center: Fixed center (e.g., 'CTC')
            n_episodes: Number of runs
            max_steps: Max optimization steps per run
            verbose: Print progress
            
        Returns:
            List of results
        """
        if verbose:
            print(f"\n{'='*80}")
            print(f"STRATEGY 1 REVERSE: Fixed Center = '{center}' (MINIMIZE)")
            print(f"{'='*80}")
        
        if len(center) != self.center_length:
            raise ValueError(f"Center must be {self.center_length}bp")
        
        results = []
        
        # Positions to optimize (everything except center)
        bg_positions = (
            list(range(self.center_start)) + 
            list(range(self.center_end, self.seq_length))
        )
        
        for episode in range(n_episodes):
            # Random background
            left = ''.join(np.random.choice(self.nucleotides, self.center_start))
            right = ''.join(np.random.choice(self.nucleotides, 
                                            self.seq_length - self.center_end))
            sequence = left + center + right
            
            initial_score = self._predict_median(sequence)
            best_score = initial_score  # "best" = lowest in this case
            
            # Greedy hill climbing DOWNWARDS (minimize)
            for step in range(max_steps):
                neighbors = self._get_neighbors(sequence, bg_positions)
                scores = [self._predict_median(n) for n in neighbors]
                
                worst_idx = np.argmin(scores)  # ← MINIMIZE!
                worst_neighbor_score = scores[worst_idx]
                
                if worst_neighbor_score < best_score:  # ← Lower is better
                    sequence = neighbors[worst_idx]
                    best_score = worst_neighbor_score
                else:
                    break
            
            final_score = self._predict_median(sequence)
            
            results.append({
                'episode': episode,
                'strategy': 'strategy_1_fixed_center_minimize',
                'center': center,
                'initial_score': initial_score,
                'final_score': final_score,
                'improvement': final_score - initial_score,  # Should be negative!
                'sequence': sequence,
                'steps': step + 1
            })
            
            if verbose:
                print(f"Ep {episode+1:2d}: {initial_score:.4f} → {final_score:.4f} "
                    f"(Δ={final_score-initial_score:+.4f}, {step+1} steps)")
        
        return results
        
    def strategy_2_fixed_background(self,
                                   left_bg: str,
                                   right_bg: str,
                                   n_episodes: int = 20,
                                   max_steps: int = 100,
                                   verbose: bool = True) -> List[Dict]:
        """
        Strategy 2: Fix background, optimize center using RL.
        
        Parameters:
            left_bg: Fixed left background
            right_bg: Fixed right background
            n_episodes: Number of runs
            max_steps: Max optimization steps per run
            verbose: Print progress
            
        Returns:
            List of results
        """
        if verbose:
            print(f"\n{'='*80}")
            print(f"STRATEGY 2: Fixed Background")
            print(f"  Left:  {left_bg}")
            print(f"  Right: {right_bg}")
            print(f"{'='*80}")
        
        if len(left_bg) != self.center_start:
            raise ValueError(f"Left background must be {self.center_start}bp")
        if len(right_bg) != self.seq_length - self.center_end:
            raise ValueError(f"Right background must be {self.seq_length - self.center_end}bp")
        
        results = []
        
        # Positions to optimize (only center)
        center_positions = list(range(self.center_start, self.center_end))
        
        for episode in range(n_episodes):
            # Random center
            center = ''.join(np.random.choice(self.nucleotides, self.center_length))
            sequence = left_bg + center + right_bg
            
            initial_score = self._predict_median(sequence)
            best_score = initial_score
            
            # Greedy hill climbing
            for step in range(max_steps):
                neighbors = self._get_neighbors(sequence, center_positions)
                scores = [self._predict_median(n) for n in neighbors]
                
                best_idx = np.argmax(scores)
                best_neighbor_score = scores[best_idx]
                
                if best_neighbor_score > best_score:
                    sequence = neighbors[best_idx]
                    best_score = best_neighbor_score
                else:
                    break
            
            final_score = self._predict_median(sequence)
            final_center = sequence[self.center_start:self.center_end]
            
            results.append({
                'episode': episode,
                'strategy': 'strategy_2_fixed_background',
                'background': left_bg + '___' + right_bg,
                'initial_score': initial_score,
                'final_score': final_score,
                'improvement': final_score - initial_score,
                'sequence': sequence,
                'center_found': final_center,
                'steps': step + 1
            })
            
            if verbose:
                print(f"Ep {episode+1:2d}: {initial_score:.4f} → {final_score:.4f} "
                      f"(center: {final_center}, Δ={final_score-initial_score:+.4f})")
        
        return results
    
    def strategy_3_full_random(self,
                              n_episodes: int = 20,
                              max_steps: int = 100,
                              verbose: bool = True) -> List[Dict]:
        """
        Strategy 3: Random start, optimize everything using RL.
        
        Parameters:
            n_episodes: Number of runs
            max_steps: Max optimization steps per run
            verbose: Print progress
            
        Returns:
            List of results
        """
        if verbose:
            print(f"\n{'='*80}")
            print(f"STRATEGY 3: Full Random Optimization")
            print(f"{'='*80}")
        
        results = []
        
        # All positions can be optimized
        all_positions = list(range(self.seq_length))
        
        for episode in range(n_episodes):
            # Completely random sequence
            sequence = ''.join(np.random.choice(self.nucleotides, self.seq_length))
            
            initial_score = self._predict_median(sequence)
            best_score = initial_score
            
            # Greedy hill climbing
            for step in range(max_steps):
                neighbors = self._get_neighbors(sequence, all_positions)
                scores = [self._predict_median(n) for n in neighbors]

                
                best_idx = np.argmax(scores)
                best_neighbor_score = scores[best_idx]
                
                if best_neighbor_score > best_score:
                    sequence = neighbors[best_idx]
                    best_score = best_neighbor_score
                else:
                    break
            
            final_score = self._predict_median(sequence)
            
            results.append({
                'episode': episode,
                'strategy': 'strategy_3_full_random',
                'initial_score': initial_score,
                'final_score': final_score,
                'improvement': final_score - initial_score,
                'sequence': sequence,
                'steps': step + 1
            })
            
            if verbose:
                print(f"Ep {episode+1:2d}: {initial_score:.4f} → {final_score:.4f} "
                      f"(Δ={final_score-initial_score:+.4f}, {step+1} steps)")
        
        return results
    
    def run_all_strategies(self,
                          top_centers: List[str],
                          top_backgrounds: List[tuple],
                          n_per_strategy: int = 10) -> pd.DataFrame:
        """
        Run all three strategies.
        
        Parameters:
            top_centers: List of centers for strategy 1
            top_backgrounds: List of (left, right) tuples for strategy 2
            n_per_strategy: Episodes per configuration
            
        Returns:
            DataFrame with all results
        """
        all_results = []
        
        # Strategy 1
        for center in top_centers:
            results = self.strategy_1_fixed_center(center, n_episodes=n_per_strategy)
            all_results.extend(results)
        
        # Strategy 2
        for left_bg, right_bg in top_backgrounds:
            results = self.strategy_2_fixed_background(left_bg, right_bg, 
                                                      n_episodes=n_per_strategy)
            all_results.extend(results)
        
        # Strategy 3
        results = self.strategy_3_full_random(n_episodes=n_per_strategy * len(top_centers))
        all_results.extend(results)
        
        df = pd.DataFrame(all_results)
        return df
    
    def compare_with_eda(self, 
                        rl_results_maximize: pd.DataFrame,  # ← שינוי שם
                        rl_results_minimize: pd.DataFrame,  # ← הוספה
                        eda_top_centers: pd.DataFrame,
                        output_dir: str = '.') -> Dict:
        """
        Compare RL centers by MEDIAN performance.
        """
        print("\n" + "="*80)
        print("RL CENTERS RANKED BY MEDIAN (ROBUST ANALYSIS)")
        print("="*80)
        
        # =========================================================================
        # MAIN ANALYSIS: TOP 8 - MAXIMIZE
        # =========================================================================
        
        strategy1 = rl_results_maximize.copy()  
        
        if len(strategy1) == 0:
            print("⚠️ No Strategy 1 results found!")
            return {}
        
        # Group by center and calculate MEDIAN (and other stats)
        center_stats = strategy1.groupby('center')['final_score'].agg([
            ('count', 'count'),
            ('median', 'median'),
            ('mean', 'mean'),
            ('std', 'std'),
            ('min', 'min'),
            ('max', 'max')
        ]).round(4)
        
        center_stats = center_stats.sort_values('median', ascending=False)
        
        # =========================================================================
        # RESULTS: Top 8
        # =========================================================================
        
        print("\n📊 TOP 8 CENTERS (by MEDIAN score - MAXIMIZE):")
        print("="*80)
        print(f"{'Rank':<6} {'Center':<8} {'Median':<10} {'Mean':<10} {'Std':<10} {'Episodes':<10}")
        print("-"*80)
        
        for i, (center, row) in enumerate(center_stats.head(8).iterrows(), 1):
            marker = "✅" if i == 1 else "  "
            print(f"{marker} #{i:<4} {center:<8} {row['median']:<10.4f} {row['mean']:<10.4f} "
                f"{row['std']:<10.4f} {int(row['count']):<10}")
        
        # =========================================================================
        # WORST 4 from MINIMIZE
        # =========================================================================
        
        print("\n📊 WORST 4 CENTERS (by MEDIAN score - MINIMIZE):")
        print("="*80)
        print(f"{'Rank':<6} {'Center':<8} {'Median':<10} {'Mean':<10} {'Std':<10} {'Episodes':<10}")
        print("-"*80)
        
        if len(rl_results_minimize) > 0:
            # Group minimize results
            worst_stats = rl_results_minimize.groupby('center')['final_score'].agg([
                ('count', 'count'),
                ('median', 'median'),
                ('mean', 'mean'),
                ('std', 'std'),
                ('min', 'min'),
                ('max', 'max')
            ]).round(4)
            
            # Sort by median ASCENDING (lowest first)
            worst_stats = worst_stats.sort_values('median', ascending=True)
            
            for i, (center, row) in enumerate(worst_stats.iterrows(), 1):
                marker = "💀" if i == 1 else "  "
                print(f"{marker} #{i:<4} {center:<8} {row['median']:<10.4f} {row['mean']:<10.4f} "
                    f"{row['std']:<10.4f} {int(row['count']):<10}")
        else:
            print("  ⚠️ No minimize results found!")
            
        # =========================================================================
        # WINNER: Best center by MEDIAN
        # =========================================================================
        
        best_center = center_stats.index[0]
        best_median = center_stats.loc[best_center, 'median']
        best_std = center_stats.loc[best_center, 'std']
        
        print("\n" + "="*80)
        print("🏆 BEST CENTER (by median):")
        print("="*80)
        print(f"  Center:  {best_center}")
        print(f"  Median:  {best_median:.4f}")
        print(f"  Std:     {best_std:.4f}")
        print(f"  Episodes: {int(center_stats.loc[best_center, 'count'])}")
        
        # Find best sequence from this center
        best_center_seqs = strategy1[strategy1['center'] == best_center]
        best_seq_row = best_center_seqs.loc[best_center_seqs['final_score'].idxmax()]
        
        print(f"\n  Best sequence from this center:")
        print(f"  {best_seq_row['sequence']}")
        print(f"  Score: {best_seq_row['final_score']:.4f}")
        
        # =========================================================================
        # COMPARISON WITH EDA
        # =========================================================================
        
        print("\n" + "="*80)
        print("COMPARISON: RL (median) vs EDA (mean)")
        print("="*80)
        
        if 'center' in eda_top_centers.columns:
            top_eda_center = eda_top_centers.iloc[0]['center']
            top_eda_mean = eda_top_centers.iloc[0]['mean_score']
            
            print(f"\nRL winner (by median):   {best_center} (median={best_median:.4f})")
            print(f"EDA winner (by mean):    {top_eda_center} (mean={top_eda_mean:.4f})")
            
            if best_center == top_eda_center:
                print("\n✅✅✅ PERFECT MATCH! RL and EDA agree!")
                print(f"   → {best_center} is the validated active site!")
            elif best_center in eda_top_centers['center'].values[:3]:
                eda_rank = list(eda_top_centers['center'].values).index(best_center) + 1
                print(f"\n✅ GOOD! RL winner is #{eda_rank} in EDA (top 3)")
                print(f"   → {best_center} is a strong candidate")
            elif best_center in eda_top_centers['center'].values[:8]:
                eda_rank = list(eda_top_centers['center'].values).index(best_center) + 1
                print(f"\n→ RL winner is #{eda_rank} in EDA (top 8)")
                print(f"   → {best_center} is a candidate, but check further")
            else:
                print(f"\n⚠️ MISMATCH! RL winner not in EDA top 8")
                print(f"   → Need to investigate why {best_center} scores high in RL")
            
            # Check overlap in top 3
            rl_top3 = set(center_stats.head(3).index)
            eda_top3 = set(eda_top_centers.head(3)['center'].values)
            overlap = rl_top3 & eda_top3
            
            print(f"\nTop 3 overlap:")
            print(f"  RL:  {sorted(rl_top3)}")
            print(f"  EDA: {sorted(eda_top3)}")
            print(f"  Match: {sorted(overlap)} ({len(overlap)}/3)")
            
            if len(overlap) >= 2:
                print(f"\n✅ Strong agreement! {len(overlap)}/3 centers match")
            elif len(overlap) == 1:
                print(f"\n→ Partial agreement: {len(overlap)}/3 centers match")
            else:
                print(f"\n⚠️ Weak agreement: no overlap in top 3")
        
        # =========================================================================
        # CONSISTENCY CHECK
        # =========================================================================
        
        print("\n" + "="*80)
        print("CONSISTENCY CHECK (lower std = more reliable):")
        print("="*80)
        
        # Show top 5 by consistency (lowest std)
        by_consistency = center_stats.sort_values('std').head(5)
        
        print(f"\nMost consistent centers:")
        print(f"{'Center':<8} {'Median':<10} {'Std':<10}")
        print("-"*50)
        for center, row in by_consistency.iterrows():
            print(f"{center:<8} {row['median']:<10.4f} {row['std']:<10.4f}")
        
        # =========================================================================
        # FINAL VERDICT
        # =========================================================================
        
        print("\n" + "="*80)
        print("FINAL VERDICT:")
        print("="*80)
        
        if 'center' in eda_top_centers.columns:
            if best_center == eda_top_centers.iloc[0]['center']:
                print(f"\n✅✅✅ {best_center} is validated as the active site!")
                print(f"   - Ranked #1 by RL (median)")
                print(f"   - Ranked #1 by EDA (mean)")
                print(f"   - Consistent performance (std={best_std:.4f})")
            elif best_center in eda_top_centers['center'].values[:3]:
                print(f"\n✅ {best_center} is a strong candidate")
                print(f"   - Ranked #1 by RL (median)")
                print(f"   - In EDA top 3")
                print(f"   - Worth experimental validation")
            else:
                print(f"\n⚠️ Results unclear - further investigation needed")
                print(f"   - RL suggests: {best_center}")
                print(f"   - EDA suggests: {eda_top_centers.iloc[0]['center']}")
                print(f"   - Consider: Model may need retraining")

        center_stats_for_save = center_stats.reset_index()
        ranking_file = f'{output_dir}/rl_center_rankings.csv'
        center_stats_for_save.to_csv(ranking_file, index=False)
        print(f"\n💾 Saved center rankings to: {ranking_file}")


        return {
            'best_center': best_center,
            'best_median': best_median,
            'best_sequence': best_seq_row['sequence'],
            'best_score': best_seq_row['final_score'],
            'center_stats': center_stats,
            'rl_top3': list(center_stats.head(3).index)
        }


    def build_worst_backgrounds(self, n_backgrounds: int = 10, n_episodes_per_bg: int = 20) -> List[Tuple[str, str]]:
        """
        Build worst possible backgrounds using REVERSE RL (minimize score).
        
        Parameters:
            n_backgrounds: Number of worst backgrounds to generate
            n_episodes_per_bg: Episodes per background search
            
        Returns:
            List of (left_bg, right_bg) tuples
        """
        print("\n" + "="*80)
        print("BUILDING WORST BACKGROUNDS (Reverse RL - Minimize Score)")
        print("="*80)
        print(f"Generating {n_backgrounds} worst backgrounds...")
        print(f"Using {n_episodes_per_bg} episodes per background\n")
        
        worst_backgrounds = []
        bg_positions = (
            list(range(self.center_start)) + 
            list(range(self.center_end, self.seq_length))
        )
        
        for bg_num in range(n_backgrounds):
            print(f"Background {bg_num+1}/{n_backgrounds}:")
            
            best_worst_score = float('inf')
            best_worst_bg = None
            
            for episode in range(n_episodes_per_bg):
                # Random background
                left = ''.join(np.random.choice(self.nucleotides, self.center_start))
                right = ''.join(np.random.choice(self.nucleotides, 
                                                self.seq_length - self.center_end))
                
                # Use a neutral center for testing (AAA)
                test_center = 'AAA'
                sequence = left + test_center + right
                
                initial_score = self._predict_median(sequence)
                current_score = initial_score
                
                # Greedy hill climbing DOWNWARDS (minimize)
                for step in range(100):
                    neighbors = self._get_neighbors(sequence, bg_positions)
                    scores = [self._predict_median(n) for n in neighbors]
                    
                    worst_idx = np.argmin(scores)  # ← MINIMIZE!
                    worst_neighbor_score = scores[worst_idx]
                    
                    if worst_neighbor_score < current_score:
                        sequence = neighbors[worst_idx]
                        current_score = worst_neighbor_score
                    else:
                        break
                
                final_score = self._predict_median(sequence)
                
                # Keep the worst one
                if final_score < best_worst_score:
                    best_worst_score = final_score
                    best_worst_bg = (sequence[:self.center_start], 
                                    sequence[self.center_end:])
            
            worst_backgrounds.append(best_worst_bg)
            print(f"  Found worst background with score: {best_worst_score:.4f}")
        
        print(f"\n✓ Generated {len(worst_backgrounds)} worst backgrounds")
        return worst_backgrounds


    def test_centers_on_worst_backgrounds(self, 
                                        worst_backgrounds: List[Tuple[str, str]]) -> pd.DataFrame:
        """
        Test all 64 possible centers on worst backgrounds.
        Calculate MEDIAN score across all worst backgrounds.
        
        Parameters:
            worst_backgrounds: List of (left_bg, right_bg) tuples
            
        Returns:
            DataFrame with center rankings by robustness (median on worst backgrounds)
        """
        from itertools import product
        
        print("\n" + "="*80)
        print("TESTING ALL 64 CENTERS ON WORST BACKGROUNDS")
        print("="*80)
        print(f"Testing each center on {len(worst_backgrounds)} worst backgrounds\n")
        
        # Generate all 64 possible centers
        all_centers = [''.join(combo) for combo in product('ACGT', repeat=self.center_length)]
        
        results = []
        
        for i, center in enumerate(all_centers):
            if (i+1) % 16 == 0:
                print(f"Tested {i+1}/64 centers...")
            
            # Test this center on all worst backgrounds
            scores = []
            for left_bg, right_bg in worst_backgrounds:
                sequence = left_bg + center + right_bg
                score = self._predict_median(sequence)
                scores.append(score)
            
            # Calculate statistics
            median_score = np.median(scores)
            mean_score = np.mean(scores)
            std_score = np.std(scores)
            max_score = np.max(scores)
            min_score = np.min(scores)
            
            results.append({
                'center': center,
                'median_on_worst': median_score,
                'mean_on_worst': mean_score,
                'std_on_worst': std_score,
                'max_on_worst': max_score,
                'min_on_worst': min_score,
                'n_backgrounds_tested': len(worst_backgrounds)
            })
        
        results_df = pd.DataFrame(results)
        results_df = results_df.sort_values('median_on_worst', ascending=False)
        
        print(f"\n✓ Completed testing all 64 centers")
        
        # Print top 10
        print("\n" + "="*80)
        print("TOP 10 MOST ROBUST CENTERS (highest median on worst backgrounds):")
        print("="*80)
        print(f"{'Rank':<6} {'Center':<8} {'Median':<10} {'Mean':<10} {'Std':<10}")
        print("-"*60)
        
        for i, row in results_df.head(10).iterrows():
            marker = "✅" if i == 0 else "  "
            print(f"{marker} #{i+1:<4} {row['center']:<8} {row['median_on_worst']:<10.4f} "
                f"{row['mean_on_worst']:<10.4f} {row['std_on_worst']:<10.4f}")
        
        print("\n" + "="*80)
        print("BOTTOM 10 CENTERS (lowest median on worst backgrounds):")
        print("="*80)
        print(f"{'Rank':<6} {'Center':<8} {'Median':<10} {'Mean':<10} {'Std':<10}")
        print("-"*60)
        
        for i, (idx, row) in enumerate(results_df.tail(10).iterrows(), 55):
            print(f"  #{i:<4} {row['center']:<8} {row['median_on_worst']:<10.4f} "
                f"{row['mean_on_worst']:<10.4f} {row['std_on_worst']:<10.4f}")
        
        return results_df

        # # =========================================================================
        # # STRATEGY 2 ANALYSIS: Which centers were discovered?
        # # =========================================================================
        
        # strategy2 = rl_results[rl_results['strategy'] == 'strategy_2_fixed_background'].copy()
        
        # if len(strategy2) > 0:
        #     print("\n" + "="*80)
        #     print("STRATEGY 2 ANALYSIS: Centers Discovered from Fixed Backgrounds")
        #     print("="*80)
            
        #     # Group by discovered center
        #     center_discovered = strategy2.groupby('center_found')['final_score'].agg([
        #         ('count', 'count'),
        #         ('median', 'median'),
        #         ('mean', 'mean'),
        #         ('std', 'std'),
        #         ('max', 'max')
        #     ]).round(4).sort_values('median', ascending=False)
            
        #     print("\nTop centers discovered (by median):")
        #     print(f"{'Center':<8} {'Median':<10} {'Mean':<10} {'Std':<10} {'Times Found':<12}")
        #     print("-"*60)
        #     for center, row in center_discovered.head(8).iterrows():
        #         print(f"{center:<8} {row['median']:<10.4f} {row['mean']:<10.4f} "
        #             f"{row['std']:<10.4f} {int(row['count']):<12}")
            
        #     # Compare with Strategy 1
        #     strategy1_top = set(center_stats.head(3).index)
        #     strategy2_top = set(center_discovered.head(3).index)
        #     overlap_s2 = strategy1_top & strategy2_top
            
        #     print(f"\nAgreement between Strategy 1 and 2:")
        #     print(f"  Strategy 1 top 3: {sorted(strategy1_top)}")
        #     print(f"  Strategy 2 top 3: {sorted(strategy2_top)}")
        #     print(f"  Overlap: {sorted(overlap_s2)} ({len(overlap_s2)}/3)")
        
        # # =========================================================================
        # # STRATEGY 3 ANALYSIS: What centers emerged?
        # # =========================================================================
        
        # strategy3 = rl_results[rl_results['strategy'] == 'strategy_3_full_random'].copy()
        
        # if len(strategy3) > 0:
        #     print("\n" + "="*80)
        #     print("STRATEGY 3 ANALYSIS: Centers from Full Random Optimization")
        #     print("="*80)
            
        #     # Extract center from each sequence
        #     strategy3['center_extracted'] = strategy3['sequence'].apply(
        #         lambda seq: seq[self.center_start:self.center_end]
        #     )
            
        #     # Group by center
        #     center_random = strategy3.groupby('center_extracted')['final_score'].agg([
        #         ('count', 'count'),
        #         ('median', 'median'),
        #         ('mean', 'mean'),
        #         ('max', 'max')
        #     ]).round(4).sort_values('median', ascending=False)
            
        #     print("\nTop centers from random search (by median):")
        #     print(f"{'Center':<8} {'Median':<10} {'Mean':<10} {'Times Found':<12}")
        #     print("-"*50)
        #     for center, row in center_random.head(8).iterrows():
        #         print(f"{center:<8} {row['median']:<10.4f} {row['mean']:<10.4f} "
        #             f"{int(row['count']):<12}")
            
        #     # Compare with Strategy 1
        #     strategy3_top = set(center_random.head(3).index)
        #     overlap_s3 = strategy1_top & strategy3_top
            
        #     print(f"\nAgreement between Strategy 1 and 3:")
        #     print(f"  Strategy 1 top 3: {sorted(strategy1_top)}")
        #     print(f"  Strategy 3 top 3: {sorted(strategy3_top)}")
        #     print(f"  Overlap: {sorted(overlap_s3)} ({len(overlap_s3)}/3)")
        
        # # =========================================================================
        # # CROSS-STRATEGY SUMMARY
        # # =========================================================================
        
        # print("\n" + "="*80)
        # print("CROSS-STRATEGY VALIDATION")
        # print("="*80)
        
        # all_strategies_top3 = {
        #     'Strategy 1 (Fixed Center)': set(center_stats.head(3).index)
        # }
        
        # if len(strategy2) > 0:
        #     all_strategies_top3['Strategy 2 (Fixed Background)'] = set(center_discovered.head(3).index)
        
        # if len(strategy3) > 0:
        #     all_strategies_top3['Strategy 3 (Full Random)'] = set(center_random.head(3).index)
        
        # # Find consensus
        # all_centers = set()
        # for centers in all_strategies_top3.values():
        #     all_centers.update(centers)
        
        # print("\nConsensus centers (appear in multiple strategies):")
        # for center in sorted(all_centers):
        #     count = sum(1 for s_centers in all_strategies_top3.values() if center in s_centers)
        #     strategies = [name for name, centers in all_strategies_top3.items() if center in centers]
            
        #     if count >= 2:
        #         print(f"  ✅ {center}: Found in {count}/{len(all_strategies_top3)} strategies")
        #         for s in strategies:
        #             print(f"      - {s}")
        #     elif count == 1:
        #         print(f"  → {center}: Found in {count}/{len(all_strategies_top3)} strategy only")

        # return {
        #     'best_center': best_center,
        #     'best_median': best_median,
        #     'best_sequence': best_seq_row['sequence'],
        #     'best_score': best_seq_row['final_score'],
        #     'center_stats': center_stats,
        #     'rl_top3': list(center_stats.head(3).index)
        # }