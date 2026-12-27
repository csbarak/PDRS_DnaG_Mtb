import pandas as pd
import numpy as np
from typing import List, Dict, Optional
import matplotlib.pyplot as plt
import seaborn as sns
from itertools import product

# Pandas display settings - to see all columns
pd.set_option('display.max_columns', None)  # Show all columns
pd.set_option('display.max_rows', None)     # Show all rows
pd.set_option('display.width', None)        # Don't wrap to multiple lines
pd.set_option('display.max_colwidth', None) # Show full column content

class MotifValidator:
    """
    Class for validating predicted trinucleotide centers against experimental sequences.
    Checks if predicted motifs appear in sequences that bound to primase.
    """
    
    def __init__(self, 
                 predicted_centers: List[str],
                 experimental_sequences: List[str],
                 oligo_ids: Optional[List] = None):  # <-- שינוי 1: הוספת oligo_ids
        """
        Parameters:
        -----------
        predicted_centers : List[str]
            List of predicted 3bp centers from computational pipeline
        experimental_sequences : List[str]
            List of sequences that bound to primase in experiment
        oligo_ids : List, optional
            List of oligo IDs corresponding to the sequences
        """
        self.predicted_centers = [c.upper() for c in predicted_centers]
        self.exp_sequences = [s.upper() for s in experimental_sequences]
        self.sequence_length = len(self.exp_sequences[0]) if self.exp_sequences else 0
        
        # Store oligo IDs (if not provided, use indices)
        if oligo_ids is None:
            self.oligo_ids = list(range(len(experimental_sequences)))
        else:
            self.oligo_ids = oligo_ids
        
        # Calculate all possible trinucleotides for background
        self.all_possible_trinucleotides = [''.join(p) for p in product('ACGT', repeat=3)]
        
        # Results
        self.validation_results = pd.DataFrame()
        self.background_stats = {}
        self.center_to_oligos = {}  # <-- שינוי 2: מיפוי סנטרים לאוליגואים
        
    def analyze_centers(self) -> pd.DataFrame:
        """
        Analyze each predicted center: 
        - How many sequences contain it
        - How many times it appears total
        - Where it appears (positions)
        - Which oligos contain it
        """
        results = []
        
        for center in self.predicted_centers:
            sequences_with = 0
            total_occurrences = 0
            positions = []
            oligo_list = [] 
            oligo_positions = {}  
            
            for seq, oligo_id in zip(self.exp_sequences, self.oligo_ids): 
                # Check if center appears in sequence
                if center in seq:
                    sequences_with += 1
                    oligo_list.append(oligo_id) 
                    
                    # Count occurrences
                    count = seq.count(center)
                    total_occurrences += count
                    
                    # Find positions
                    oligo_pos = []  
                    start = 0
                    while True:
                        pos = seq.find(center, start)
                        if pos == -1:
                            break
                        positions.append(pos)
                        oligo_pos.append(pos)  
                        start = pos + 1
                    
                    oligo_positions[oligo_id] = oligo_pos  
            
            # Store mapping  of center to oligos and their positions
            self.center_to_oligos[center] = {
                'oligo_ids': oligo_list,
                'oligo_positions': oligo_positions
            }
            
            results.append({
                'center': center,
                'sequences_with_center': sequences_with,
                'percent_sequences': (sequences_with / len(self.exp_sequences)) * 100,
                'total_occurrences': total_occurrences,
                'avg_per_sequence': total_occurrences / len(self.exp_sequences),
                'positions': positions,
                'oligo_ids': oligo_list, 
                'found': sequences_with > 0
            })
        
        self.validation_results = pd.DataFrame(results)
        return self.validation_results.sort_values('sequences_with_center', ascending=False)
    
    def get_oligos_for_center(self, center: str) -> pd.DataFrame: 
        """
        Get detailed information about all oligos containing a specific center.
        
        Parameters:
        -----------
        center : str
            The center to query
            
        Returns:
        --------
        pd.DataFrame with oligo details (ID, sequence, positions of center)
        """
        center = center.upper()
        
        if center not in self.center_to_oligos:
            print(f"Center {center} not analyzed yet. Run analyze_centers() first!")
            return pd.DataFrame()
        
        oligo_ids = self.center_to_oligos[center]['oligo_ids']
        oligo_positions = self.center_to_oligos[center]['oligo_positions']
        
        # Get oligo details
        oligo_details = []
        for oligo_id in oligo_ids:
            idx = self.oligo_ids.index(oligo_id)
            seq = self.exp_sequences[idx]
            positions = oligo_positions[oligo_id]
            
            oligo_details.append({
                'oligo_id': oligo_id,
                'sequence': seq,
                'positions': positions,
                'num_occurrences': len(positions)
            })
        
        return pd.DataFrame(oligo_details)
    
    def export_oligos_per_center(self, output_file: str) -> pd.DataFrame:  
        """
        Export a mapping of each center to its oligo IDs to a CSV file.
        
        Parameters:
        -----------
        output_file : str
            Path to output CSV file
            
        Returns:
        --------
        pd.DataFrame with the mapping
        """
        export_data = []
        
        for center in self.predicted_centers:
            if center in self.center_to_oligos:
                oligo_ids = self.center_to_oligos[center]['oligo_ids']
                for oligo_id in oligo_ids:
                    export_data.append({
                        'center': center,
                        'oligo_id': oligo_id
                    })
        
        df = pd.DataFrame(export_data)
        df.to_csv(output_file, index=False)
        print(f"Exported center-to-oligo mapping to {output_file}")
        
        return df
    
    # כל שאר הפונקציות נשארות בדיוק אותו דבר...
    def calculate_background_expectation(self) -> pd.DataFrame:
        """
        Calculate expected occurrence for each center based on random background.
        Compares predicted centers to all possible trinucleotides.
        """
        # Calculate occurrence of all trinucleotides
        all_trinuc_stats = {}
        
        for trinuc in self.all_possible_trinucleotides:
            sequences_with = sum(1 for seq in self.exp_sequences if trinuc in seq)
            total_occ = sum(seq.count(trinuc) for seq in self.exp_sequences)
            
            all_trinuc_stats[trinuc] = {
                'sequences_with': sequences_with,
                'total_occurrences': total_occ
            }
        
        # Calculate average for background
        avg_seqs_with = np.mean([s['sequences_with'] for s in all_trinuc_stats.values()])
        avg_occurrences = np.mean([s['total_occurrences'] for s in all_trinuc_stats.values()])
        
        self.background_stats = {
            'avg_sequences_with': avg_seqs_with,
            'avg_occurrences': avg_occurrences,
            'all_trinuc_stats': all_trinuc_stats
        }
        
        # Add enrichment to validation results
        if not self.validation_results.empty:
            self.validation_results['enrichment_vs_background'] = (
                self.validation_results['sequences_with_center'] / avg_seqs_with
            )
            self.validation_results['occurrence_enrichment'] = (
                self.validation_results['total_occurrences'] / avg_occurrences
            )
        
        return self.validation_results
    
    def get_co_occurrence(self) -> pd.DataFrame:
        """
        Check which predicted centers appear together in the same sequences.
        """
        co_occurrence = pd.DataFrame(
            0, 
            index=self.predicted_centers, 
            columns=self.predicted_centers
        )
        
        for seq in self.exp_sequences:
            centers_in_seq = [c for c in self.predicted_centers if c in seq]
            
            # Mark co-occurrence
            for c1 in centers_in_seq:
                for c2 in centers_in_seq:
                    co_occurrence.loc[c1, c2] += 1
        
        return co_occurrence
    
    def analyze_position_distribution(self, center: str) -> Dict:
        """
        Analyze where a specific center appears in sequences (position distribution).
        """
        center = center.upper()
        
        if center not in self.predicted_centers:
            print(f"Center {center} not in predicted centers!")
            return {}
        
        positions = []
        for seq in self.exp_sequences:
            start = 0
            while True:
                pos = seq.find(center, start)
                if pos == -1:
                    break
                positions.append(pos)
                start = pos + 1
        
        if not positions:
            return {'center': center, 'positions': [], 'message': 'Not found in any sequence'}
        
        return {
            'center': center,
            'positions': positions,
            'mean_position': np.mean(positions),
            'median_position': np.median(positions),
            'position_std': np.std(positions),
            'most_common_position': max(set(positions), key=positions.count)
        }
    
    def plot_validation_summary(self, figsize=(14, 10)):
        """
        Visualize validation results
        """
        if self.validation_results.empty:
            print("Run analyze_centers() first!")
            return
        
        fig, axes = plt.subplots(2, 3, figsize=figsize)
        
        # 1. Found vs Not Found - FIX HERE
        ax1 = axes[0, 0]
        found_counts = self.validation_results['found'].value_counts()
        
        # Create labels and colors based on what actually exists
        labels = []
        colors = []
        if False in found_counts.index:
            labels.append('Not Found')
            colors.append('lightcoral')
        if True in found_counts.index:
            labels.append('Found')
            colors.append('lightgreen')
        
        ax1.pie(found_counts, labels=labels, autopct='%1.1f%%', colors=colors)
        ax1.set_title('Predicted Centers Found in Experimental Data')
        
        # 2. Sequences containing each center
        ax2 = axes[0, 1]
        colors_bar = ['green' if f else 'red' for f in self.validation_results['found']]
        self.validation_results.plot(
            x='center', y='sequences_with_center', kind='bar',
            ax=ax2, color=colors_bar, legend=False
        )
        ax2.set_ylabel('Number of Sequences')
        ax2.set_title('Sequences Containing Each Predicted Center')
        ax2.tick_params(axis='x', rotation=45)
        
        # 3. Percent of sequences
        ax3 = axes[0, 2]
        self.validation_results.plot(
            x='center', y='percent_sequences', kind='bar',
            ax=ax3, color=colors_bar, legend=False
        )
        ax3.set_ylabel('Percentage')
        ax3.set_title('% of Sequences with Each Center')
        ax3.tick_params(axis='x', rotation=45)
        ax3.axhline(y=50, color='black', linestyle='--', alpha=0.5, label='50%')
        ax3.legend()
        
        # 4. Total occurrences
        ax4 = axes[1, 0]
        self.validation_results.plot(
            x='center', y='total_occurrences', kind='bar',
            ax=ax4, color='purple', legend=False
        )
        ax4.set_ylabel('Total Occurrences')
        ax4.set_title('Total Occurrences Across All Sequences')
        ax4.tick_params(axis='x', rotation=45)
        
        # 5. Enrichment vs background (if calculated)
        ax5 = axes[1, 1]
        if 'enrichment_vs_background' in self.validation_results.columns:
            colors_enrich = ['green' if e > 1 else 'red' 
                        for e in self.validation_results['enrichment_vs_background']]
            self.validation_results.plot(
                x='center', y='enrichment_vs_background', kind='bar',
                ax=ax5, color=colors_enrich, legend=False
            )
            ax5.axhline(y=1.0, color='black', linestyle='--', label='Background level')
            ax5.set_ylabel('Enrichment Fold')
            ax5.set_title('Enrichment vs Random Background')
            ax5.tick_params(axis='x', rotation=45)
            ax5.legend()
        else:
            ax5.text(0.5, 0.5, 'Run calculate_background_expectation()\nto see enrichment',
                    ha='center', va='center', transform=ax5.transAxes)
            ax5.set_title('Enrichment Analysis')
        
        # 6. Average occurrences per sequence
        ax6 = axes[1, 2]
        self.validation_results.plot(
            x='center', y='avg_per_sequence', kind='bar',
            ax=ax6, color='steelblue', legend=False
        )
        ax6.set_ylabel('Average per Sequence')
        ax6.set_title('Average Occurrences per Sequence')
        ax6.tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        return fig
    
    def plot_position_heatmap(self, top_n: int = 10):
        """
        Plot heatmap showing where centers appear along sequences
        """
        if self.validation_results.empty:
            print("Run analyze_centers() first!")
            return
        
        # Take top N most common centers
        top_centers = self.validation_results.nlargest(top_n, 'sequences_with_center')
        
        # Create position matrix
        position_matrix = np.zeros((len(top_centers), self.sequence_length - 2))
        
        for idx, row in enumerate(top_centers.itertuples()):
            positions = row.positions
            for pos in positions:
                if pos < self.sequence_length - 2:
                    position_matrix[idx, pos] += 1
        
        # Plot
        fig, ax = plt.subplots(figsize=(15, 6))
        sns.heatmap(position_matrix, 
                   yticklabels=top_centers['center'].values,
                   xticklabels=range(self.sequence_length - 2),
                   cmap='YlOrRd', ax=ax, cbar_kws={'label': 'Occurrences'})
        ax.set_xlabel('Position in Sequence')
        ax.set_ylabel('Predicted Center')
        ax.set_title('Position Distribution of Predicted Centers')
        
        return fig
    

    def analyze_additional_trimers(self, additional_trimers: List[str], label: str = 'flanking') -> pd.DataFrame:
        """
        Analyze additional trimers (e.g., flanking trimers from RL) same as centers.
        
        Parameters:
        -----------
        additional_trimers : List[str]
            List of 3bp trimers to analyze
        label : str
            Label for this set of trimers (e.g., 'flanking', 'other')
            
        Returns:
        --------
        pd.DataFrame with analysis results
        """
        additional_trimers = [t.upper() for t in additional_trimers]
        results = []
        trimer_to_oligos = {}
        
        for trimer in additional_trimers:
            sequences_with = 0
            total_occurrences = 0
            positions = []
            oligo_list = []
            oligo_positions = {}
            
            for seq, oligo_id in zip(self.exp_sequences, self.oligo_ids):
                if trimer in seq:
                    sequences_with += 1
                    oligo_list.append(oligo_id)
                    
                    count = seq.count(trimer)
                    total_occurrences += count
                    
                    oligo_pos = []
                    start = 0
                    while True:
                        pos = seq.find(trimer, start)
                        if pos == -1:
                            break
                        positions.append(pos)
                        oligo_pos.append(pos)
                        start = pos + 1
                    
                    oligo_positions[oligo_id] = oligo_pos
            
            trimer_to_oligos[trimer] = {
                'oligo_ids': oligo_list,
                'oligo_positions': oligo_positions
            }
            
            results.append({
                'trimer': trimer,
                'type': label,
                'sequences_with_trimer': sequences_with,
                'percent_sequences': (sequences_with / len(self.exp_sequences)) * 100,
                'total_occurrences': total_occurrences,
                'avg_per_sequence': total_occurrences / len(self.exp_sequences),
                'oligo_ids': oligo_list,
                'positions': positions,
                'found': sequences_with > 0
            })
        
        df = pd.DataFrame(results)
        
        # Add enrichment if background calculated
        if self.background_stats:
            avg_seqs = self.background_stats['avg_sequences_with']
            avg_occ = self.background_stats['avg_occurrences']
            df['enrichment_vs_background'] = df['sequences_with_trimer'] / avg_seqs
            df['occurrence_enrichment'] = df['total_occurrences'] / avg_occ
        
        # Store results
        setattr(self, f'{label}_trimers_results', df)
        setattr(self, f'{label}_to_oligos', trimer_to_oligos)
        
        return df.sort_values('sequences_with_trimer', ascending=False)

    def compare_trimer_sets(self, set1_label: str = 'centers', set2_label: str = 'flanking') -> pd.DataFrame:
        """
        Compare two sets of trimers (e.g., centers vs flanking).
        
        Returns combined comparison table.
        """
        # Get the two result sets
        if set1_label == 'centers':
            df1 = self.validation_results.copy()
            df1.rename(columns={
                'center': 'trimer',
                'sequences_with_center': 'sequences_with_trimer'
            }, inplace=True)
            df1['type'] = 'center'
        else:
            df1 = getattr(self, f'{set1_label}_trimers_results', pd.DataFrame())
        
        df2 = getattr(self, f'{set2_label}_trimers_results', pd.DataFrame())
        
        if df1.empty or df2.empty:
            print(f"One of the result sets is empty. Run analyze first!")
            return pd.DataFrame()
        
        # Combine
        combined = pd.concat([df1, df2], ignore_index=True)
        combined = combined.sort_values('enrichment_vs_background', ascending=False)
        
        return combined

    def get_co_occurrence_between_sets(self, set1_trimers: List[str], set2_trimers: List[str]) -> pd.DataFrame:
        """
        Check co-occurrence between two sets of trimers.
        For example: centers vs flanking trimers.
        
        Parameters:
        -----------
        set1_trimers : List[str]
            First set (e.g., your predicted centers)
        set2_trimers : List[str]
            Second set (e.g., flanking trimers)
            
        Returns:
        --------
        pd.DataFrame with co-occurrence matrix
        """
        set1_trimers = [t.upper() for t in set1_trimers]
        set2_trimers = [t.upper() for t in set2_trimers]
        
        results = []
        
        for t1 in set1_trimers:
            for t2 in set2_trimers:
                sequences_with_both = 0
                sequences_with_t1 = 0
                sequences_with_t2 = 0
                oligos_with_both = []
                
                for seq, oligo_id in zip(self.exp_sequences, self.oligo_ids):
                    has_t1 = t1 in seq
                    has_t2 = t2 in seq
                    
                    if has_t1:
                        sequences_with_t1 += 1
                    if has_t2:
                        sequences_with_t2 += 1
                    if has_t1 and has_t2:
                        sequences_with_both += 1
                        oligos_with_both.append(oligo_id)
                
                # Expected if independent
                expected = (sequences_with_t1 / len(self.exp_sequences)) * sequences_with_t2
                enrichment = sequences_with_both / expected if expected > 0 else 0
                
                results.append({
                    'set1_trimer': t1,
                    'set2_trimer': t2,
                    'sequences_with_both': sequences_with_both,
                    'sequences_with_set1': sequences_with_t1,
                    'sequences_with_set2': sequences_with_t2,
                    'expected_cooccurrence': expected,
                    'enrichment': enrichment,
                    'percent_of_set1': (sequences_with_both / sequences_with_t1 * 100) if sequences_with_t1 > 0 else 0,
                    'percent_of_set2': (sequences_with_both / sequences_with_t2 * 100) if sequences_with_t2 > 0 else 0,
                    'oligo_ids': oligos_with_both
                })
        
        df = pd.DataFrame(results)
        return df.sort_values('enrichment', ascending=False)

    def plot_trimer_comparison(self, set1_label: str = 'centers', set2_label: str = 'flanking', figsize=(14, 6)):
        """
        Compare two sets of trimers visually.
        """
        combined = self.compare_trimer_sets(set1_label, set2_label)
        
        if combined.empty:
            return
        
        fig, axes = plt.subplots(1, 2, figsize=figsize)
        
        # Plot 1: Enrichment comparison
        ax1 = axes[0]
        colors = ['steelblue' if t == set1_label or t == 'center' else 'orange' 
                for t in combined['type']]
        ax1.bar(range(len(combined)), combined['enrichment_vs_background'], color=colors)
        ax1.axhline(y=1.0, color='black', linestyle='--', label='Background')
        ax1.set_xticks(range(len(combined)))
        ax1.set_xticklabels(combined['trimer'], rotation=45, ha='right')
        ax1.set_ylabel('Enrichment vs Background')
        ax1.set_title(f'Enrichment Comparison: {set1_label} vs {set2_label}')
        ax1.legend([f'{set1_label}', f'{set2_label}', 'Background'])
        
        # Plot 2: Occurrence comparison
        ax2 = axes[1]
        ax2.bar(range(len(combined)), combined['sequences_with_trimer'], color=colors)
        ax2.set_xticks(range(len(combined)))
        ax2.set_xticklabels(combined['trimer'], rotation=45, ha='right')
        ax2.set_ylabel('Number of Sequences')
        ax2.set_title(f'Occurrence: {set1_label} vs {set2_label}')
        
        plt.tight_layout()
        return fig


    def analyze_high_activity_centers(self, 
                                    activity_values: List[float],
                                    activity_threshold: float = 250,
                                    activity_label: str = 'Arbitrary Units') -> pd.DataFrame:
        """
        Analyze which centers appear in high-activity sequences.
        
        Parameters:
        -----------
        activity_values : List[float]
            Activity values (e.g., Arbitrary Units) for each sequence
        activity_threshold : float
            Threshold for "high activity"
        activity_label : str
            Label for the activity metric (for display)
            
        Returns:
        --------
        pd.DataFrame with high-activity analysis
        """
        if len(activity_values) != len(self.exp_sequences):
            print(f"Error: activity_values length ({len(activity_values)}) != sequences length ({len(self.exp_sequences)})")
            return pd.DataFrame()
        
        # Convert to numpy array for easier manipulation
        activity_array = np.array(activity_values)
        
        # Find high activity sequences
        high_activity_mask = activity_array > activity_threshold
        n_high = high_activity_mask.sum()
        
        print(f"\n=== High Activity Analysis ({activity_label} > {activity_threshold}) ===")
        print(f"Total sequences: {len(self.exp_sequences)}")
        print(f"High activity sequences: {n_high} ({n_high/len(self.exp_sequences)*100:.1f}%)")
        print(f"Mean {activity_label}: {np.nanmean(activity_array):.2f}")
        print(f"Mean high activity: {np.nanmean(activity_array[high_activity_mask]):.2f}\n")
        
        results = []
        
        for center in self.predicted_centers:
            # Find sequences with this center
            has_center = np.array([center in seq for seq in self.exp_sequences])
            
            # Count in high activity sequences
            high_with_center = (has_center & high_activity_mask).sum()
            total_high = high_activity_mask.sum()
            
            # Count in all sequences
            total_with_center = has_center.sum()
            total_all = len(self.exp_sequences)
            
            # Calculate percentages
            high_percent = (high_with_center / total_high * 100) if total_high > 0 else 0
            all_percent = (total_with_center / total_all * 100) if total_all > 0 else 0
            
            # Enrichment in high activity
            enrichment = high_percent / all_percent if all_percent > 0 else 0
            
            # Get oligo IDs and activity values for sequences with this center in high activity
            high_oligos = []
            for i, (seq, oligo_id, au) in enumerate(zip(self.exp_sequences, self.oligo_ids, activity_values)):
                if high_activity_mask[i] and center in seq:
                    high_oligos.append({
                        'oligo_id': oligo_id,
                        'activity': au,
                        'sequence': seq
                    })
            
            # Sort by activity
            high_oligos = sorted(high_oligos, key=lambda x: x['activity'], reverse=True)
            
            # Mean activity for sequences with this center
            center_activities = activity_array[has_center]
            mean_activity_with_center = np.nanmean(center_activities) if len(center_activities) > 0 else np.nan
            
            results.append({
                'center': center,
                'high_activity_count': high_with_center,
                'high_activity_percent': high_percent,
                'total_with_center': total_with_center,
                'total_percent': all_percent,
                'enrichment_in_high': enrichment,
                'mean_activity': mean_activity_with_center,
                'high_oligos': high_oligos
            })
        
        results_df = pd.DataFrame(results)
        results_df = results_df.sort_values('high_activity_count', ascending=False)
        
        # Store for later use
        self.high_activity_results = results_df
        self.activity_threshold = activity_threshold
        
        return results_df

    def plot_activity_analysis(self, figsize=(14, 10)):
        """
        Visualize high-activity analysis results
        """
        if not hasattr(self, 'high_activity_results') or self.high_activity_results.empty:
            print("Run analyze_high_activity_centers() first!")
            return
        
        fig, axes = plt.subplots(2, 2, figsize=figsize)
        
        # 1. Count in high activity sequences
        ax1 = axes[0, 0]
        colors = ['green' if e > 1.0 else 'orange' if e > 0.8 else 'red' 
                for e in self.high_activity_results['enrichment_in_high']]
        self.high_activity_results.plot(
            x='center', y='high_activity_count', kind='bar',
            ax=ax1, color=colors, legend=False
        )
        ax1.set_ylabel('Count')
        ax1.set_title(f'Centers in High Activity Sequences (AU > {self.activity_threshold})')
        ax1.tick_params(axis='x', rotation=45)
        
        # 2. Enrichment in high activity
        ax2 = axes[0, 1]
        self.high_activity_results.plot(
            x='center', y='enrichment_in_high', kind='bar',
            ax=ax2, color=colors, legend=False
        )
        ax2.axhline(y=1.0, color='black', linestyle='--', label='No enrichment')
        ax2.set_ylabel('Enrichment')
        ax2.set_title('Enrichment in High Activity vs All Sequences')
        ax2.tick_params(axis='x', rotation=45)
        ax2.legend()
        
        # 3. Percentage comparison
        ax3 = axes[1, 0]
        x = np.arange(len(self.high_activity_results))
        width = 0.35
        ax3.bar(x - width/2, self.high_activity_results['high_activity_percent'], 
                width, label='% in high activity', color='steelblue')
        ax3.bar(x + width/2, self.high_activity_results['total_percent'], 
                width, label='% in all sequences', color='lightgray')
        ax3.set_ylabel('Percentage')
        ax3.set_title('Percentage of Sequences Containing Center')
        ax3.set_xticks(x)
        ax3.set_xticklabels(self.high_activity_results['center'], rotation=45)
        ax3.legend()
        
        # 4. Mean activity per center
        ax4 = axes[1, 1]
        self.high_activity_results.plot(
            x='center', y='mean_activity', kind='bar',
            ax=ax4, color='purple', legend=False
        )
        ax4.set_ylabel('Mean Arbitrary Units')
        ax4.set_title('Mean Activity for Sequences Containing Each Center')
        ax4.tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        return fig

    def export_high_activity_oligos(self, output_dir: str = 'validation_results'):
        """
        Export oligos with high activity for each center
        """
        import os
        
        if not hasattr(self, 'high_activity_results'):
            print("Run analyze_high_activity_centers() first!")
            return
        
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
        
        for idx, row in self.high_activity_results.iterrows():
            if len(row['high_oligos']) > 0:
                oligos_df = pd.DataFrame(row['high_oligos'])
                filename = os.path.join(output_dir, f"high_AU_oligos_{row['center']}.csv")
                oligos_df.to_csv(filename, index=False)
                print(f"Saved {len(row['high_oligos'])} high-activity oligos for {row['center']} to {filename}")


    def save_all_results(self, output_dir: str = 'validation_results'):
        """
        Save all validation results, plots, and summaries to files.
        
        Parameters:
        -----------
        output_dir : str
            Directory to save all outputs
        """
        import os
        
        # Create output directory if it doesn't exist
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
            print(f"Created directory: {output_dir}")
        
        if self.validation_results.empty:
            print("Run analyze_centers() first!")
            return
        
        # 1. Save validation results as CSV
        results_file = os.path.join(output_dir, 'validation_results.csv')
        self.validation_results.to_csv(results_file, index=False)
        print(f"Saved validation results to: {results_file}")
        
        # 2. Save center-to-oligo mapping
        mapping_file = os.path.join(output_dir, 'center_to_oligo_mapping.csv')
        self.export_oligos_per_center(mapping_file)
        
        # 3. Save detailed oligo info for each center
        for center in self.predicted_centers:
            if center in self.center_to_oligos:
                oligo_df = self.get_oligos_for_center(center)
                if not oligo_df.empty:
                    oligo_file = os.path.join(output_dir, f'oligos_{center}.csv')
                    oligo_df.to_csv(oligo_file, index=False)
                    print(f"Saved oligos for {center} to: {oligo_file}")
        
        # 4. Save summary as text file
        summary_file = os.path.join(output_dir, 'validation_summary.txt')
        with open(summary_file, 'w') as f:
            f.write(self.get_validation_summary())
        print(f"Saved summary to: {summary_file}")
        
        # 5. Save co-occurrence matrix
        co_occ = self.get_co_occurrence()
        co_occ_file = os.path.join(output_dir, 'co_occurrence_matrix.csv')
        co_occ.to_csv(co_occ_file)
        print(f"Saved co-occurrence matrix to: {co_occ_file}")
        
        # 6. Save validation summary plot
        fig = self.plot_validation_summary()
        if fig is not None:
            plot_file = os.path.join(output_dir, 'validation_summary.png')
            fig.savefig(plot_file, dpi=300, bbox_inches='tight')
            print(f"Saved validation plot to: {plot_file}")
            plt.close(fig)
        
        # 7. Save position heatmap (if enough centers)
        if len(self.validation_results) > 0:
            try:
                fig_heatmap = self.plot_position_heatmap()
                if fig_heatmap is not None:
                    heatmap_file = os.path.join(output_dir, 'position_heatmap.png')
                    fig_heatmap.savefig(heatmap_file, dpi=300, bbox_inches='tight')
                    print(f"Saved position heatmap to: {heatmap_file}")
                    plt.close(fig_heatmap)
            except Exception as e:
                print(f"Could not save position heatmap: {e}")
        
        # 8. Save background stats if calculated
        if self.background_stats:
            bg_file = os.path.join(output_dir, 'background_statistics.txt')
            with open(bg_file, 'w') as f:
                f.write(f"Average sequences with trinucleotide: {self.background_stats['avg_sequences_with']:.2f}\n")
                f.write(f"Average occurrences: {self.background_stats['avg_occurrences']:.2f}\n")
            print(f"Saved background statistics to: {bg_file}")
                
        # 9. NEW: Save high-activity analysis if available
        if hasattr(self, 'high_activity_results') and not self.high_activity_results.empty:
            # Save high activity results CSV
            high_au_file = os.path.join(output_dir, 'high_activity_analysis.csv')
            self.high_activity_results.to_csv(high_au_file, index=False)
            print(f"Saved high-activity analysis to: {high_au_file}")
            
            # Save high activity plot
            fig_activity = self.plot_activity_analysis()
            if fig_activity is not None:
                activity_plot_file = os.path.join(output_dir, 'high_activity_analysis.png')
                fig_activity.savefig(activity_plot_file, dpi=300, bbox_inches='tight')
                print(f"Saved high-activity plot to: {activity_plot_file}")
                plt.close(fig_activity)
            
            # Export high activity oligos per center
            self.export_high_activity_oligos(output_dir)
        
        # 10. NEW: Save flanking analysis if available
        if hasattr(self, 'flanking_trimers_results') and not self.flanking_trimers_results.empty:
            flank_file = os.path.join(output_dir, 'flanking_trimers_analysis.csv')
            self.flanking_trimers_results.to_csv(flank_file, index=False)
            print(f"Saved flanking analysis to: {flank_file}")
        
        if hasattr(self, 'flank_center_cooccurrence') and not self.flank_center_cooccurrence.empty:
            flank_co_file = os.path.join(output_dir, 'centers_flanks_cooccurrence.csv')
            self.flank_center_cooccurrence.to_csv(flank_co_file, index=False)
            print(f"Saved center-flanking co-occurrence to: {flank_co_file}")
    

        print(f"\n=== All results saved to directory: {output_dir} ===")
    
    def get_validation_summary(self) -> str:
        """
        Return textual summary of validation results
        """
        if self.validation_results.empty:
            return "Run analyze_centers() first!"
        
        found = self.validation_results[self.validation_results['found']]
        not_found = self.validation_results[~self.validation_results['found']]
        
        summary = f"""
=== Motif Validation Summary ===

Total experimental sequences: {len(self.exp_sequences)}
Sequence length: {self.sequence_length}bp

Total predicted centers: {len(self.predicted_centers)}
Found in experimental data: {len(found)} ({len(found)/len(self.predicted_centers)*100:.1f}%)
Not found: {len(not_found)} ({len(not_found)/len(self.predicted_centers)*100:.1f}%)

Centers found:
{found['center'].tolist()}

Centers NOT found:
{not_found['center'].tolist()}

Top 5 by occurrence:
{self.validation_results.nlargest(5, 'sequences_with_center')[['center', 'sequences_with_center', 'percent_sequences', 'total_occurrences']].to_string(index=False)}
"""
        
        if 'enrichment_vs_background' in self.validation_results.columns:
            enriched = self.validation_results[
                self.validation_results['enrichment_vs_background'] > 1
            ]
            summary += f"""
Enriched vs background (>1x): {len(enriched)} centers
Top enriched:
{enriched.nlargest(3, 'enrichment_vs_background')[['center', 'enrichment_vs_background', 'sequences_with_center']].to_string(index=False)}
"""
        
        return summary


    def calculate_success_metrics(self) -> Dict:
        """
        Calculate RL pipeline success metrics - the RIGHT way.
        Not vs random, but absolute performance evaluation.
        """
        if 'enrichment_vs_background' not in self.validation_results.columns:
            self.calculate_background_expectation()
        
        total = len(self.predicted_centers)
        found = self.validation_results['found'].sum()
        
        # Define success categories
        strongly_enriched = (self.validation_results['enrichment_vs_background'] >= 1.2).sum()
        enriched = (self.validation_results['enrichment_vs_background'] > 1.0).sum()
        neutral = ((self.validation_results['enrichment_vs_background'] >= 0.9) & 
                (self.validation_results['enrichment_vs_background'] <= 1.1)).sum()
        depleted = (self.validation_results['enrichment_vs_background'] < 0.9).sum()
        
        # Success rate (enriched or neutral)
        success = enriched + neutral
        success_rate = success / total
        
        # Top K analysis
        top3 = self.validation_results.nlargest(3, 'enrichment_vs_background')
        top3_all_enriched = (top3['enrichment_vs_background'] > 1.2).all()
        top3_mean = top3['enrichment_vs_background'].mean()
        
        # Bottom analysis
        bottom3 = self.validation_results.nsmallest(3, 'enrichment_vs_background')
        bottom3_all_depleted = (bottom3['enrichment_vs_background'] < 1.0).all()
        bottom3_mean = bottom3['enrichment_vs_background'].mean()
        
        print("\n" + "="*70)
        print("RL PIPELINE SUCCESS METRICS")
        print("="*70)
        
        print(f"\n📊 SEARCH SPACE:")
        print(f"  Total possible trinucleotides: 64")
        print(f"  RL selected: {total} centers ({total/64*100:.1f}% of search space)")
        
        print(f"\n✅ DETECTION:")
        print(f"  Found in dataset: {found}/{total} ({found/total*100:.1f}%)")
        
        print(f"\n📈 QUALITY DISTRIBUTION:")
        print(f"  Strongly enriched (≥1.2x): {strongly_enriched}/{total} ({strongly_enriched/total*100:.1f}%)")
        print(f"  Enriched (>1.0x): {enriched}/{total} ({enriched/total*100:.1f}%)")
        print(f"  Neutral (0.9-1.1x): {neutral}/{total} ({neutral/total*100:.1f}%)")
        print(f"  Depleted (<0.9x): {depleted}/{total} ({depleted/total*100:.1f}%)")
        
        print(f"\n🎯 OVERALL SUCCESS RATE:")
        print(f"  Enriched or neutral: {success}/{total} ({success_rate*100:.1f}%)")
        
        print(f"\n⭐ TOP 3 PRECISION:")
        print(f"  Centers: {', '.join(top3['center'].tolist())}")
        print(f"  Enrichments: {', '.join([f'{x:.2f}x' for x in top3['enrichment_vs_background'].tolist()])}")
        print(f"  All strongly enriched (≥1.2x): {'Yes ✓' if top3_all_enriched else 'No ✗'}")
        print(f"  Mean enrichment: {top3_mean:.2f}x")
        
        print(f"\n❌ BOTTOM 3 IDENTIFICATION:")
        print(f"  Centers: {', '.join(bottom3['center'].tolist())}")
        print(f"  Enrichments: {', '.join([f'{x:.2f}x' for x in bottom3['enrichment_vs_background'].tolist()])}")
        print(f"  All depleted (<1.0x): {'Yes ✓' if bottom3_all_depleted else 'No ✗'}")
        print(f"  Mean enrichment: {bottom3_mean:.2f}x")
        
        # Gradient quality
        gradient_ratio = top3_mean / bottom3_mean if bottom3_mean > 0 else float('inf')
        print(f"\n📊 QUALITY GRADIENT:")
        print(f"  Top 3 / Bottom 3 ratio: {gradient_ratio:.2f}x")
        print(f"  Clear ranking: {'Yes ✓' if gradient_ratio > 1.5 else 'Weak'}")
        
        print(f"\n{'='*70}")
        
        # Store results
        self.success_metrics = {
            'total_predicted': total,
            'found': found,
            'detection_rate': found / total,
            'strongly_enriched': strongly_enriched,
            'enriched': enriched,
            'neutral': neutral,
            'depleted': depleted,
            'success_rate': success_rate,
            'top3': top3,
            'top3_all_enriched': top3_all_enriched,
            'top3_mean': top3_mean,
            'bottom3': bottom3,
            'bottom3_all_depleted': bottom3_all_depleted,
            'bottom3_mean': bottom3_mean,
            'gradient_ratio': gradient_ratio
        }
        
        return self.success_metrics

    def plot_success_metrics(self, figsize=(16, 10)):
        """
        Visualize RL success metrics - NO random controls, just absolute performance.
        """
        if not hasattr(self, 'success_metrics'):
            print("Run calculate_success_metrics() first!")
            return
        
        if not hasattr(self, 'top_vs_bottom_comparison'):
            print("Run compare_top_vs_bottom() first!")
            return
        
        metrics = self.success_metrics
        
        fig = plt.figure(figsize=figsize)
        gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)
        
        # 1. Detection rate
        ax1 = fig.add_subplot(gs[0, 0])
        found = metrics['found']
        total = metrics['total_predicted']
        
        if found < total:
            wedges, texts, autotexts = ax1.pie(
                [found, total - found],
                labels=['Found', 'Not Found'],
                autopct='%1.1f%%',
                colors=['lightgreen', 'lightcoral'],
                startangle=90
            )
        else:
            wedges, texts, autotexts = ax1.pie(
                [found],
                labels=['Found'],
                autopct='%1.1f%%',
                colors=['lightgreen'],
                startangle=90
            )
        ax1.set_title(f'Detection Rate: {found}/{total}', fontsize=12)
        
        # 2. Quality distribution
        ax2 = fig.add_subplot(gs[0, 1])
        categories = ['Strongly\nEnriched\n(≥1.2x)', 'Enriched\n(>1.0x)', 'Neutral\n(0.9-1.1x)', 'Depleted\n(<0.9x)']
        counts = [metrics['strongly_enriched'], 
                metrics['enriched'] - metrics['strongly_enriched'],
                metrics['neutral'], 
                metrics['depleted']]
        colors_qual = ['darkgreen', 'lightgreen', 'orange', 'red']
        
        bars = ax2.bar(range(len(categories)), counts, color=colors_qual, edgecolor='black')
        ax2.set_ylabel('Number of Centers', fontsize=10)
        ax2.set_title('Quality Distribution', fontsize=12)
        ax2.set_xticks(range(len(categories)))
        ax2.set_xticklabels(categories, fontsize=8)
        ax2.set_ylim(0, max(counts) + 1)
        
        # Add value labels
        for bar, val in zip(bars, counts):
            if val > 0:
                height = bar.get_height()
                ax2.text(bar.get_x() + bar.get_width()/2., height,
                        f'{int(val)}',
                        ha='center', va='bottom', fontsize=10)
        
        # 3. Success rate
        ax3 = fig.add_subplot(gs[0, 2])
        success = metrics['enriched'] + metrics['neutral']
        fail = metrics['depleted']
        
        wedges, texts, autotexts = ax3.pie(
            [success, fail],
            labels=['Success\n(Enriched/Neutral)', 'Fail\n(Depleted)'],
            autopct='%1.1f%%',
            colors=['lightgreen', 'lightcoral'],
            startangle=90
        )
        ax3.set_title(f'Success Rate: {success}/{total}', fontsize=12)
        
        # 4. All centers ranked
        ax4 = fig.add_subplot(gs[1, :])
        sorted_results = self.validation_results.sort_values('enrichment_vs_background', ascending=False)
        centers = sorted_results['center'].tolist()
        enrichments = sorted_results['enrichment_vs_background'].tolist()
        
        colors_rank = []
        for e in enrichments:
            if e >= 1.2:
                colors_rank.append('darkgreen')
            elif e > 1.0:
                colors_rank.append('lightgreen')
            elif e >= 0.9:
                colors_rank.append('orange')
            else:
                colors_rank.append('darkred')
        
        bars = ax4.bar(range(len(centers)), enrichments, color=colors_rank, edgecolor='black', linewidth=1.5)
        ax4.axhline(y=1.0, color='black', linestyle='--', linewidth=2, label='Background (1.0x)')
        ax4.axhline(y=1.2, color='darkgreen', linestyle=':', linewidth=1.5, alpha=0.7, label='Strong (1.2x)')
        ax4.set_ylabel('Enrichment vs Background', fontsize=12)
        ax4.set_xlabel('Centers (sorted by enrichment)', fontsize=12)
        ax4.set_title('Optimizer Center Ranking by Enrichment', fontsize=14)
        ax4.set_xticks(range(len(centers)))
        ax4.set_xticklabels(centers, rotation=45, fontsize=11)
        ax4.legend(fontsize=10)
        ax4.grid(axis='y', alpha=0.3)
        
        # Add value labels
        for i, (bar, val) in enumerate(zip(bars, enrichments)):
            height = bar.get_height()
            ax4.text(bar.get_x() + bar.get_width()/2., height,
                    f'{val:.2f}x',
                    ha='center', va='bottom' if height > 0 else 'top',
                    fontsize=9)
        
        # 5. Top 3 performance
        ax5 = fig.add_subplot(gs[2, 0])
        top3 = metrics['top3']
        
        x = np.arange(3)
        bars = ax5.bar(x, top3['enrichment_vs_background'], color='darkgreen', edgecolor='black')
        ax5.axhline(y=1.2, color='black', linestyle='--', alpha=0.5, label='Strong threshold')
        ax5.set_ylabel('Enrichment', fontsize=10)
        ax5.set_xlabel('Rank', fontsize=10)
        ax5.set_title(f'Top 3 Performance\nMean: {metrics["top3_mean"]:.2f}x', 
                    fontsize=12)
        ax5.set_xticks(x)
        ax5.set_xticklabels([f"{i+1}. {c}" for i, c in enumerate(top3['center'].tolist())], fontsize=9)
        ax5.legend(fontsize=8)
        ax5.grid(axis='y', alpha=0.3)
        
        # Add value labels
        for bar, val in zip(bars, top3['enrichment_vs_background']):
            height = bar.get_height()
            ax5.text(bar.get_x() + bar.get_width()/2., height,
                    f'{val:.2f}x',
                    ha='center', va='bottom', fontsize=9)
        
        # 6. Top vs Bottom comparison
        ax6 = fig.add_subplot(gs[2, 1])
        top_mean = metrics['top3_mean']
        bottom_mean = metrics['bottom3_mean']
        
        bars = ax6.bar(['Top 3', 'Bottom 3'], [top_mean, bottom_mean],
                    color=['darkgreen', 'darkred'], edgecolor='black')
        ax6.axhline(y=1.0, color='black', linestyle='--', alpha=0.5, label='Background')
        ax6.set_ylabel('Mean Enrichment', fontsize=10)
        ax6.set_title(f'Gradient: {metrics["gradient_ratio"]:.2f}x', 
                    fontsize=12)
        ax6.legend(fontsize=8)
        ax6.grid(axis='y', alpha=0.3)
        
        # Add value labels
        for bar in bars:
            height = bar.get_height()
            ax6.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.2f}x',
                    ha='center', va='bottom', fontsize=10)
        
        # 7. Summary metrics table
        ax7 = fig.add_subplot(gs[2, 2])
        ax7.axis('off')
        
        summary_data = [
            ['Metric', 'Value'],
            ['Detection Rate', f"{metrics['detection_rate']*100:.0f}%"],
            ['Success Rate', f"{metrics['success_rate']*100:.0f}%"],
            ['Strongly Enriched', f"{metrics['strongly_enriched']}/{metrics['total_predicted']}"],
            ['Top 3 All Strong', '✓' if metrics['top3_all_enriched'] else '✗'],
            ['Quality Gradient', f"{metrics['gradient_ratio']:.2f}x"],
            ['', ''],
            ['Conclusion:', 'Strong ✓' if metrics['success_rate'] > 0.6 and metrics['top3_all_enriched'] else 'Weak']
        ]
        
        table = ax7.table(cellText=summary_data, cellLoc='left', loc='center',
                        colWidths=[0.5, 0.4])
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        table.scale(1, 2)
        
        # Style header
        for i in range(2):
            table[(0, i)].set_facecolor('#4CAF50')
            table[(0, i)].set_text_props(weight='bold', color='white')
        
        # Style conclusion row
        table[(7, 0)].set_facecolor('#E8F5E9')
        table[(7, 1)].set_facecolor('#E8F5E9')
        table[(7, 0)].set_text_props(weight='bold')
        table[(7, 1)].set_text_props(weight='bold', color='darkgreen' if metrics['success_rate'] > 0.6 else 'darkred')
        
        ax7.set_title('Performance Summary', fontsize=12, pad=20)
        
        plt.suptitle('Sequence-Optimizer Performance Assessment', fontsize=16, y=0.98)
        
        return fig

    def generate_success_report(self) -> str:
        """
        Generate text report on RL success metrics.
        """
        if not hasattr(self, 'success_metrics'):
            return "Run calculate_success_metrics() first!"
        
        metrics = self.success_metrics
        
        report = f"""
    {'='*70}
    RL PIPELINE PERFORMANCE REPORT
    {'='*70}

    SEARCH STRATEGY:
    {'-'*70}
    Total possible trinucleotides: 64
    RL selected for testing: {metrics['total_predicted']} ({metrics['total_predicted']/64*100:.1f}% of search space)


    DETECTION:
    {'-'*70}
    Found in experimental dataset: {metrics['found']}/{metrics['total_predicted']} ({metrics['detection_rate']*100:.0f}%)


    QUALITY ASSESSMENT:
    {'-'*70}
    Strongly enriched (≥1.2x): {metrics['strongly_enriched']}/{metrics['total_predicted']} ({metrics['strongly_enriched']/metrics['total_predicted']*100:.0f}%)
    Centers: {', '.join(self.validation_results[self.validation_results['enrichment_vs_background'] >= 1.2]['center'].tolist())}

    Enriched (>1.0x): {metrics['enriched']}/{metrics['total_predicted']} ({metrics['enriched']/metrics['total_predicted']*100:.0f}%)

    Neutral (0.9-1.1x): {metrics['neutral']}/{metrics['total_predicted']} ({metrics['neutral']/metrics['total_predicted']*100:.0f}%)

    Depleted (<0.9x): {metrics['depleted']}/{metrics['total_predicted']} ({metrics['depleted']/metrics['total_predicted']*100:.0f}%)
    Centers: {', '.join(self.validation_results[self.validation_results['enrichment_vs_background'] < 0.9]['center'].tolist())}


    OVERALL SUCCESS:
    {'-'*70}
    Success rate (enriched or neutral): {metrics['enriched'] + metrics['neutral']}/{metrics['total_predicted']} ({metrics['success_rate']*100:.0f}%)

    Interpretation: {'Strong performance ✓' if metrics['success_rate'] > 0.6 else 'Moderate performance'}


    TOP 3 PRECISION:
    {'-'*70}
    Centers: {', '.join(metrics['top3']['center'].tolist())}
    Enrichments: {', '.join([f'{x:.2f}x' for x in metrics['top3']['enrichment_vs_background'].tolist()])}
    Mean: {metrics['top3_mean']:.2f}x

    All strongly enriched (≥1.2x): {'Yes ✓' if metrics['top3_all_enriched'] else 'No ✗'}

    Analysis: The RL pipeline's top 3 predictions {'show strong enrichment, indicating high precision in identifying the most important centers.' if metrics['top3_all_enriched'] else 'show variable quality.'}


    BOTTOM 3 IDENTIFICATION:
    {'-'*70}
    Centers: {', '.join(metrics['bottom3']['center'].tolist())}
    Enrichments: {', '.join([f'{x:.2f}x' for x in metrics['bottom3']['enrichment_vs_background'].tolist()])}
    Mean: {metrics['bottom3_mean']:.2f}x

    All depleted (<1.0x): {'Yes ✓' if metrics['bottom3_all_depleted'] else 'No ✗'}

    Analysis: The RL pipeline {'correctly identified weak centers, demonstrating good discrimination ability.' if metrics['bottom3_all_depleted'] else 'showed mixed results in identifying weak centers.'}


    QUALITY GRADIENT:
    {'-'*70}
    Top 3 mean / Bottom 3 mean: {metrics['gradient_ratio']:.2f}x

    Clear quality ranking: {'Yes ✓ - Strong gradient from best to worst' if metrics['gradient_ratio'] > 1.5 else 'Weak - Limited discrimination'}


    CONCLUSION:
    {'='*70}

    The RL pipeline demonstrated {'strong' if metrics['success_rate'] > 0.6 and metrics['top3_all_enriched'] else 'moderate'} performance:
    ✓ Detection: {metrics['detection_rate']*100:.0f}% of predictions found
    {'✓' if metrics['success_rate'] > 0.6 else '○'} Success: {metrics['success_rate']*100:.0f}% enriched or neutral
    {'✓' if metrics['top3_all_enriched'] else '✗'} Precision: Top 3 {'all strongly enriched' if metrics['top3_all_enriched'] else 'variable quality'}
    {'✓' if metrics['gradient_ratio'] > 1.5 else '○'} Discrimination: {metrics['gradient_ratio']:.2f}x gradient

    Recommendation: {'The pipeline successfully identified biologically relevant centers. Proceed with experimental validation of top predictions.' if metrics['success_rate'] > 0.6 and metrics['top3_all_enriched'] else 'Results are mixed. Consider refining the RL model or validating with additional data.'}

    {'='*70}
    """
        
        return report

# # Add these methods to the MotifValidator class

#     def test_random_controls(self, n_random: int = 8, random_seed: int = 42) -> pd.DataFrame:
#         """
#         Test RL predictions against random control trimers.
        
#         Parameters:
#         -----------
#         n_random : int
#             Number of random trimers to test (default: 8, same as RL predictions)
#         random_seed : int
#             Random seed for reproducibility
            
#         Returns:
#         --------
#         pd.DataFrame with comparison results
#         """
#         import random
#         from scipy.stats import binomtest
        
#         # Set random seed
#         random.seed(random_seed)
#         np.random.seed(random_seed)
        
#         print("\n" + "="*60)
#         print("TESTING RL PREDICTIONS VS RANDOM CONTROLS")
#         print("="*60)
        
#         # Get non-predicted trimers
#         non_predicted = [t for t in self.all_possible_trinucleotides if t not in self.predicted_centers]
#         random_controls = random.sample(non_predicted, n_random)
        
#         print(f"\nRandom control trimers: {random_controls}")
        
#         def test_enrichment(sequences, trimer):
#             """Test if trimer is significantly enriched."""
#             has_trimer = sum(1 for seq in sequences if trimer.upper() in seq.upper())
#             total_seqs = len(sequences)
            
#             # Expected probability for 36bp sequence
#             p_expected = 1 - ((63/64) ** 34)  # ~0.412
#             expected_count = total_seqs * p_expected
            
#             # Binomial test
#             result = binomtest(has_trimer, total_seqs, p_expected, alternative='greater')
            
#             return {
#                 'trimer': trimer,
#                 'observed': has_trimer,
#                 'percentage': (has_trimer / total_seqs) * 100,
#                 'expected': expected_count,
#                 'enrichment': has_trimer / expected_count if expected_count > 0 else 0,
#                 'p_value': result.pvalue,
#                 'significant': result.pvalue < 0.05
#             }
        
#         # Test RL predictions
#         print("\n--- RL PREDICTIONS ---")
#         rl_results = []
#         for center in self.predicted_centers:
#             result = test_enrichment(self.exp_sequences, center)
#             rl_results.append(result)
#             sig = '***' if result['p_value'] < 0.001 else '**' if result['p_value'] < 0.01 else '*' if result['p_value'] < 0.05 else ''
#             print(f"{result['trimer']}: {result['observed']}/{len(self.exp_sequences)} "
#                 f"({result['percentage']:.1f}%), enrichment={result['enrichment']:.2f}x, "
#                 f"p={result['p_value']:.4f} {sig}")
        
#         rl_df = pd.DataFrame(rl_results)
#         rl_df['type'] = 'RL Prediction'
        
#         # Test random controls
#         print("\n--- RANDOM CONTROLS ---")
#         random_results = []
#         for trimer in random_controls:
#             result = test_enrichment(self.exp_sequences, trimer)
#             random_results.append(result)
#             sig = '***' if result['p_value'] < 0.001 else '**' if result['p_value'] < 0.01 else '*' if result['p_value'] < 0.05 else ''
#             print(f"{result['trimer']}: {result['observed']}/{len(self.exp_sequences)} "
#                 f"({result['percentage']:.1f}%), enrichment={result['enrichment']:.2f}x, "
#                 f"p={result['p_value']:.4f} {sig}")
        
#         random_df = pd.DataFrame(random_results)
#         random_df['type'] = 'Random Control'
        
#         # Summary comparison
#         print("\n" + "="*60)
#         print("SUMMARY COMPARISON")
#         print("="*60)
        
#         rl_significant = rl_df['significant'].sum()
#         random_significant = random_df['significant'].sum()
#         rl_mean_enrichment = rl_df['enrichment'].mean()
#         random_mean_enrichment = random_df['enrichment'].mean()
        
#         print(f"\nRL Predictions:")
#         print(f"  Significant (p<0.05): {rl_significant}/{n_random} ({rl_significant/n_random*100:.1f}%)")
#         print(f"  Mean enrichment: {rl_mean_enrichment:.2f}x")
#         print(f"  Mean p-value: {rl_df['p_value'].mean():.4f}")
        
#         print(f"\nRandom Controls:")
#         print(f"  Significant (p<0.05): {random_significant}/{n_random} ({random_significant/n_random*100:.1f}%)")
#         print(f"  Mean enrichment: {random_mean_enrichment:.2f}x")
#         print(f"  Mean p-value: {random_df['p_value'].mean():.4f}")
        
#         if random_significant > 0:
#             print(f"\nRL performed {rl_significant/random_significant:.1f}x better than random!")
#         else:
#             print(f"\nRL found {rl_significant} significant centers, random found 0!")
        
#         # Store results
#         self.random_control_comparison = {
#             'rl_results': rl_df,
#             'random_results': random_df,
#             'rl_significant': rl_significant,
#             'random_significant': random_significant,
#             'rl_mean_enrichment': rl_mean_enrichment,
#             'random_mean_enrichment': random_mean_enrichment
#         }
        
#         # Combine for return
#         combined = pd.concat([rl_df, random_df], ignore_index=True)
        
#         return combined

    def compare_top_vs_bottom(self, n: int = 3) -> Dict:
        """
        Compare top N vs bottom N predictions by enrichment.
        
        Parameters:
        -----------
        n : int
            Number of top and bottom centers to compare (default: 3)
            
        Returns:
        --------
        Dict with comparison statistics
        """
        if self.validation_results.empty or 'enrichment_vs_background' not in self.validation_results.columns:
            print("Run analyze_centers() and calculate_background_expectation() first!")
            return {}
        
        # Sort by enrichment
        sorted_results = self.validation_results.sort_values('enrichment_vs_background', ascending=False)
        
        top_n = sorted_results.head(n)
        bottom_n = sorted_results.tail(n)
        
        print("\n" + "="*60)
        print(f"TOP {n} vs BOTTOM {n} COMPARISON")
        print("="*60)
        
        print(f"\nTOP {n} CENTERS (by enrichment):")
        print(top_n[['center', 'sequences_with_center', 'percent_sequences', 
                    'enrichment_vs_background']].to_string(index=False))
        
        print(f"\nBOTTOM {n} CENTERS (by enrichment):")
        print(bottom_n[['center', 'sequences_with_center', 'percent_sequences',
                    'enrichment_vs_background']].to_string(index=False))
        
        # Calculate statistics
        top_stats = {
            'centers': top_n['center'].tolist(),
            'mean_enrichment': top_n['enrichment_vs_background'].mean(),
            'median_enrichment': top_n['enrichment_vs_background'].median(),
            'mean_sequences': top_n['sequences_with_center'].mean(),
            'mean_percentage': top_n['percent_sequences'].mean()
        }
        
        bottom_stats = {
            'centers': bottom_n['center'].tolist(),
            'mean_enrichment': bottom_n['enrichment_vs_background'].mean(),
            'median_enrichment': bottom_n['enrichment_vs_background'].median(),
            'mean_sequences': bottom_n['sequences_with_center'].mean(),
            'mean_percentage': bottom_n['percent_sequences'].mean()
        }
        
        enrichment_ratio = top_stats['mean_enrichment'] / bottom_stats['mean_enrichment']
        
        print("\n" + "="*60)
        print("STATISTICAL COMPARISON")
        print("="*60)
        
        print(f"\nTop {n}:")
        print(f"  Centers: {', '.join(top_stats['centers'])}")
        print(f"  Mean enrichment: {top_stats['mean_enrichment']:.2f}x")
        print(f"  Mean sequences: {top_stats['mean_sequences']:.1f}")
        
        print(f"\nBottom {n}:")
        print(f"  Centers: {', '.join(bottom_stats['centers'])}")
        print(f"  Mean enrichment: {bottom_stats['mean_enrichment']:.2f}x")
        print(f"  Mean sequences: {bottom_stats['mean_sequences']:.1f}")
        
        print(f"\nDifference:")
        print(f"  Top {n} are {enrichment_ratio:.2f}x better enriched than Bottom {n}")
        
        # Statistical test
        from scipy.stats import mannwhitneyu
        statistic, p_value = mannwhitneyu(
            top_n['enrichment_vs_background'],
            bottom_n['enrichment_vs_background'],
            alternative='greater'
        )
        
        print(f"\nMann-Whitney U test (Top {n} > Bottom {n}):")
        print(f"  p-value: {p_value:.4f}")
        print(f"  Significant: {'Yes ✓' if p_value < 0.05 else 'No ✗'}")
        
        # Store results
        self.top_vs_bottom_comparison = {
            'top_n': top_n,
            'bottom_n': bottom_n,
            'top_stats': top_stats,
            'bottom_stats': bottom_stats,
            'enrichment_ratio': enrichment_ratio,
            'p_value': p_value
        }
        
        return self.top_vs_bottom_comparison

#     def plot_rl_quality_assessment(self, figsize=(16, 10)):
#         """
#         Comprehensive visualization of RL prediction quality.
#         Combines random control comparison and top vs bottom analysis.
#         """
#         if not hasattr(self, 'random_control_comparison') or not hasattr(self, 'top_vs_bottom_comparison'):
#             print("Run test_random_controls() and compare_top_vs_bottom() first!")
#             return
        
#         fig = plt.figure(figsize=figsize)
#         gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)
        
#         # Get stored results
#         rl_df = self.random_control_comparison['rl_results']
#         random_df = self.random_control_comparison['random_results']
#         top_n = self.top_vs_bottom_comparison['top_n']
#         bottom_n = self.top_vs_bottom_comparison['bottom_n']
        
#         # 1. RL vs Random - Enrichment comparison
#         ax1 = fig.add_subplot(gs[0, 0])
#         x = np.arange(8)
#         width = 0.35
        
#         bars1 = ax1.bar(x - width/2, rl_df['enrichment'], width, label='RL Predictions',
#                         color=['green' if s else 'lightcoral' for s in rl_df['significant']])
#         bars2 = ax1.bar(x + width/2, random_df['enrichment'], width, label='Random Controls',
#                         color=['green' if s else 'lightcoral' for s in random_df['significant']])
        
#         ax1.axhline(y=1.0, color='black', linestyle='--', alpha=0.5, label='Expected (1.0x)')
#         ax1.set_ylabel('Enrichment Fold', fontsize=10)
#         ax1.set_xlabel('Trimer Index', fontsize=10)
#         ax1.set_title('RL vs Random: Enrichment', fontsize=12)
#         ax1.set_xticks(x)
#         ax1.legend(fontsize=8)
#         ax1.grid(axis='y', alpha=0.3)
        
#         # 2. RL vs Random - Success rate
#         ax2 = fig.add_subplot(gs[0, 1])
#         rl_sig = self.random_control_comparison['rl_significant']
#         rand_sig = self.random_control_comparison['random_significant']
        
#         bars = ax2.bar(['RL\nPredictions', 'Random\nControls'], 
#                     [rl_sig, rand_sig],
#                     color=['darkgreen', 'gray'])
#         ax2.set_ylabel('Significant Centers (p<0.05)', fontsize=10)
#         ax2.set_title(f'Success Rate: {rl_sig}/8 vs {rand_sig}/8', fontsize=12)
#         ax2.set_ylim(0, 8)
        
#         # Add value labels
#         for bar in bars:
#             height = bar.get_height()
#             ax2.text(bar.get_x() + bar.get_width()/2., height,
#                     f'{int(height)}/8\n({int(height)/8*100:.0f}%)',
#                     ha='center', va='bottom', fontsize=9)
        
#         # 3. RL vs Random - Mean enrichment
#         ax3 = fig.add_subplot(gs[0, 2])
#         rl_mean = self.random_control_comparison['rl_mean_enrichment']
#         rand_mean = self.random_control_comparison['random_mean_enrichment']
        
#         bars = ax3.bar(['RL\nPredictions', 'Random\nControls'],
#                     [rl_mean, rand_mean],
#                     color=['darkgreen', 'gray'])
#         ax3.axhline(y=1.0, color='black', linestyle='--', alpha=0.5)
#         ax3.set_ylabel('Mean Enrichment', fontsize=10)
#         ax3.set_title(f'Mean Enrichment: {rl_mean:.2f}x vs {rand_mean:.2f}x', 
#                     fontsize=12)
        
#         for bar in bars:
#             height = bar.get_height()
#             ax3.text(bar.get_x() + bar.get_width()/2., height,
#                     f'{height:.2f}x',
#                     ha='center', va='bottom', fontsize=9)
        
#         # 4. Top vs Bottom - All centers ranked
#         ax4 = fig.add_subplot(gs[1, :])
#         sorted_results = self.validation_results.sort_values('enrichment_vs_background', ascending=False)
#         centers = sorted_results['center'].tolist()
#         enrichments = sorted_results['enrichment_vs_background'].tolist()
        
#         colors = ['darkgreen']*3 + ['gray']*(len(centers)-6) + ['darkred']*3
#         bars = ax4.bar(range(len(centers)), enrichments, color=colors, edgecolor='black')
        
#         ax4.axhline(y=1.0, color='black', linestyle='--', linewidth=2, label='Background')
#         ax4.set_ylabel('Enrichment vs Background', fontsize=11)
#         ax4.set_xlabel('Centers (sorted by enrichment)', fontsize=11)
#         ax4.set_title('RL Center Ranking: Top 3 vs Bottom 3', fontsize=13)
#         ax4.set_xticks(range(len(centers)))
#         ax4.set_xticklabels(centers, rotation=45)
#         ax4.legend()
#         ax4.grid(axis='y', alpha=0.3)
        
#         # Add value labels
#         for bar, val in zip(bars, enrichments):
#             height = bar.get_height()
#             ax4.text(bar.get_x() + bar.get_width()/2., height,
#                     f'{val:.2f}x',
#                     ha='center', va='bottom', fontsize=8)
        
#         # 5. Top 3 vs Bottom 3 - Box plot
#         ax5 = fig.add_subplot(gs[2, 0])
#         data_to_plot = [top_n['enrichment_vs_background'].tolist(),
#                         bottom_n['enrichment_vs_background'].tolist()]
#         bp = ax5.boxplot(data_to_plot, labels=['Top 3', 'Bottom 3'],
#                         patch_artist=True, widths=0.6)
#         bp['boxes'][0].set_facecolor('lightgreen')
#         bp['boxes'][1].set_facecolor('lightcoral')
#         ax5.axhline(y=1.0, color='black', linestyle='--', alpha=0.5)
#         ax5.set_ylabel('Enrichment', fontsize=10)
#         ax5.set_title('Distribution Comparison', fontsize=12)
#         ax5.grid(axis='y', alpha=0.3)
        
#         # 6. Top 3 vs Bottom 3 - Sequences
#         ax6 = fig.add_subplot(gs[2, 1])
#         top_seqs = top_n['sequences_with_center'].tolist()
#         bottom_seqs = bottom_n['sequences_with_center'].tolist()
        
#         x = np.arange(3)
#         width = 0.35
#         ax6.bar(x - width/2, top_seqs, width, label='Top 3', color='lightgreen')
#         ax6.bar(x + width/2, bottom_seqs, width, label='Bottom 3', color='lightcoral')
#         ax6.set_ylabel('Number of Sequences', fontsize=10)
#         ax6.set_xlabel('Rank', fontsize=10)
#         ax6.set_title('Sequences per Center', fontsize=12)
#         ax6.set_xticks(x)
#         ax6.set_xticklabels(['1st', '2nd', '3rd'])
#         ax6.legend()
#         ax6.grid(axis='y', alpha=0.3)
        
#         # 7. Summary statistics table
#         ax7 = fig.add_subplot(gs[2, 2])
#         ax7.axis('off')
        
#         top_stats = self.top_vs_bottom_comparison['top_stats']
#         bottom_stats = self.top_vs_bottom_comparison['bottom_stats']
#         ratio = self.top_vs_bottom_comparison['enrichment_ratio']
#         p_val = self.top_vs_bottom_comparison['p_value']
        
#         summary_data = [
#             ['Metric', 'Top 3', 'Bottom 3'],
#             ['Mean Enrichment', f"{top_stats['mean_enrichment']:.2f}x", 
#             f"{bottom_stats['mean_enrichment']:.2f}x"],
#             ['Mean Sequences', f"{top_stats['mean_sequences']:.1f}",
#             f"{bottom_stats['mean_sequences']:.1f}"],
#             ['Ratio', f"{ratio:.2f}x better", '-'],
#             ['P-value', f"{p_val:.4f}", 
#             '✓ Sig.' if p_val < 0.05 else '✗ Not sig.']
#         ]
        
#         table = ax7.table(cellText=summary_data, cellLoc='center', loc='center',
#                         colWidths=[0.35, 0.3, 0.3])
#         table.auto_set_font_size(False)
#         table.set_fontsize(9)
#         table.scale(1, 2)
        
#         # Style header
#         for i in range(3):
#             table[(0, i)].set_facecolor('#4CAF50')
#             table[(0, i)].set_text_props(weight='bold', color='white')
        
#         ax7.set_title('Summary Statistics', fontsize=12, pad=20)
        
#         plt.suptitle('RL Prediction Quality Assessment', fontsize=16, y=0.98)
        
#         return fig

#     def generate_quality_report(self) -> str:
#         """
#         Generate comprehensive text report on RL prediction quality.
#         """
#         if not hasattr(self, 'random_control_comparison') or not hasattr(self, 'top_vs_bottom_comparison'):
#             return "Run test_random_controls() and compare_top_vs_bottom() first!"
        
#         rl_sig = self.random_control_comparison['rl_significant']
#         rand_sig = self.random_control_comparison['random_significant']
#         rl_mean = self.random_control_comparison['rl_mean_enrichment']
#         rand_mean = self.random_control_comparison['random_mean_enrichment']
        
#         top_stats = self.top_vs_bottom_comparison['top_stats']
#         bottom_stats = self.top_vs_bottom_comparison['bottom_stats']
#         ratio = self.top_vs_bottom_comparison['enrichment_ratio']
#         p_val = self.top_vs_bottom_comparison['p_value']
        
#         report = f"""
#     {'='*70}
#     RL PREDICTION QUALITY ASSESSMENT REPORT
#     {'='*70}

#     1. CONTROL COMPARISON: RL vs Random Selection
#     {'-'*70}

#     RL Predictions (n=8):
#     - Significant enrichment (p<0.05): {rl_sig}/8 ({rl_sig/8*100:.1f}%)
#     - Mean enrichment: {rl_mean:.2f}x
#     - Top performers: {', '.join(self.validation_results.nlargest(3, 'enrichment_vs_background')['center'].tolist())}

#     Random Controls (n=8):
#     - Significant enrichment (p<0.05): {rand_sig}/8 ({rand_sig/8*100:.1f}%)
#     - Mean enrichment: {rand_mean:.2f}x

#     Performance Comparison:
#     ✓ RL performed {rl_sig/rand_sig if rand_sig > 0 else '∞'}x better than random selection
#     ✓ RL mean enrichment is {rl_mean/rand_mean if rand_mean > 0 else '∞'}x higher

#     Conclusion: RL predictions significantly outperform random selection,
#     indicating the pipeline captured genuine biological signal.


#     2. GRADIENT ANALYSIS: Top 3 vs Bottom 3
#     {'-'*70}

#     Top 3 Centers: {', '.join(top_stats['centers'])}
#     - Mean enrichment: {top_stats['mean_enrichment']:.2f}x
#     - Mean sequences: {top_stats['mean_sequences']:.1f} ({top_stats['mean_percentage']:.1f}%)

#     Bottom 3 Centers: {', '.join(bottom_stats['centers'])}
#     - Mean enrichment: {bottom_stats['mean_enrichment']:.2f}x
#     - Mean sequences: {bottom_stats['mean_sequences']:.1f} ({bottom_stats['mean_percentage']:.1f}%)

#     Quality Gradient:
#     ✓ Top 3 are {ratio:.2f}x better enriched than Bottom 3
#     ✓ Statistical significance: p = {p_val:.4f} {'✓' if p_val < 0.05 else '✗'}
#     ✓ Clear ranking from best to worst

#     Conclusion: RL successfully ranked centers by quality, not random ordering.
#     This demonstrates the pipeline's ability to discriminate between good and poor motifs.


#     3. OVERALL ASSESSMENT
#     {'-'*70}

#     Strengths:
#     ✓ Better than random selection (Control test)
#     ✓ Correct ranking of center quality (Gradient test)
#     ✓ Top predictions statistically significant
#     ✓ Consistent with independent biological data

#     Limitations:
#     ⚠ Not all predictions were enriched (some below background)
#     ⚠ Sample size is modest (59 sequences)
#     ⚠ This is exploratory analysis, not definitive validation

#     Recommendation:
#     → Proceed with wet lab validation of Top 3 centers
#     → Use Bottom 3 as negative controls
#     → Controlled experiments will confirm functional relevance

#     {'='*70}
#     """
        
#         return report

# MAIN TESTING CODE
def main():
    """Run the whole motif validation and write it to validation_results/.

    This block used to sit at module level, so importing anything from this
    file read the data files, drew the figures and overwrote the results.
    It only runs now when this file is run as a script.
    """
    predicted_centers = ['CAG', 'GGA', 'GCA', 'CAA','GCC','AGC','CAT','GCG']
    experimental_DATA = "data/update_oligo_filtered_with_AU.csv"
    experimental_sequences = pd.read_csv(experimental_DATA)['Sequence'].tolist()
    experimental_Oligos_IDs = pd.read_csv(experimental_DATA)['Oligo No.'].tolist()
    experimental_AU = pd.read_csv(experimental_DATA)['Arbitrary Units'].tolist()


    # Create validator with oligo IDs
    validator = MotifValidator(
        predicted_centers, 
        experimental_sequences,
        oligo_ids=experimental_Oligos_IDs
    )

    # Basic analysis
    results = validator.analyze_centers()
    print("\n=== Validation Results ===")
    print(results)

    # Compare to random background
    results_with_bg = validator.calculate_background_expectation()
    print("\n=== Results with Background Enrichment ===")
    print(results_with_bg)

    # Summary
    print(validator.get_validation_summary())

    # Co-occurrence
    co_occ = validator.get_co_occurrence()
    print("\n=== Co-occurrence Matrix ===")
    print(co_occ)

    # Example: Get oligos for specific center
    if 'CAG' in predicted_centers:
        cag_oligos = validator.get_oligos_for_center('CAG')
        print("\n=== Oligos containing CAG ===")
        print(cag_oligos)

    # Top 5 flanking trimers from your correlation analysis
    flanking_trimers = ['GTT', 'TTG', 'TGT', 'TGC', 'GGT']

    # Analyze them
    flank_results = validator.analyze_additional_trimers(flanking_trimers, label='flanking')
    print("\n=== Flanking Trimers Analysis ===")
    print(flank_results[['trimer', 'sequences_with_trimer', 'percent_sequences', 
                         'total_occurrences', 'enrichment_vs_background']])

    # Compare centers vs flanking
    comparison = validator.compare_trimer_sets('centers', 'flanking')
    print("\n=== Combined: Centers + Flanking (sorted by enrichment) ===")
    print(comparison[['trimer', 'type', 'sequences_with_trimer', 'percent_sequences', 
                      'enrichment_vs_background']].head(15))

    # Co-occurrence between centers and flanking
    co_occ_sets = validator.get_co_occurrence_between_sets(
        predicted_centers,  # ['CAG', 'GGA', 'GCA', 'CAA','GCC','AGC','CAT','GCG']
        flanking_trimers    # ['GTT', 'TTG', 'TGT', 'TGC', 'GGT']
    )
    print("\n=== Top 15 Center-Flanking Co-occurrences (by enrichment) ===")
    print(co_occ_sets[['set1_trimer', 'set2_trimer', 'sequences_with_both', 
                       'enrichment', 'percent_of_set1', 'percent_of_set2']].head(15))

    # Plot comparison
    fig = validator.plot_trimer_comparison('centers', 'flanking')
    plt.savefig('validation_results/centers_vs_flanking_comparison.png', dpi=300, bbox_inches='tight')
    plt.show()

    # Save results
    flank_results.to_csv('validation_results/flanking_trimers_analysis.csv', index=False)
    co_occ_sets.to_csv('validation_results/centers_flanks_cooccurrence.csv', index=False)

    # NEW: High AU analysis
    high_au_results = validator.analyze_high_activity_centers(
        activity_values=experimental_AU,
        activity_threshold=250,
        activity_label='Arbitrary Units'
    )

    print("\n=== Centers in High AU Sequences (AU > 250) ===")
    print(high_au_results[['center', 'high_activity_count', 'high_activity_percent', 
                           'enrichment_in_high', 'mean_activity']].to_string(index=False))

    print("\n=== TOP 3 Centers ===")
    for idx, row in high_au_results.head(3).iterrows():
        print(f"\n{row['center']}:")
        print(f"  High AU sequences: {row['high_activity_count']} ({row['high_activity_percent']:.1f}%)")
        print(f"  Enrichment: {row['enrichment_in_high']:.2f}x")
        print(f"  Mean AU: {row['mean_activity']:.1f}")
        if len(row['high_oligos']) > 0:
            print(f"  Top oligos: {[o['oligo_id'] for o in row['high_oligos'][:3]]}")

    # Plot
    # Save everything at once (includes the new high AU analysis)
    validator.save_all_results(output_dir='validation_results')

    # Or save just the activity plot separately
    validator.plot_activity_analysis()
    plt.savefig('validation_results/high_activity_custom.png', dpi=300, bbox_inches='tight')
    plt.show()


    # Export high AU oligos per center
    validator.export_high_activity_oligos('validation_results')

    # print("\n=== Files saved ===")

    # # Save everything!
    # validator.save_all_results(output_dir='validation_results')

    # # Show plots (optional - will be saved anyway)
    # validator.plot_validation_summary()
    # validator.plot_position_heatmap()
    # plt.show()

    # Add after all the existing analysis code, before validator.save_all_results()

    # print("\n" + "="*70)
    # print("RL QUALITY ASSESSMENT")
    # print("="*70)

    # # Test against random controls
    # random_comparison = validator.test_random_controls(n_random=8, random_seed=42)

    # # Compare top vs bottom
    # top_bottom_stats = validator.compare_top_vs_bottom(n=3)

    # # Generate and print quality report
    # report = validator.generate_quality_report()
    # print(report)

    # # Save report
    # with open('validation_results/rl_quality_assessment_report.txt', 'w', encoding='utf-8') as f:
    #     f.write(report)
    # print("\n✅ Quality report saved to: validation_results/rl_quality_assessment_report.txt")

    # # Plot comprehensive quality assessment
    # fig = validator.plot_rl_quality_assessment()
    # if fig is not None:
    #     plt.savefig('validation_results/rl_quality_assessment.png', dpi=300, bbox_inches='tight')
    #     print("✅ Quality assessment plot saved to: validation_results/rl_quality_assessment.png")
    #     plt.show()

    # # Save comparison data
    # random_comparison.to_csv('validation_results/rl_vs_random_comparison.csv', index=False)
    # print("✅ RL vs random comparison saved to: validation_results/rl_vs_random_comparison.csv")

    # # Now save everything
    # validator.save_all_results(output_dir='validation_results')

    print("\n" + "="*70)
    print("RL PIPELINE ASSESSMENT")
    print("="*70)

    # Make sure background is calculated
    if 'enrichment_vs_background' not in validator.validation_results.columns:
        print("\nCalculating background expectation...")
        validator.calculate_background_expectation()

    # Calculate success metrics (THE RIGHT WAY)
    success_metrics = validator.calculate_success_metrics()

    # Compare top vs bottom (for gradient analysis)
    top_bottom_stats = validator.compare_top_vs_bottom(n=3)

    # Generate report
    report = validator.generate_success_report()
    print(report)

    # Save report
    with open('validation_results/rl_success_report.txt', 'w', encoding='utf-8') as f:
        f.write(report)
    print("\n✅ Success report saved to: validation_results/rl_success_report.txt")

    # Plot success metrics
    fig = validator.plot_success_metrics()
    if fig is not None:
        plt.savefig('validation_results/rl_success_metrics.png', dpi=300, bbox_inches='tight')
        print("✅ Success metrics plot saved to: validation_results/rl_success_metrics.png")
        plt.show()

    # Save everything
    validator.save_all_results(output_dir='validation_results')


if __name__ == "__main__":
    main()
