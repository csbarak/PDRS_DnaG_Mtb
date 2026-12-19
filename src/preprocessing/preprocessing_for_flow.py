from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import pandas as pd
from sklearn.preprocessing import MinMaxScaler
import matplotlib.pyplot as plt
import seaborn as sns


@dataclass
class FlowPreprocessorConfig:
    id_col: str = "ID"
    seq_col: str = "Sequence"
    value_col: str = "median_of_medians"  # Fixed: match our actual column
    output_value_col: str = "median_of_medians"  # Fixed: match our actual column
    expect_reps: int = 6  # expected number of replicates 1..6


class FlowPreprocessor:
    def __init__(self, config: FlowPreprocessorConfig | None = None) -> None:
        self.cfg = config or FlowPreprocessorConfig()

    def attach_sequences(
        self,  # ✅ Fixed: added self
        df: pd.DataFrame,
        seq_csv_path: str,
        id_col: str = "ID",
        seq_id_col: str = "ID",
        seq_col: str = "Sequence",
        drop_unmatched: bool = False,
    ) -> pd.DataFrame:
        """
        Attach a Sequence column to df by joining with a mapping CSV.

        Parameters:
        - df: DataFrame with at least the id_col.
        - seq_csv_path: path to CSV containing mapping from seq_id_col -> seq_col.
        - id_col: column in df to match on (default "ID").
        - seq_id_col: column in mapping CSV that matches IDs (default "ID").
        - seq_col: column in mapping CSV containing sequences (default "Sequence").
        - drop_unmatched: if True, drop rows without a matched sequence.

        Returns a new DataFrame with a "Sequence" column (placed right after id_col).
        """
        # Auto-detect separator (TSV vs CSV)
        with open(seq_csv_path, 'r') as f:
            has_tab = '\t' in f.readline()
        if seq_csv_path.endswith('.txt') or has_tab:
            map_df = pd.read_csv(seq_csv_path, sep='\t')
        else:
            map_df = pd.read_csv(seq_csv_path)

        # Resolve columns with case-insensitive fallback and common aliases
        def _resolve(col_name: str, cols: list[str], role: str) -> str:
            if col_name in cols:
                return col_name
            lower_map = {c.lower(): c for c in cols}
            key = col_name.lower()
            if key in lower_map:
                return lower_map[key]
            # Try common aliases
            candidates = []
            if role == "id":
                candidates = ["id", "probeid", "probe_id", "probe id"]
            elif role == "seq":
                candidates = ["sequence", "seq"]
            for cand in candidates:
                if cand in lower_map:
                    return lower_map[cand]
            raise ValueError(f"Column '{col_name}' not found in sequence mapping CSV. Available: {cols}")

        m_seq_id_col = _resolve(seq_id_col, list(map_df.columns), role="id")
        m_seq_col = _resolve(seq_col, list(map_df.columns), role="seq")

        # Helpful debug: which columns were used
        print(f"Sequence mapping: using ID column '{m_seq_id_col}' and sequence column '{m_seq_col}' from '{seq_csv_path}'")

        # Keep only relevant columns
        mapping = map_df[[m_seq_id_col, m_seq_col]].copy()
        
        # Remove _RepX from ProbeID to match aggregated data
        mapping['base_id'] = mapping[m_seq_id_col].str.replace(r'_Rep\d+$', '', regex=True)
        
        # Deduplicate mapping by base ID (all reps should have same sequence)
        mapping = mapping.drop_duplicates(subset=['base_id'])[['base_id', m_seq_col]]

        merged = df.merge(mapping, how='left', left_on=id_col, right_on='base_id')
        # Drop the mapping ID column
        if 'base_id' in merged.columns:
            merged = merged.drop(columns=['base_id'])

        # Ensure output has 'Sequence' named column; if mapping col name differs, rename it
        if m_seq_col != "Sequence":
            merged = merged.rename(columns={m_seq_col: "Sequence"})

        # Optionally drop unmatched sequences
        if drop_unmatched:
            merged = merged[merged["Sequence"].notna()].reset_index(drop=True)

        # Reorder: place Sequence right after id_col if present
        cols = list(merged.columns)
        if "Sequence" in cols and id_col in cols:
            cols.remove("Sequence")
            idx = cols.index(id_col)
            cols = cols[:idx+1] + ["Sequence"] + cols[idx+1:]
            merged = merged[cols]

        return merged

    def validate_replicates(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Validate replicate structure - extract base IDs and count replicates.
        
        Returns DataFrame with columns: base_id, n_reps
        """
        id_col = self.cfg.id_col
        
        # Extract base ID (remove _RepX)
        df_check = df.copy()
        df_check['base_id'] = df_check[id_col].str.replace(r'_Rep\d+$', '', regex=True)
        
        # Count replicates per base ID
        report = df_check.groupby('base_id').size().reset_index(name='n_reps')
        
        return report

    def check_sequence_tail_uniform(
        self,
        df: pd.DataFrame,
        tail_len: int = 24,
    ) -> tuple[bool, Optional[str], pd.DataFrame]:
        """
        Check if the last `tail_len` characters of Sequence are identical across all rows.

        Returns (is_uniform, tail_value_if_uniform_else_None, counts_df)
        where counts_df has columns: tail, count.
        """
        seq_col = self.cfg.seq_col
        tails = df[seq_col].astype(str).str[-tail_len:]
        # Robust column naming regardless of index/name behavior across pandas versions
        counts = (
            tails.value_counts(dropna=False)
            .rename_axis("tail")
            .reset_index(name="count")
        )
        is_uniform = len(counts) == 1
        tail_value = counts["tail"].iloc[0] if (is_uniform and not counts.empty) else None
        return is_uniform, tail_value, counts

    def _split_by_modulo_and_save(
        self,
        df: pd.DataFrame,
        base_name: Optional[str],
        out_dir: str = "data",
        overwrite: bool = False,
    ) -> dict:
        """
        Split df into train/val/test by index % 5 and save as CSVs with names:
        {base_name}_train_data.csv, {base_name}_val_data.csv, {base_name}_test_data.csv
        """
        tmp = df.reset_index(drop=True).copy()
        tmp["Group"] = tmp.index % 5
        train_df = tmp[tmp["Group"].isin([0, 1, 2])].drop(columns=["Group"])  # 60%
        val_df = tmp[tmp["Group"] == 3].drop(columns=["Group"])             # 20%
        test_df = tmp[tmp["Group"] == 4].drop(columns=["Group"])            # 20%

        name = base_name or "dataset"
        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        files = {
            "train": out_path / f"{name}_train_data.csv",
            "val": out_path / f"{name}_val_data.csv",
            "test": out_path / f"{name}_test_data.csv",
        }
        # Never silently replace an existing split: a changed QC step shifts the
        # modulo assignment and would mix a held-out test set into train/val.
        existing = [str(f) for f in files.values() if f.exists()]
        if existing and not overwrite:
            raise FileExistsError(
                "Refusing to overwrite existing split file(s): "
                + ", ".join(existing)
                + ". Write to another directory (split_out_dir) or pass overwrite=True."
            )
        train_df.to_csv(files["train"], index=False, float_format="%.5f")
        val_df.to_csv(files["val"], index=False, float_format="%.5f")
        test_df.to_csv(files["test"], index=False, float_format="%.5f")
        print(
            f"Saved splits:\n  train -> {files['train']}\n  val   -> {files['val']}\n  test  -> {files['test']}"
        )

        # Plot histograms of 'score' for the three splits
        try:
            import os
            base = os.environ.get('PRIMASE_RESULTS_BASE', 'results')
            fig_dir = str(Path(base) / "eda")
            self._plot_score_histograms(
                train_df,
                val_df,
                test_df,
                fig_dir=fig_dir,
                fig_name=f"{name}_score_hist.png",
            )
        except Exception as e:
            print(f"Could not plot score histograms: {e}")
        return files

    def _plot_score_histograms(
        self,
        train_df: pd.DataFrame,
        val_df: pd.DataFrame,
        test_df: pd.DataFrame,
        fig_dir: str = "results/eda",  # ✅ Fixed: proper indentation
        fig_name: str = "score_hist.png",
    ) -> None:
        # Ensure output folder
        out_dir = Path(fig_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / fig_name

        # Setup figure
        fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharex=True, sharey=True)
        for ax, (title, data) in zip(
            axes,
            [("Train", train_df), ("Validation", val_df), ("Test", test_df)],
        ):
            if "score" in data.columns:
                sns.histplot(data["score"], bins=30, stat="density", kde=False, ax=ax, color="#4C78A8")
                ax.set_xlim(0, 1)
                ax.set_xlabel("score")
            else:
                ax.text(0.5, 0.5, "no score column", ha="center", va="center", transform=ax.transAxes)
            ax.set_title(title)
        fig.suptitle("Score distributions by split")
        fig.tight_layout(rect=[0, 0, 1, 0.96])
        fig.savefig(out_path, dpi=300)
        plt.close(fig)
        print(f"Saved score histograms to: {out_path}")

    def process_csv(
        self, 
        input_csv: str, 
        seq_csv_path: str,  # ✅ Added: path to sequence mapping
        output_csv: Optional[str] = None, 
        dataset_name: Optional[str] = None,
        split_out_dir: str = "data",
        overwrite_splits: bool = False,
    ) -> pd.DataFrame:
        """
        Process CSV: attach sequences, validate, normalize, and split into train/val/test.
        
        Parameters:
        - input_csv: Path to input CSV with median_of_medians data
        - seq_csv_path: Path to sequence mapping CSV
        - output_csv: Optional path to save aggregated output
        - dataset_name: Optional name for dataset splits
        """
        # Load data
        df = pd.read_csv(input_csv)
        print(f"\nLoaded {len(df):,} rows from {input_csv}")
        print(f"Columns: {list(df.columns)}")
        
        # ✅ Attach sequences from mapping file
        print(f"\nAttaching sequences from {seq_csv_path}...")
        df = self.attach_sequences(df, seq_csv_path, drop_unmatched=True)
        print(f"After attaching sequences: {len(df):,} rows")
        
        # Check whether last 24 bases of Sequence are identical across all rows
        tail_len_used = 24
        uniform_tail = False
        tail_value: Optional[str] = None
        try:
            is_uniform, tail_value, counts = self.check_sequence_tail_uniform(df, tail_len=tail_len_used)
            if is_uniform:
                uniform_tail = True
                print(f"Sequence tail uniformity: TRUE. Last {tail_len_used}-mer = {tail_value}")
            else:
                print("Sequence tail uniformity: FALSE. Top distinct tails:")
                print(counts.head(10))
        except Exception as e:
            print(f"Tail uniformity check failed: {e}")

        # If uniform tail detected, trim the last tail_len bases from Sequence in the output
        if uniform_tail:
            seq_col = self.cfg.seq_col
            df[seq_col] = df[seq_col].astype(str).apply(
                lambda s: s[:-tail_len_used] if len(s) >= tail_len_used else s
            )
            print(f"Trimmed last {tail_len_used} bases from Sequence for all rows.")

        # Normalize 'median_of_medians' to [0,1] and add as 'score'
        val_col_out = self.cfg.output_value_col
        if val_col_out in df.columns:
            scaler_mt = MinMaxScaler()
            df["score"] = scaler_mt.fit_transform(df[[val_col_out]]).ravel()  # ✅ Fixed: use df not out
            print(f"Added 'score' column via MinMaxScaler on {val_col_out}.")
            print(f"  Score range: [{df['score'].min():.6f}, {df['score'].max():.6f}]")
            print(f"  Score mean: {df['score'].mean():.6f}")

        if output_csv:
            df_path = Path(output_csv)
            df_path.parent.mkdir(parents=True, exist_ok=True)
            df.to_csv(df_path, index=False, float_format="%.5f")
            print(f"Saved aggregated data to: {df_path}")

        # Also create train/val/test splits and save to the data folder
        # Derive default base name from input file if not provided
        base_name = dataset_name or Path(input_csv).stem
        # Stable sort by score (descending) to ensure consistent modulo-based split
        out_for_split = (
            df.sort_values(by="score", ascending=False, kind="stable").reset_index(drop=True)
            if "score" in df.columns else df.reset_index(drop=True)
        )
        self._split_by_modulo_and_save(out_for_split, base_name=base_name,
                                       out_dir=split_out_dir, overwrite=overwrite_splits)
        return df


def main_no_args_example() -> None:
    """
    Example usage with our MT primase data.
    """
    # Paths
    input_csv = "data/Primase_QC/Yp_without_defects/Yp_without_defects_700_processed.csv"
    seq_csv_path = r"data\me and Shankar Data from weitzman\258773010001\Agilent_data\087730_1755763858190\SequenceList\087730_D_SequenceList_20250429.txt"  
    output_csv = "data/Primase_QC/Yp_without_defects/Yp_without_defects_700_aggregated_with_seq.csv"
    dataset_name = "primase_Yp_700"
    
    # Process
    pre = FlowPreprocessor()
    df = pre.process_csv(
        input_csv=input_csv,
        seq_csv_path=seq_csv_path,  
        output_csv=output_csv,
        dataset_name=dataset_name
    )
    
    print(f"\n✅ Processing complete!")
    print(f"Final DataFrame shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")


if __name__ == "__main__":
    # Run the no-args example (safe defaults)
    main_no_args_example()