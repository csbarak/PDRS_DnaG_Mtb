from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import pandas as pd
from sklearn.preprocessing import MinMaxScaler
import matplotlib.pyplot as plt
import seaborn as sns


RE_REP = re.compile(r"^(?P<base>.+)_Rep(?P<rep>[1-6])$")


@dataclass
class FlowPreprocessorConfig:
    id_col: str = "ID"
    seq_col: str = "Sequence"
    value_col: str = "F488_onT7" #    "F488 Median"
    output_value_col: str = "F488 Median (Median)"
    expect_reps: int = 6  # expected number of replicates 1..6


class FlowPreprocessor:
    def __init__(self, config: FlowPreprocessorConfig | None = None) -> None:
        self.cfg = config or FlowPreprocessorConfig()

    @staticmethod
    def _split_rep(id_val: str) -> Tuple[str, Optional[int]]:
        m = RE_REP.match(str(id_val))
        if not m:
            return str(id_val), None
        base = m.group("base")
        rep = int(m.group("rep"))
        return base, rep

    def validate_replicates(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return a report of replicate counts and sequence uniqueness per base ID.

        Output columns: base_id, n_reps, seq_unique_count
        """
        id_col = self.cfg.id_col
        seq_col = self.cfg.seq_col

        tmp = df[[id_col, seq_col]].copy()
        tmp["base_id"], tmp["rep"] = zip(*tmp[id_col].map(self._split_rep))

        grp = tmp.groupby("base_id", dropna=False)
        report = pd.DataFrame({
            "n_reps": grp["rep"].nunique(),
            "seq_unique_count": grp[seq_col].nunique(),
        }).reset_index()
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

    def aggregate_median(self, df: pd.DataFrame) -> pd.DataFrame:
        """Aggregate replicates by base ID using median of value_col.

        - base ID is ID without trailing _Rep1..6
        - Sequence is taken as the first (validated to be unique within group)
        - Output columns: ID, Sequence, F488 Median (Median)
        """
        id_col = self.cfg.id_col
        seq_col = self.cfg.seq_col
        val_col = self.cfg.value_col

        # Prepare columns
        work = df[[id_col, seq_col, val_col]].copy()
        work["base_id"], work["rep"] = zip(*work[id_col].map(self._split_rep))

        # Validate sequence uniqueness in each group
        seq_counts = work.groupby("base_id")[seq_col].nunique()
        bad = seq_counts[seq_counts > 1]
        if len(bad) > 0:
            raise ValueError(
                f"Found base IDs with non-unique sequences: {bad.index.tolist()}"
            )

        # Compute median per base_id
        med = work.groupby("base_id")[val_col].median().rename(self.cfg.output_value_col)

        # Take the (unique) sequence per base_id
        seq_series = work.groupby("base_id")[seq_col].first()

        out = (
            pd.concat([seq_series, med], axis=1)
            .reset_index()
            .rename(columns={"base_id": id_col})
        )
        # Ensure order of columns
        out = out[[id_col, seq_col, self.cfg.output_value_col]]
        return out

    def _split_by_modulo_and_save(
        self,
        df: pd.DataFrame,
        base_name: Optional[str],
        out_dir: str = "data",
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
    fig_dir: str = "results/eda",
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

    def process_csv(self, input_csv: str, output_csv: Optional[str] = None, dataset_name: Optional[str] = None) -> pd.DataFrame:
        df = pd.read_csv(input_csv)
        report = self.validate_replicates(df)

        # Optional: sanity check for expected replicate count
        if (report["n_reps"] != self.cfg.expect_reps).any():
            missing = report[report["n_reps"] != self.cfg.expect_reps]
            print(
                f"Warning: some base IDs do not have exactly {self.cfg.expect_reps} replicates."
                f" Count by base ID (showing first 10):\n{missing.head(10)}"
            )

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

        out = self.aggregate_median(df)

        # If uniform tail detected, trim the last tail_len bases from Sequence in the output
        if uniform_tail:
            seq_col = self.cfg.seq_col
            out[seq_col] = out[seq_col].astype(str).apply(
                lambda s: s[:-tail_len_used] if len(s) >= tail_len_used else s
            )
            print(f"Trimmed last {tail_len_used} bases from Sequence for all rows.")

        # Normalize 'F488 Median (Median)' to [0,1] and add as 'score'
        val_col_out = self.cfg.output_value_col
        if val_col_out in out.columns:
            scaler_mt = MinMaxScaler()
            out["score"] = scaler_mt.fit_transform(out[[val_col_out]]).ravel()
            print("Added 'score' column via MinMaxScaler on F488 Median (Median).")

        if output_csv:
            out_path = Path(output_csv)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out.to_csv(out_path, index=False, float_format="%.5f")
            print(f"Saved aggregated data to: {out_path}")

        # Also create train/val/test splits and save to the data folder
        # Derive default base name from input file if not provided
        base_name = dataset_name or Path(input_csv).stem
        # Stable sort by score (descending) to ensure consistent modulo-based split
        out_for_split = (
            out.sort_values(by="score", ascending=False, kind="stable").reset_index(drop=True)
            if "score" in out.columns else out.reset_index(drop=True)
        )
        self._split_by_modulo_and_save(out_for_split, base_name=base_name, out_dir="data")
        return out


def main_no_args_example() -> None:
    # Example paths; adjust as needed for your flow
    input_csv = r"aligned_outputs\Yp_700_onT7.csv"
    output_csv = r"data\Yp_700_onT7_aggregated.csv"
    dataset_name = "primase_Yp_700_onT7"  # בחר שם לסט (ישמש לקבצי ה-split)
    pre = FlowPreprocessor()
    pre.process_csv(input_csv, output_csv, dataset_name=dataset_name)


if __name__ == "__main__":
    # Run the no-args example (safe defaults)
    main_no_args_example()
