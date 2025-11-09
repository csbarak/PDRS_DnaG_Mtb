import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from scipy.stats import mannwhitneyu


def extract_middle_kmer(seq: str, k: int = 3) -> str:
    n = len(seq)
    start = n // 2 - k // 2
    end = start + k
    return seq[start:end]


essential_cols = ["Sequence", "score"]


def compute_stats(df: pd.DataFrame, k: int = 3, top_n: int = 20):
    df = df.copy()
    df["middle_kmer"] = df["Sequence"].astype(str).apply(lambda s: extract_middle_kmer(s, k))
    stats = (
        df.groupby("middle_kmer")["score"]
        .agg(["count", "mean", "std", "min", "max"]).reset_index()
        .sort_values("mean", ascending=False)
    )
    # Filter k-mers that appear at least twice
    stats = stats[stats["count"] >= 2]
    top = stats.head(top_n).copy()
    bottom = stats.tail(top_n).copy()
    return df, stats, top, bottom


def cohen_d(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a); b = np.asarray(b)
    na, nb = len(a), len(b)
    if na < 2 or nb < 2:
        return float("nan")
    va, vb = a.var(ddof=1), b.var(ddof=1)
    sp = np.sqrt(((na - 1) * va + (nb - 1) * vb) / (na + nb - 2))
    if sp == 0:
        return float("nan")
    return (a.mean() - b.mean()) / sp


def search_threshold(scores: np.ndarray, is_top: np.ndarray):
    from sklearn.metrics import accuracy_score, precision_recall_fscore_support
    qs = np.linspace(0.05, 0.95, 91)
    candidates = np.unique(np.quantile(scores, qs))
    best = {"threshold": None, "f1": -1, "accuracy": 0, "precision": 0, "recall": 0}
    for t in candidates:
        pred = (scores >= t).astype(int)
        acc = accuracy_score(is_top, pred)
        precision, recall, f1, _ = precision_recall_fscore_support(is_top, pred, average='binary', zero_division=0)
        if f1 > best["f1"]:
            best = {"threshold": float(t), "f1": float(f1), "accuracy": float(acc), "precision": float(precision), "recall": float(recall)}
    return best


def main():
    ap = argparse.ArgumentParser(description="Analyze middle k-mers significance and find score threshold")
    ap.add_argument("--csv", required=True, help="Path to data CSV (expects Sequence, score)")
    ap.add_argument("--k", type=int, default=3, help="k for middle k-mer")
    ap.add_argument("--top_n", type=int, default=20, help="Top/Bottom k-mers to compare")
    ap.add_argument("--out_dir", default="results/features", help="Output directory for results")
    # Optional: analyze thresholds for *_Count features using cached counts and targets
    ap.add_argument("--counts_csv", help="Path to k-mer counts CSV (e.g., results/features/X_train_kmers.csv)")
    ap.add_argument("--targets_csv", help="Path to y_train.csv with score column")
    ap.add_argument("--label_threshold", type=float, default=0.3, help="Score threshold to define high vs low for counts analysis")
    ap.add_argument("--top_features", type=int, default=15, help="Top N features to report by F1")
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    missing = [c for c in essential_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Input CSV missing required columns: {missing}")

    df_all, stats, top, bottom = compute_stats(df, k=args.k, top_n=args.top_n)
    top_set = set(top["middle_kmer"].tolist())
    bot_set = set(bottom["middle_kmer"].tolist())

    df_tb = df_all[df_all["middle_kmer"].isin(top_set | bot_set)].copy()
    df_tb["mid_group"] = np.where(df_tb["middle_kmer"].isin(top_set), "top", "bottom")

    # Significance (Mann-Whitney U)
    top_scores = df_tb[df_tb["mid_group"] == "top"]["score"].values
    bottom_scores = df_tb[df_tb["mid_group"] == "bottom"]["score"].values
    u_stat, p_val = mannwhitneyu(top_scores, bottom_scores, alternative='two-sided')
    effect = cohen_d(top_scores, bottom_scores)

    # Threshold search
    best = search_threshold(df_tb["score"].values, (df_tb["mid_group"] == "top").astype(int).values)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Save JSON summary
    summary = {
        "k": args.k,
        "top_n": args.top_n,
        "n_top": int(len(top_scores)),
        "n_bottom": int(len(bottom_scores)),
        "mean_top": float(np.mean(top_scores)) if len(top_scores) else None,
        "mean_bottom": float(np.mean(bottom_scores)) if len(bottom_scores) else None,
        "mannwhitney_u": float(u_stat),
        "mannwhitney_p": float(p_val),
        "effect_size_cohens_d": float(effect) if effect == effect else None,
        "best_threshold": best,
        "top_kmers": sorted(list(top_set)),
        "bottom_kmers": sorted(list(bot_set))
    }
    with open(out_dir / "mid_kmer_significance.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    # Plot distributions and threshold
    plt.figure(figsize=(10, 6))
    sns.histplot(df_tb[df_tb["mid_group"] == "top"]["score"], color="tab:blue", label="Top mid-3mer", kde=True, stat="density", bins=30, alpha=0.5)
    sns.histplot(df_tb[df_tb["mid_group"] == "bottom"]["score"], color="tab:orange", label="Bottom mid-3mer", kde=True, stat="density", bins=30, alpha=0.5)
    if best["threshold"] is not None:
        plt.axvline(best["threshold"], color="red", linestyle="--", label=f"Best threshold={best['threshold']:.3f}")
    plt.title("Score distribution: Top vs Bottom middle 3-mers")
    plt.xlabel("score")
    plt.ylabel("Density")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "mid_kmer_score_split.png")
    print(json.dumps(summary, ensure_ascii=False, indent=2))

    # --- Optional: *_Count features threshold analysis ---
    if args.counts_csv and args.targets_csv:
        try:
            counts_df = pd.read_csv(args.counts_csv)
            targets_df = pd.read_csv(args.targets_csv)
            # Accept either 'score' column or first column
            if 'score' in targets_df.columns:
                scores = targets_df['score'].values
            else:
                scores = targets_df.iloc[:, 0].values
            # Normalize targets if they appear in [0,65535] scale or degenerate
            try:
                smax = float(np.nanmax(scores))
                smin = float(np.nanmin(scores))
            except Exception:
                smax, smin = 1.0, 0.0
            if smax > 1.0:
                # If looks like fluorescence scale, normalize
                if smax <= 70000 and smax >= 10000:
                    scores = np.asarray(scores, dtype=float) / 65535.0
                else:
                    # Fallback: try to read normalized 'score' from the data CSV
                    try:
                        df_scores = pd.read_csv(args.csv)
                        if 'score' in df_scores.columns:
                            scores = df_scores['score'].values[:len(scores)]
                    except Exception:
                        pass
            y = (scores >= args.label_threshold).astype(int)

            feat_cols = [c for c in counts_df.columns if c.endswith('_Count')]
            rows = []
            from sklearn.metrics import accuracy_score, precision_recall_fscore_support

            for col in feat_cols:
                x = counts_df[col].values
                # If constant feature, skip
                if np.all(x == x[0]):
                    continue
                # Candidate thresholds: unique values (limited) or quantiles
                uniq = np.unique(x)
                if len(uniq) > 100:
                    qs = np.linspace(0.0, 1.0, 101)
                    cand = np.unique(np.quantile(x, qs))
                else:
                    cand = uniq
                best = {"threshold": None, "f1": -1, "accuracy": 0, "precision": 0, "recall": 0}
                for t in cand:
                    pred = (x >= t).astype(int)
                    acc = accuracy_score(y, pred)
                    precision, recall, f1, _ = precision_recall_fscore_support(y, pred, average='binary', zero_division=0)
                    if f1 > best["f1"]:
                        best = {"threshold": float(t), "f1": float(f1), "accuracy": float(acc), "precision": float(precision), "recall": float(recall)}
                # Significance between groups
                high = x[y == 1]
                low = x[y == 0]
                try:
                    u_stat, p_val = mannwhitneyu(high, low, alternative='two-sided')
                except Exception:
                    u_stat, p_val = np.nan, np.nan
                rows.append({
                    "feature": col,
                    "best_threshold": best["threshold"],
                    "f1": best["f1"],
                    "accuracy": best["accuracy"],
                    "precision": best["precision"],
                    "recall": best["recall"],
                    "u_stat": float(u_stat) if u_stat == u_stat else None,
                    "p_value": float(p_val) if p_val == p_val else None,
                    "mean_high": float(np.mean(high)) if len(high) else None,
                    "mean_low": float(np.mean(low)) if len(low) else None
                })

            res_df = pd.DataFrame(rows).sort_values(['f1', 'accuracy'], ascending=False)
            # Save outputs
            res_df.to_csv(out_dir / "count_thresholds.csv", index=False)
            topK = res_df.head(args.top_features).to_dict(orient='records')
            with open(out_dir / "count_thresholds_top.json", "w", encoding="utf-8") as f:
                json.dump({"label_threshold": args.label_threshold, "top": topK}, f, ensure_ascii=False, indent=2)
        except Exception as e:
            print(f"WARNING: Count thresholds analysis failed: {e}")


if __name__ == "__main__":
    main()
