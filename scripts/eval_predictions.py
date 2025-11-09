import argparse
import csv
import json
import math
from statistics import mean
from pathlib import Path


def read_sequences_lengths(csv_path, seq_col="Sequence"):
    lens = []
    with open(csv_path, newline='', encoding='utf-8') as f:
        rdr = csv.DictReader(f)
        for r in rdr:
            s = r.get(seq_col)
            if not s:
                continue
            lens.append(len(s.strip()))
    return lens


def read_true_pred(csv_path, y_col="Binding Affinity", yhat_col="Predicted_Score"):
    ys, yps = [], []
    with open(csv_path, newline='', encoding='utf-8') as f:
        rdr = csv.DictReader(f)
        for r in rdr:
            try:
                y = float(r[y_col])
                yp = float(r[yhat_col])
            except Exception:
                continue
            ys.append(y)
            yps.append(yp)
    return ys, yps


def rmse_r2(y, yp):
    n = len(y)
    if n == 0:
        return float('nan'), float('nan')
    mse = sum((a - b) ** 2 for a, b in zip(y, yp)) / n
    rmse = math.sqrt(mse)
    ybar = mean(y)
    ss_res = sum((a - b) ** 2 for a, b in zip(y, yp))
    ss_tot = sum((a - ybar) ** 2 for a in y)
    r2 = (1 - ss_res / ss_tot) if ss_tot else float('nan')
    return rmse, r2


def five_num_summary(values):
    if not values:
        return {"count": 0}
    vals = sorted(values)
    n = len(vals)
    def pct(p):
        if n == 1:
            return vals[0]
        idx = (n - 1) * p
        lo = math.floor(idx)
        hi = math.ceil(idx)
        if lo == hi:
            return vals[int(idx)]
        return vals[lo] + (vals[hi] - vals[lo]) * (idx - lo)
    return {
        "count": n,
        "min": vals[0],
        "q1": pct(0.25),
        "median": pct(0.5),
        "q3": pct(0.75),
        "max": vals[-1],
        "mean": mean(vals),
    }


def main():
    ap = argparse.ArgumentParser(description="Evaluate external predictions vs. binding affinity and compare sequence lengths.")
    ap.add_argument("--pred_csv", required=True, help="Path to predictions CSV with Binding Affinity and Predicted_Score")
    ap.add_argument("--train_csv", required=False, help="Path to training CSV (for length baseline)")
    ap.add_argument("--val_csv", required=False, help="Path to validation CSV (for length baseline)")
    ap.add_argument("--out_json", default="results/predictions/eval_summary.json", help="Output JSON path for summary")
    args = ap.parse_args()

    # Metrics on predictions file
    y, yp = read_true_pred(args.pred_csv)
    rmse, r2 = rmse_r2(y, yp)

    # Length diagnostics
    lengths_pred = read_sequences_lengths(args.pred_csv)
    lengths_train = read_sequences_lengths(args.train_csv) if args.train_csv else []
    lengths_val = read_sequences_lengths(args.val_csv) if args.val_csv else []

    summary = {
        "predictions_file": str(args.pred_csv),
        "count": len(y),
        "rmse": rmse,
        "r2": r2,
        "lengths": {
            "pred": five_num_summary(lengths_pred),
            "train": five_num_summary(lengths_train) if lengths_train else None,
            "val": five_num_summary(lengths_val) if lengths_val else None,
        },
        "notes": [
            "Compare rmse/r2 with validation benchmarks (RMSE≈8904.8, R²≈0.691).",
            "Inspect length shifts: pronounced shifts can explain generalization gaps.",
        ],
    }

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
import sys
import csv
import math
from statistics import mean, pstdev
from collections import Counter


def read_predictions(path):
    ys = []
    yps = []
    lens = []
    with open(path, newline='', encoding='utf-8') as f:
        rdr = csv.DictReader(f)
        # Normalize headers by stripping BOM/spaces
        headers = {k.strip(): k for k in rdr.fieldnames or []}
        y_key = headers.get('Binding Affinity') or headers.get('Binding_Affinity') or 'Binding Affinity'
        yp_key = headers.get('Predicted_Score') or 'Predicted_Score'
        seq_key = headers.get('Sequence') or 'Sequence'
        for r in rdr:
            try:
                y = float(str(r.get(y_key, '')).strip())
                yp = float(str(r.get(yp_key, '')).strip())
            except ValueError:
                continue
            seq = (r.get(seq_key) or '').strip()
            ys.append(y)
            yps.append(yp)
            if seq:
                lens.append(len(seq))
    return ys, yps, lens


def read_seq_lengths(path):
    lens = []
    with open(path, newline='', encoding='utf-8') as f:
        rdr = csv.DictReader(f)
        seq_key = 'Sequence'
        for r in rdr:
            s = (r.get(seq_key) or '').strip()
            if s:
                lens.append(len(s))
    return lens


def rmse(ys, yps):
    n = len(ys)
    return math.sqrt(sum((a-b)**2 for a, b in zip(ys, yps)) / n) if n else float('nan')


def mae(ys, yps):
    n = len(ys)
    return (sum(abs(a-b) for a, b in zip(ys, yps)) / n) if n else float('nan')


def r2(ys, yps):
    n = len(ys)
    if not n:
        return float('nan')
    ybar = sum(ys) / n
    ss_res = sum((a-b)**2 for a, b in zip(ys, yps))
    ss_tot = sum((a-ybar)**2 for a in ys)
    return 1.0 - ss_res/ss_tot if ss_tot else float('nan')


def summary_stats(arr):
    if not arr:
        return {
            'count': 0,
            'min': None,
            'max': None,
            'mean': None,
            'std': None,
            'mode_lengths': []
        }
    counts = Counter(arr)
    top = counts.most_common(3)
    return {
        'count': len(arr),
        'min': min(arr),
        'max': max(arr),
        'mean': mean(arr),
        'std': pstdev(arr) if len(arr) > 1 else 0.0,
        'mode_lengths': top,
    }


def main():
    if len(sys.argv) < 2:
        print('Usage: python eval_predictions.py <predictions_csv> [train_csv] [val_csv]')
        sys.exit(2)
    pred_path = sys.argv[1]
    train_path = sys.argv[2] if len(sys.argv) > 2 else None
    val_path = sys.argv[3] if len(sys.argv) > 3 else None

    ys, yps, pred_lens = read_predictions(pred_path)
    m_rmse = rmse(ys, yps)
    m_mae = mae(ys, yps)
    m_r2 = r2(ys, yps)

    train_lens = read_seq_lengths(train_path) if train_path else []
    val_lens = read_seq_lengths(val_path) if val_path else []

    # Output in a human-readable summary
    print('Predictions metrics:')
    print(f'  count: {len(ys)}')
    print(f'  RMSE: {m_rmse:.4f}')
    print(f'  MAE: {m_mae:.4f}')
    print(f'  R2: {m_r2:.6f}')

    print('\nSequence length stats:')
    ps = summary_stats(pred_lens)
    print(f"  Predictions lengths -> count={ps['count']} min={ps['min']} max={ps['max']} mean={ps['mean']:.2f} std={ps['std']:.2f} top={ps['mode_lengths']}")

    if train_path:
        ts = summary_stats(train_lens)
        print(f"  Train lengths       -> count={ts['count']} min={ts['min']} max={ts['max']} mean={ts['mean']:.2f} std={ts['std']:.2f} top={ts['mode_lengths']}")
    if val_path:
        vs = summary_stats(val_lens)
        print(f"  Val lengths         -> count={vs['count']} min={vs['min']} max={vs['max']} mean={vs['mean']:.2f} std={vs['std']:.2f} top={vs['mode_lengths']}")

    # Quick heuristic interpretation
    interpretation = []
    if not math.isnan(m_r2):
        if m_r2 >= 0.7:
            interpretation.append('Model shows strong generalization on this set (high R²).')
        elif m_r2 >= 0.5:
            interpretation.append('Model shows moderate generalization (R² is decent).')
        else:
            interpretation.append('Model struggles to generalize well on this set (low R²).')
    # Length shift note
    if train_lens and pred_lens:
        if abs(mean(pred_lens) - mean(train_lens)) > 2 or (min(pred_lens) < min(train_lens)) or (max(pred_lens) > max(train_lens)):
            interpretation.append('Sequence-length distribution differs between predictions and training; this may affect performance.')
    if interpretation:
        print('\nInterpretation:')
        for line in interpretation:
            print(f'  - {line}')


if __name__ == '__main__':
    main()
