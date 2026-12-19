#!/usr/bin/env python3
"""Record the full trajectory of a single greedy-RL design episode.

The sequence-generation flow (`SequenceWorkflows.run_sequence_generation`) stores
only the END STATE of every episode: center, initial_score, final_score, number
of accepted steps and the final sequence. The random starting flank and the
per-step scores are never written to disk, so the design loop cannot be drawn
from the result files alone.

This script replays the flow's own greedy loop with the SAVED model
(`sequence_generation/shape_augmented_model.pkl`, 372 features) and the SAVED
feature columns (`shape_augmented_model/X_train_augmented.csv`), and writes the
trajectory out. It changes no pipeline code and trains nothing.

Because the flow seeds numpy once (`np.random.seed(seed)`) before the greedy
loop, and the loop itself is deterministic (steepest ascent, argmax), the whole
episode is reproducible: replaying the RNG from the same seed regenerates the
same random starting flanks. `--mode replay` checks that claim against
all_generation_results.csv before anything is recorded, so a recorded episode is
the ORIGINAL episode, not a fresh roll.

Modes:
    verify-score  score saved final sequences, compare to their saved final_score
    replay        replay the RNG + greedy loop, compare to the saved rows
    record        write the per-step trajectory of one episode to CSV

Usage:
    python scripts/record_rl_episode.py --mode verify-score
    python scripts/record_rl_episode.py --mode replay --n-centers 1 --n-episodes 3
    python scripts/record_rl_episode.py --mode record --center GCC --episode 0 \
        --out results/primase_MT_500_train_data/sequence_generation/rl_episode_trace.csv
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
import joblib

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.preprocessing.features_from_pipeline import create_features_from_sequence

SEQ_LENGTH = 30
CENTER_START = 15
CENTER_END = 18
NUCLEOTIDES = list('ACGT')
MAX_STEPS = 100
BG_POSITIONS = list(range(CENTER_START)) + list(range(CENTER_END, SEQ_LENGTH))

BASE = "results/primase_MT_500_train_data"
MODEL_PATH = f"{BASE}/sequence_generation/shape_augmented_model.pkl"
COLUMNS_PATH = f"{BASE}/shape_augmented_model/X_train_augmented.csv"
RESULTS_PATH = f"{BASE}/sequence_generation/all_generation_results.csv"


def load_model_and_columns():
    columns = pd.read_csv(COLUMNS_PATH, nrows=0).columns
    model = joblib.load(MODEL_PATH)
    assert model.n_features_in_ == len(columns), (
        f"model expects {model.n_features_in_} features, columns file has {len(columns)}")
    return model, columns


def make_scorers(model, columns):
    def predict_score(sequence):
        features = create_features_from_sequence(sequence, columns)
        return model.predict(features.reshape(1, -1))[0]

    def predict_batch(sequences):
        features = np.array([create_features_from_sequence(s, columns) for s in sequences])
        return model.predict(features)

    return predict_score, predict_batch


def get_neighbors(sequence, positions):
    """Exactly the flow's neighbour enumeration, same order."""
    neighbors = []
    for pos in positions:
        for nuc in NUCLEOTIDES:
            if nuc != sequence[pos]:
                neighbors.append(sequence[:pos] + nuc + sequence[pos + 1:])
    return neighbors


def flank_gt_fraction(sequence):
    """Fraction of the 27 flanking bases that are G or T."""
    flank = [sequence[i] for i in BG_POSITIONS]
    return sum(1 for c in flank if c in 'GT') / len(flank)


def run_episode(center, predict_score, predict_batch, rng_draw, record=False):
    """One maximize episode of the flow's greedy loop. rng_draw() supplies the
    random start exactly as the flow does."""
    left, right = rng_draw()
    sequence = left + center + right
    start_sequence = sequence
    best_score = predict_score(sequence)
    initial_score = best_score

    trace = []
    if record:
        trace.append({'step': 0, 'position': None, 'from_base': None, 'to_base': None,
                      'sequence': sequence, 'predicted_score': float(initial_score),
                      'flank_gt_fraction': flank_gt_fraction(sequence)})

    for step in range(MAX_STEPS):
        neighbors = get_neighbors(sequence, BG_POSITIONS)
        scores = predict_batch(neighbors)
        best_idx = int(np.argmax(scores))
        if scores[best_idx] > best_score:
            new_sequence = neighbors[best_idx]
            if record:
                pos = next(i for i in range(SEQ_LENGTH) if sequence[i] != new_sequence[i])
                trace.append({'step': step + 1, 'position': pos,
                              'from_base': sequence[pos], 'to_base': new_sequence[pos],
                              'sequence': new_sequence,
                              'predicted_score': float(scores[best_idx]),
                              'flank_gt_fraction': flank_gt_fraction(new_sequence)})
            sequence = new_sequence
            best_score = scores[best_idx]
        else:
            break

    return {'start_sequence': start_sequence, 'final_sequence': sequence,
            'initial_score': float(initial_score), 'final_score': float(best_score),
            'steps': step + 1, 'trace': pd.DataFrame(trace) if record else None}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--mode', required=True,
                    choices=['verify-score', 'replay', 'record', 'record-many'])
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--burn', type=int, default=0,
                    help='numpy draws consumed before the greedy loop (GPU probe etc.)')
    ap.add_argument('--n-centers', type=int, default=1)
    ap.add_argument('--n-episodes', type=int, default=3)
    ap.add_argument('--center', default='GCC')
    ap.add_argument('--episode', type=int, default=0)
    ap.add_argument('--out', default=None)
    args = ap.parse_args()

    model, columns = load_model_and_columns()
    predict_score, predict_batch = make_scorers(model, columns)
    saved = pd.read_csv(RESULTS_PATH)
    greedy = saved[saved.method == 'greedy_rl'].reset_index(drop=True)
    center_order = list(dict.fromkeys(greedy.center.tolist()))
    n_ep_per_center = int(greedy.groupby('center', sort=False).size().iloc[0])

    if args.mode == 'verify-score':
        sample = greedy.sample(12, random_state=0)
        diffs = []
        for _, row in sample.iterrows():
            diffs.append(abs(predict_score(row.sequence) - row.final_score))
        print(f"scored {len(sample)} saved final sequences")
        print(f"max |reproduced - saved| final_score = {max(diffs):.3e}")
        print("PASS" if max(diffs) < 1e-5 else "MISMATCH")
        return

    def rng_factory():
        def draw():
            left = ''.join(np.random.choice(NUCLEOTIDES, CENTER_START))
            right = ''.join(np.random.choice(NUCLEOTIDES, SEQ_LENGTH - CENTER_END))
            return left, right
        return draw

    np.random.seed(args.seed)
    if args.burn:
        np.random.randn(args.burn)
    draw = rng_factory()

    if args.mode == 'replay':
        ok = True
        for ci, center in enumerate(center_order[:args.n_centers]):
            for ep in range(n_ep_per_center):
                if ep >= args.n_episodes:
                    draw()          # keep the RNG stream aligned
                    continue
                res = run_episode(center, predict_score, predict_batch, draw)
                row = greedy[(greedy.center == center) & (greedy.episode == ep)].iloc[0]
                match = (res['final_sequence'] == row.sequence
                         and res['steps'] == row.steps
                         and abs(res['initial_score'] - row.initial_score) < 1e-5)
                ok &= match
                print(f"{center} ep{ep}: {'MATCH' if match else 'MISMATCH'}  "
                      f"steps {res['steps']}/{row.steps}  "
                      f"init {res['initial_score']:.6f}/{row.initial_score:.6f}")
                if not match:
                    print(f"   replayed {res['final_sequence']}")
                    print(f"   saved    {row.sequence}")
        print("PASS" if ok else "FAIL")
        return

    if args.mode == 'record-many':
        # Record every episode of one center, in order, with no selection.
        target_ci = center_order.index(args.center)
        rows = []
        for ci, center in enumerate(center_order[:target_ci + 1]):
            for ep in range(n_ep_per_center):
                if ci < target_ci:
                    draw()
                    continue
                if ep >= args.n_episodes:
                    break
                res = run_episode(center, predict_score, predict_batch, draw, record=True)
                tr = res['trace']
                tr.insert(0, 'episode', ep)
                tr.insert(0, 'center', center)
                rows.append(tr)
                print(f"ep{ep:2d}: {res['initial_score']:.4f} -> {res['final_score']:.4f}  "
                      f"edits {res['steps'] - 1:2d}  "
                      f"flank GT {flank_gt_fraction(res['start_sequence']):.3f} -> "
                      f"{flank_gt_fraction(res['final_sequence']):.3f}")
        out = pd.concat(rows, ignore_index=True)
        if args.out:
            out.to_csv(args.out, index=False)
            print(f"written to {args.out}")
        return

    # record
    target_ci = center_order.index(args.center)
    for ci, center in enumerate(center_order[:target_ci + 1]):
        for ep in range(n_ep_per_center):
            if ci == target_ci and ep == args.episode:
                res = run_episode(center, predict_score, predict_batch, draw, record=True)
                row = greedy[(greedy.center == center) & (greedy.episode == ep)].iloc[0]
                match = (res['final_sequence'] == row.sequence and res['steps'] == row.steps)
                print(f"center {center} episode {ep}: "
                      f"{'MATCHES the saved episode' if match else 'DOES NOT match the saved episode'}")
                print(f"  start  {res['start_sequence']}  score {res['initial_score']:.4f}  "
                      f"flank GT {flank_gt_fraction(res['start_sequence']):.3f}")
                print(f"  final  {res['final_sequence']}  score {res['final_score']:.4f}  "
                      f"flank GT {flank_gt_fraction(res['final_sequence']):.3f}")
                print(f"  accepted edits: {res['steps'] - 1}, loop stopped after step {res['steps']}")
                if args.out:
                    res['trace'].to_csv(args.out, index=False)
                    print(f"  trace written to {args.out}")
                else:
                    print(res['trace'].to_string(index=False))
                return
            draw()
    print("episode not found")


if __name__ == '__main__':
    main()
