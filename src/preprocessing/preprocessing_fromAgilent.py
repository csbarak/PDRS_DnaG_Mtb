import re
from typing import Optional, List

import os
from pathlib import Path
import pandas as pd


def filter_and_select(
	df: pd.DataFrame,
	id_col: str = "ID",
	value_col: str = "F488 Median",
) -> pd.DataFrame:
	"""
	Keep only the ID and F488 Median columns, then remove rows whose ID
	doesn't start with a triplet of A/C/T/G followed by an underscore.

	- Required final columns: ID, F488 Median
	- Row filter on ID: regex ^[ACTG]{3}_

	If the exact column "F488 Median" is missing but "F488 Median (Median)"
	exists, it will be used and renamed to "F488 Median".
	"""

	# Resolve value column if an alias exists
	resolved_value_col = value_col
	alias_col = "F488 Median (Median)"
	if value_col not in df.columns and alias_col in df.columns:
		resolved_value_col = alias_col

	# Validate required columns
	missing = [c for c in [id_col, resolved_value_col] if c not in df.columns]
	if missing:
		raise ValueError(
			f"Missing required columns: {missing}. Available columns: {list(df.columns)}"
		)

	# Keep only the two columns
	out = df[[id_col, resolved_value_col]].copy()

	# Filter rows: ID must match ^[ACTG]{3}_
	pattern = re.compile(r"^[ACTG]{3}_")
	mask = out[id_col].astype(str).str.match(pattern)
	out = out[mask].reset_index(drop=True)

	# Rename alias to the requested final name
	if resolved_value_col != value_col:
		out = out.rename(columns={resolved_value_col: value_col})

	return out


def attach_sequences(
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

	# Keep only relevant columns and deduplicate mapping by ID
	mapping = map_df[[m_seq_id_col, m_seq_col]].drop_duplicates(subset=[m_seq_id_col])

	merged = df.merge(mapping, how='left', left_on=id_col, right_on=m_seq_id_col)
	# Drop the mapping ID column if it duplicated the left one
	if m_seq_id_col != id_col and m_seq_id_col in merged.columns:
		merged = merged.drop(columns=[m_seq_id_col])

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


def process_csv(
	input_path: str,
	output_path: Optional[str] = None,
	output_name: Optional[str] = None,
	id_col: str = "ID",
	value_col: str = "F488 Median",
    seq_map_path: Optional[str] = None,
    seq_map_id_col: str = "ID",
    seq_map_seq_col: str = "Sequence",
    drop_unmatched_sequences: bool = False,
) -> Optional[pd.DataFrame]:
	"""Load a CSV, apply filter_and_select, and optionally save to output_path."""
	df = pd.read_csv(input_path)
	out = filter_and_select(df, id_col=id_col, value_col=value_col)
	# Attach sequences if mapping provided
	if seq_map_path:
		out = attach_sequences(
			out,
			seq_csv_path=seq_map_path,
			id_col=id_col,
			seq_id_col=seq_map_id_col,
			seq_col=seq_map_seq_col,
			drop_unmatched=drop_unmatched_sequences,
		)
	if output_path or output_name:
		in_path = Path(input_path)
		out_path = Path(output_path) if output_path else in_path.parent
		# When a name is provided, honor it; otherwise derive name
		if output_name:
			out_dir = out_path if (out_path.suffix.lower() != ".csv" or out_path.is_dir()) else out_path.parent
			out_dir.mkdir(parents=True, exist_ok=True)
			filename = output_name if output_name.lower().endswith('.csv') else f"{output_name}.csv"
			out_path = out_dir / filename
		else:
			# If a directory (or no .csv suffix), save inside it with auto name based on input file
			if out_path.suffix.lower() != ".csv" or out_path.is_dir():
				out_dir = out_path
				out_dir.mkdir(parents=True, exist_ok=True)
				out_path = out_dir / f"{in_path.stem}_filtered.csv"
			else:
				out_path.parent.mkdir(parents=True, exist_ok=True)
		out.to_csv(str(out_path), index=False)
		print(f"Saved processed data to: {out_path}")
		return None
	return out


def _infer_tag_from_path(p: Path) -> str:
	"""Infer an intensity tag from the file path (e.g., 500/600/700)."""
	s = str(p)
	# Look for standalone 3-digit numbers commonly used for intensity (500, 600, 700)
	m = re.search(r"(?<!\d)(500|600|700)(?!\d)", s)
	if m:
		return m.group(1)
	# Fallback: any 3-digit number
	m2 = re.search(r"(?<!\d)(\d{3})(?!\d)", s)
	if m2:
		return m2.group(1)
	# Last resort: stem
	return p.stem


def process_multi_csv(
	input_paths: List[str],
	output_path: Optional[str] = None,
	output_name: Optional[str] = None,
	id_col: str = "ID",
	value_col: str = "F488 Median",
	tags: Optional[List[str]] = None,
	seq_map_path: Optional[str] = None,
	seq_map_id_col: str = "ID",
	seq_map_seq_col: str = "Sequence",
	drop_unmatched_sequences: bool = False,
	drop_incomplete: bool = False,
) -> Optional[pd.DataFrame]:
	"""
	Combine multiple CSVs (each for a different intensity) into one wide table:
	columns: ID, Sequence, F488 Median_{tag} for each input.
	"""
	if tags and len(tags) != len(input_paths):
		raise ValueError("Length of tags must match number of input paths")

	merged: Optional[pd.DataFrame] = None
	all_tags: List[str] = []
	for i, in_path in enumerate(input_paths):
		p = Path(in_path)
		tag = tags[i] if tags else _infer_tag_from_path(p)
		all_tags.append(tag)
		df = pd.read_csv(in_path)
		filtered = filter_and_select(df, id_col=id_col, value_col=value_col)
		col_name = f"{value_col}_{tag}"
		filtered = filtered.rename(columns={value_col: col_name})
		if merged is None:
			merged = filtered
		else:
			merged = merged.merge(filtered, on=id_col, how='outer')

	if merged is None:
		raise ValueError("No input files provided for multi processing")

	# Attach sequences if mapping provided
	if seq_map_path:
		merged = attach_sequences(
			merged,
			seq_csv_path=seq_map_path,
			id_col=id_col,
			seq_id_col=seq_map_id_col,
			seq_col=seq_map_seq_col,
			drop_unmatched=drop_unmatched_sequences,
		)

	# Optionally drop rows missing any intensity value
	if drop_incomplete:
		intensity_cols = [f"{value_col}_{t}" for t in all_tags]
		merged = merged.dropna(subset=intensity_cols).reset_index(drop=True)

	# Reorder: ID, Sequence (if present), then intensity columns in input order
	cols = list(merged.columns)
	ordered = []
	if id_col in cols:
		ordered.append(id_col)
	if "Sequence" in cols:
		ordered.append("Sequence")
	for t in all_tags:
		c = f"{value_col}_{t}"
		if c in cols:
			ordered.append(c)
	# Add any remaining columns at the end
	for c in cols:
		if c not in ordered:
			ordered.append(c)
	merged = merged[ordered]

	if output_path or output_name:
		first = Path(input_paths[0])
		out_path = Path(output_path) if output_path else first.parent
		if output_name:
			out_dir = out_path if (out_path.suffix.lower() != ".csv" or out_path.is_dir()) else out_path.parent
			out_dir.mkdir(parents=True, exist_ok=True)
			filename = output_name if output_name.lower().endswith('.csv') else f"{output_name}.csv"
			out_path = out_dir / filename
		else:
			if out_path.suffix.lower() != ".csv" or out_path.is_dir():
				out_dir = out_path
				out_dir.mkdir(parents=True, exist_ok=True)
				tag_str = "_".join(all_tags)
				out_path = out_dir / f"{first.stem}_combined_{tag_str}.csv"
			else:
				out_path.parent.mkdir(parents=True, exist_ok=True)
		merged.to_csv(str(out_path), index=False)
		print(f"Saved combined processed data to: {out_path}")
		return None
	return merged


if __name__ == "__main__":
	import argparse

	parser = argparse.ArgumentParser(description="Preprocess: keep ID and F488 Median; filter by ^[ACTG]{3}_ on ID.")
	parser.add_argument("input", nargs="?", help="Path to input CSV file (single-file mode)")
	parser.add_argument("-o", "--output", help="Output path (file or directory). If directory, name is auto unless --output-name is provided.")
	parser.add_argument("--output-name", help="Explicit output filename (e.g., result.csv). Used with --output as a directory or alone (defaults to input's folder).")
	parser.add_argument("--id-col", default="ID", help="ID column name (default: ID)")
	parser.add_argument("--value-col", default="F488 Median", help="Value column name (default: F488 Median)")
	parser.add_argument("--seq-map", help="Path to sequence mapping CSV (e.g., data/seq_data/SequenceList.csv)")
	parser.add_argument("--seq-map-id-col", default="ID", help="ID column name in sequence mapping CSV (default: ID)")
	parser.add_argument("--seq-map-seq-col", default="Sequence", help="Sequence column name in mapping CSV (default: Sequence)")
	parser.add_argument("--drop-unmatched", action="store_true", help="Drop rows without a matched Sequence")
	# Multi-file mode
	parser.add_argument("--multi-input", action="append", help="Path to an input CSV (repeat this flag for multiple files)")
	parser.add_argument("--multi-tag", action="append", help="Tag for the corresponding --multi-input (e.g., 500). If omitted, will try to infer from the path.")
	parser.add_argument("--drop-incomplete", action="store_true", help="In multi mode, drop rows missing any intensity value")
	args = parser.parse_args()

	# If multi-input provided, use multi mode; elif single input provided; else run example
	if args.multi_input:
		process_multi_csv(
			args.multi_input,
			args.output,
			args.output_name,
			id_col=args.id_col,
			value_col=args.value_col,
			tags=args.multi_tag,
			seq_map_path=args.seq_map,
			seq_map_id_col=args.seq_map_id_col,
			seq_map_seq_col=args.seq_map_seq_col,
			drop_unmatched_sequences=args.drop_unmatched,
			drop_incomplete=args.drop_incomplete,
		)
	elif args.input:
		process_csv(
			args.input,
			args.output,
			args.output_name,
			id_col=args.id_col,
			value_col=args.value_col,
			seq_map_path=args.seq_map,
			seq_map_id_col=args.seq_map_id_col,
			seq_map_seq_col=args.seq_map_seq_col,
			drop_unmatched_sequences=args.drop_unmatched,
		)
	else:
		# Example run (no CLI args): saves to data/T7_NEW_DATA.csv inside 'data' folder
		# process_multi_csv(
		# 	[
		# 		r"data\me and Shankar Data from weitzman\258773010001\3rd PBM (+Control T7)\500_50\20250821_T7_Ms_Ec_Yp_5uMprotein_488_500_50_results_1-4.csv",
		# 		r"data\me and Shankar Data from weitzman\258773010001\3rd PBM (+Control T7)\600_60\20250821_T7_Ms_Ec_Yp_5uMprotein_488_600_60_results_1-4.csv",
		# 		r"data\me and Shankar Data from weitzman\258773010001\3rd PBM (+Control T7)\700_70\20250821_T7_Ms_Ec_Yp_5uMprotein_488_700_70_results_1-4.csv",
		# 	],
		# 	"data",
		# 	"T7_NEW_DATA_combined.csv",
		# 	id_col=args.id_col,
		# 	value_col=args.value_col,
		# 	tags=["500", "600", "700"],
		# 	seq_map_path=r"data\seq_data\SequenceList.csv",
		# 	seq_map_id_col="ProbeID",
		# 	seq_map_seq_col="Sequence",
		# 	drop_unmatched_sequences=False,
		# 	drop_incomplete=False,
		# )


        # Example: single-file (commented out; uncomment to use)
		process_csv(
			input_path=r"data\me and Shankar Data from weitzman\258773010001\3rd PBM (+Control T7)\500_50\20250821_T7_Ms_Ec_Yp_5uMprotein_488_500_50_results_4-4.csv",
			output_path="data",
			output_name="Yp_NEW_DATA_500_new.csv",
			id_col="ID",                         # or your input ID column
			value_col="F488 Median",             # or "F488 Median (Median)"
			seq_map_path=r"data\seq_data\SequenceList.csv",
			seq_map_id_col="ProbeID",            # mapping ID column (e.g., ProbeID)
			seq_map_seq_col="Sequence",          # mapping sequence column
			drop_unmatched_sequences=False,      # set True to drop rows without a matched sequence
		)

						
				# r"data\me and Shankar Data from weitzman\258773010001\1st PBM\600_60\20250820_Mt_Sa_Ft_Ba_5uMprotein_488_600_60_results_2-4- Sa.csv",
				# r"data\me and Shankar Data from weitzman\258773010001\1st PBM\700_70\20250820_Mt_Sa_Ft_Ba_5uMprotein_488_700_70_results_2-4 - Sa.csv",
