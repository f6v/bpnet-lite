"""Generic BED / narrowPeak handling, locus centres and chromosome-edge filtering.

Nothing here depends on torch. The ChromBPNet data pipeline and the GC-matched
negative generator both use these functions.
"""

import os

import numpy
import pandas


BED10_COLUMNS = [
	"chrom",
	"start",
	"end",
	"name",
	"score",
	"strand",
	"signal",
	"pvalue",
	"qvalue",
	"summit",
]


def read_bed10(path, ncols=10):
	"""Read a narrowPeak-style BED file (plain or gzipped) with at least `ncols` columns.

	Columns beyond `ncols` are dropped. Chromosome, name and strand are kept as
	strings; start, end and summit are int64.
	"""
	path = str(path)
	if not os.path.exists(path):
		raise FileNotFoundError(path)
	df = pandas.read_csv(
		path,
		sep="\t",
		header=None,
		dtype={0: str, 3: str, 5: str},
		keep_default_na=False,
		na_values=[],
		low_memory=False,
	)
	if df.shape[1] < ncols:
		raise ValueError(f"{path}: expected at least {ncols} columns, found {df.shape[1]}")
	df = df.iloc[:, :ncols].copy()
	df.columns = BED10_COLUMNS[:ncols]
	for column in ("start", "end"):
		df[column] = pandas.to_numeric(df[column]).astype(numpy.int64)
	if "summit" in df.columns:
		df["summit"] = pandas.to_numeric(df["summit"]).astype(numpy.int64)
	return df


def centres(df, mode, summit_offset=None):
	"""Integer locus centres for a BED10 DataFrame.

	mode='midpoint': start + (end - start) // 2, the centre of the region.
	mode='summit': start + summit, the peak summit. `summit_offset`, if given,
		replaces the summit column with one constant offset.
	"""
	if mode == "midpoint":
		return (
			df["start"].to_numpy(dtype=numpy.int64)
			+ (df["end"].to_numpy(dtype=numpy.int64) - df["start"].to_numpy(dtype=numpy.int64)) // 2
		)
	if mode == "summit":
		if summit_offset is not None:
			summit = numpy.full(len(df), int(summit_offset), dtype=numpy.int64)
		else:
			if "summit" not in df.columns:
				raise ValueError("summit centring requires a 10-column BED")
			summit = df["summit"].to_numpy(dtype=numpy.int64)
		return df["start"].to_numpy(dtype=numpy.int64) + summit
	raise ValueError(f"unknown centre mode: {mode}")


def filter_chroms(df, chroms):
	"""Rows of `df` whose chromosome is in `chroms`, with the index reset."""
	chroms = set(str(chrom) for chrom in chroms)
	mask = df["chrom"].astype(str).isin(chroms).to_numpy()
	return df.loc[mask].reset_index(drop=True)


def edge_filter_mask(df, locus_centres, chrom_sizes, half_width, strict_end):
	"""Boolean mask of loci whose window [centre - half_width, centre + half_width] fits on the chromosome.

	Loci on chromosomes missing from `chrom_sizes` are dropped. With `strict_end`
	the right edge must lie strictly inside the chromosome.
	"""
	sizes = numpy.zeros(len(df), dtype=numpy.int64)
	chroms = df["chrom"].astype(str).to_numpy()
	found = numpy.zeros(len(df), dtype=bool)
	for index, chrom in enumerate(chroms):
		size = chrom_sizes.get(chrom)
		if size is not None:
			sizes[index] = size
			found[index] = True
	left = locus_centres - int(half_width)
	right = locus_centres + int(half_width)
	if strict_end:
		keep = found & (left >= 0) & (right < sizes)
	else:
		keep = found & (left >= 0) & (right <= sizes)
	return keep


def edge_filter(df, locus_centres, chrom_sizes, half_width, strict_end):
	"""Drop loci too close to a chromosome edge (see `edge_filter_mask`).

	Returns (filtered DataFrame with the index reset, filtered int64 centres, keep mask).
	"""
	keep = edge_filter_mask(df, locus_centres, chrom_sizes, half_width, strict_end)
	sub = df.loc[keep].reset_index(drop=True)
	return sub, numpy.asarray(locus_centres)[keep].astype(numpy.int64), keep
