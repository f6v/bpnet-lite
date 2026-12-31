"""Sequence and bigWig window extraction for ChromBPNet training.

A window is a fixed-width stretch of sequence, stored as uint8 base indices
(A=0, C=1, G=2, T=3, anything else=4), together with the matching bigWig counts.
Windows are centred on loci and can be widened by a jitter on each side.
"""

from dataclasses import dataclass

import numpy
import pandas
import pyfaidx
import torch

from .regions import edge_filter_mask


IN_WINDOW = 2114
OUT_WINDOW = 1000

# byte value -> base index; A/C/G/T in either case map to 0..3, everything else to 4 (unknown)
_BASE_INDEX_TABLE = numpy.full(256, 4, dtype=numpy.uint8)
for base, index in (("A", 0), ("C", 1), ("G", 2), ("T", 3)):
	_BASE_INDEX_TABLE[ord(base)] = index
	_BASE_INDEX_TABLE[ord(base.lower())] = index


def open_genome(path):
	"""Open an indexed FASTA file with upper-cased sequence (the index is not rebuilt)."""
	return pyfaidx.Fasta(str(path), sequence_always_upper=True, rebuild=False)


def genome_lengths(genome):
	"""Dict of chromosome name -> length for an opened FASTA."""
	return {str(chrom): len(genome[str(chrom)]) for chrom in genome.keys()}


def cropped_outputs(model, X):
	"""Run a BPNet and return (profile logits [B, OUT_WINDOW], log-counts [B, 1]).

	The profile is centre-cropped to OUT_WINDOW when the model predicts a wider
	profile, as the bias model does for the 2114-bp input.
	"""
	profile, logcounts = model(X)
	profile = profile[:, 0, :]
	n_positions = profile.shape[-1]
	if n_positions != OUT_WINDOW:
		margin = (n_positions - OUT_WINDOW) // 2
		profile = profile[:, margin : margin + OUT_WINDOW]
	return profile, logcounts.reshape(-1, 1)


def one_hot_from_indices(indices, device=None, dtype=torch.float32):
	"""Convert uint8 base indices [B, L] (4 = unknown) to a float one-hot tensor [B, 4, L]."""
	index_tensor = torch.as_tensor(indices, dtype=torch.int64, device=device)
	if index_tensor.ndim == 2:
		one_hot = torch.nn.functional.one_hot(index_tensor, num_classes=5)[..., :4]
		one_hot = one_hot.permute(0, 2, 1).contiguous()
		return one_hot.to(dtype)
	raise ValueError("expected 2-D indices")


@dataclass
class WindowData:
	"""A set of equally sized sequence windows and their count windows.

	bases: uint8 [N, in_len] base indices. counts: float32 [N, out_len] bigWig values.
	"""

	bases: numpy.ndarray
	counts: numpy.ndarray

	@property
	def n(self):
		return int(self.bases.shape[0])

	def __len__(self):
		return self.n

	def subset(self, indices):
		return WindowData(self.bases[indices], self.counts[indices])


def read_sequence_windows(genome, chroms, starts, ends):
	"""uint8 base indices [N, width] for the genomic intervals [start, end) on each chromosome."""
	n_windows = len(chroms)
	if n_windows == 0:
		return numpy.empty((0, 0), dtype=numpy.uint8)
	width = int(ends[0] - starts[0])
	out = numpy.empty((n_windows, width), dtype=numpy.uint8)
	for index in range(n_windows):
		seq = str(genome[str(chroms[index])][int(starts[index]) : int(ends[index])])
		if len(seq) != width:
			raise ValueError(
				f"sequence read length {len(seq)} != {width} at {chroms[index]}:{starts[index]}-{ends[index]}"
			)
		out[index] = _BASE_INDEX_TABLE[numpy.frombuffer(seq.encode("ascii"), dtype=numpy.uint8)]
	return out


def _bigwig_chrom_lengths(bigwig):
	chroms = bigwig.chroms()
	if not chroms:
		raise ValueError("bigWig has no chromosomes")
	return dict(chroms)


def _check_bigwig_region(chrom_lengths, chrom, start, end):
	if chrom not in chrom_lengths:
		first = list(chrom_lengths)[:5]
		raise ValueError(
			f"chromosome {chrom!r} not present in bigWig (first chromosomes: {first}); "
			f"region {chrom}:{start}-{end}"
		)
	if start < 0 or end > chrom_lengths[chrom] or end <= start:
		raise ValueError(
			f"bigWig window out of range: {chrom}:{start}-{end} "
			f"(chromosome length {chrom_lengths[chrom]})"
		)


def read_bigwig_windows(bigwig, chroms, starts, ends):
	"""float32 bigWig values [N, width] for the intervals [start, end); NaN becomes 0."""
	n_windows = len(chroms)
	if n_windows == 0:
		return numpy.empty((0, 0), dtype=numpy.float32)
	width = int(ends[0] - starts[0])
	out = numpy.empty((n_windows, width), dtype=numpy.float32)
	chrom_lengths = _bigwig_chrom_lengths(bigwig)
	for index in range(n_windows):
		chrom, start, end = str(chroms[index]), int(starts[index]), int(ends[index])
		_check_bigwig_region(chrom_lengths, chrom, start, end)
		try:
			values = bigwig.values(chrom, start, end, numpy=True)
		except Exception as err:
			raise RuntimeError(f"bigWig read failed at {chrom}:{start}-{end}: {err}") from err
		values = numpy.nan_to_num(numpy.asarray(values, dtype=numpy.float32), nan=0.0)
		if len(values) != width:
			raise ValueError(
				f"bigWig read length {len(values)} != {width} at {chrom}:{start}-{end}"
			)
		out[index] = values
	return out


def read_window_sums(bigwig, chroms, locus_centres, width):
	"""Sum of bigWig values in windows of `width` bp centred on each locus (float64)."""
	n_windows = len(chroms)
	out = numpy.zeros(n_windows, dtype=numpy.float64)
	half = int(width) // 2
	last = int(width) - half
	chrom_lengths = _bigwig_chrom_lengths(bigwig) if n_windows else {}
	for index in range(n_windows):
		centre = int(locus_centres[index])
		chrom, start, end = str(chroms[index]), centre - half, centre + last
		_check_bigwig_region(chrom_lengths, chrom, start, end)
		try:
			values = bigwig.values(chrom, start, end, numpy=True)
		except Exception as err:
			raise RuntimeError(f"bigWig read failed at {chrom}:{start}-{end}: {err}") from err
		out[index] = float(numpy.nansum(numpy.asarray(values, dtype=numpy.float64)))
	return out


def load_windows(
	genome,
	bigwig,
	chroms,
	locus_centres,
	in_window,
	out_window,
	jitter=0,
	strict_end=False,
	chrom_sizes=None,
):
	"""Load sequence and count windows around loci.

	The sequence window is `in_window` bp and the count window `out_window` bp, both
	centred on the locus and widened by `jitter` on each side. If `chrom_sizes` is
	given, loci whose windows leave the chromosome are dropped first.

	Returns (WindowData, keep mask over the input loci).
	"""
	chroms = numpy.asarray(chroms, dtype=object)
	locus_centres = numpy.asarray(locus_centres, dtype=numpy.int64)
	jitter = int(jitter)
	half_in = int(in_window) // 2 + jitter
	half_out = int(out_window) // 2 + jitter
	extra_in = int(in_window) % 2
	extra_out = int(out_window) % 2
	if chrom_sizes is not None:
		keep = edge_filter_mask(
			pandas.DataFrame({"chrom": chroms}),
			locus_centres,
			chrom_sizes,
			half_in,
			strict_end,
		)
		chroms = chroms[keep]
		locus_centres = locus_centres[keep]
	else:
		keep = numpy.ones(len(chroms), dtype=bool)
	n_windows = len(chroms)
	bases = numpy.empty((n_windows, int(in_window) + 2 * jitter), dtype=numpy.uint8)
	counts = numpy.empty((n_windows, int(out_window) + 2 * jitter), dtype=numpy.float32)
	if n_windows:
		in_starts = locus_centres - half_in
		in_ends = locus_centres + half_in + extra_in
		out_starts = locus_centres - half_out
		out_ends = locus_centres + half_out + extra_out
		bases = read_sequence_windows(genome, chroms, in_starts, in_ends)
		counts = read_bigwig_windows(bigwig, chroms, out_starts, out_ends)
	return WindowData(bases=bases, counts=counts), keep
