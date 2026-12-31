"""GC-matched non-peak regions for ChromBPNet (official recipe, pure python and numpy).

Reimplements the official pipeline without bedtools or matplotlib:

- get_gc_content.py: GC of each peak window (summit centred, in_window wide)
- get_genomewide_gc: GC of every genome-wide window of width in_window, one every `stride` bp
- bedtools intersect -v: windows sharing at least 1 bp with an exclusion interval are dropped
- get_gc_matched_negatives.py main(): GC-matched sampling of negatives, one split at a time

The random number stream is that of random.Random(random_state), which is the
stream the official random.seed(seed) plus module-level random calls produce.
The matching code consumes it in the same order.
"""

import gzip
import random

import numpy
import pandas
import pyfaidx

from .regions import read_bed10


_SPLITS = ("train", "valid", "test")
_MAX_GC_WALK = 1000000


def _open_text(path):
	if str(path).endswith(".gz"):
		return gzip.open(path, "rt")
	return open(path, "r")


def _read_exclusion(path):
	"""Yield (chrom, start, end) for each interval of a BED file (plain or gzipped).

	Blank lines and comment, track and browser lines are skipped.
	"""
	with _open_text(path) as handle:
		for line in handle:
			if not line.strip() or line.startswith(("#", "track", "browser")):
				continue
			tokens = line.rstrip("\r\n").split("\t")
			if len(tokens) < 3:
				raise ValueError("exclusion file {} has a line with fewer than 3 columns".format(path))
			yield tokens[0], int(tokens[1]), int(tokens[2])


def _merge_intervals(intervals):
	"""Sort half-open (start, end) pairs and merge the overlapping ones.

	Returns two sorted, disjoint int64 arrays of starts and ends.
	"""
	merged_starts = []
	merged_ends = []
	for start, end in sorted((start, end) for start, end in intervals if end > start):
		if merged_ends and start <= merged_ends[-1]:
			if end > merged_ends[-1]:
				merged_ends[-1] = end
		else:
			merged_starts.append(start)
			merged_ends.append(end)
	return numpy.array(merged_starts, dtype=numpy.int64), numpy.array(merged_ends, dtype=numpy.int64)


def _overlaps_any(starts, ends, merged_starts, merged_ends):
	"""For each half-open [start, end), True if it shares at least 1 bp with a merged interval."""
	hit = numpy.zeros(starts.shape, dtype=bool)
	if merged_starts.size == 0 or starts.size == 0:
		return hit
	# the first merged interval ending after `start` is the only one that can overlap it
	next_index = numpy.searchsorted(merged_ends, starts, side="right")
	in_range = next_index < merged_starts.size
	hit[in_range] = merged_starts[next_index[in_range]] < ends[in_range]
	return hit


def _gc_prefix_counts(sequence):
	"""Cumulative G+C count of an upper-cased sequence: prefix[i] is the count in sequence[:i]."""
	codes = numpy.frombuffer(sequence.encode("ascii"), dtype=numpy.uint8)
	is_gc = ((codes == ord("C")) | (codes == ord("G"))).astype(numpy.int32)
	prefix = numpy.zeros(codes.shape[0] + 1, dtype=numpy.int32)
	numpy.cumsum(is_gc, out=prefix[1:])
	return prefix


def _scale_gc(random_generator, gc_fraction):
	"""Official scale_gc step: move the GC fraction by +/-0.01 and keep it inside (0, 1)."""
	if random_generator.random() > 0.5:
		gc_fraction += 0.01
	else:
		gc_fraction -= 0.01
	gc_fraction = round(gc_fraction, 2)
	if gc_fraction <= 0:
		gc_fraction += 0.01
	if gc_fraction >= 1:
		gc_fraction -= 0.01
	if not (0 <= gc_fraction <= 1):
		raise AssertionError("GC fraction left [0, 1]: {}".format(gc_fraction))
	return gc_fraction


def _ensure_used(used, taken, gc_value):
	if gc_value not in used:
		used[gc_value] = []
		taken[gc_value] = set()


def _adjust_gc(random_generator, negatives_by_gc, used, taken, gc_value):
	"""Official adjust_gc step: walk to a neighbouring GC value that still has unused candidates."""
	_ensure_used(used, taken, gc_value)
	steps = 0
	while (gc_value not in negatives_by_gc) or (len(used[gc_value]) >= len(negatives_by_gc[gc_value])):
		gc_value = _scale_gc(random_generator, gc_value)
		_ensure_used(used, taken, gc_value)
		steps += 1
		if steps > _MAX_GC_WALK:
			raise RuntimeError("no GC bin with unused candidates found near GC {}".format(gc_value))
	return gc_value


def make_gc_matched_negatives(peaks, sequences, training_chroms, validation_chroms, test_chroms=(),
	exclusion_lists=(), in_window=2114, stride=1000, ratio=2, random_state=1234, output=None, verbose=False):
	"""Sample GC-matched non-peak windows for each peak.

	Returns a pandas DataFrame with 10 narrowPeak-style columns: chrom, start, end, four
	placeholder ".", and the summit (in_window // 2). It is also written, tab-separated and
	without header, to `output` if given.
	"""
	if in_window % 2 != 0:
		raise ValueError("in_window must be even (official pipeline asserts this)")
	if stride < 1:
		raise ValueError("stride must be >= 1")
	half = in_window // 2

	split_of = {}
	for split, chrom_names in (("train", training_chroms), ("valid", validation_chroms), ("test", test_chroms)):
		for chrom in chrom_names:
			split_of.setdefault(chrom, split)

	fasta = pyfaidx.Fasta(sequences, as_raw=True, rebuild=False)
	lengths = {chrom: len(fasta[chrom]) for chrom in fasta.keys()}

	peak_table = read_bed10(peaks)
	peak_chroms = peak_table["chrom"].tolist()
	peak_starts = peak_table["start"].to_numpy(dtype=numpy.int64).tolist()
	peak_ends = peak_table["end"].to_numpy(dtype=numpy.int64).tolist()
	peak_summits = (peak_table["start"].to_numpy(dtype=numpy.int64)
		+ peak_table["summit"].to_numpy(dtype=numpy.int64)).tolist()

	# exclusion intervals per chromosome: the exclusion lists plus every peak, slopped by half the window
	excluded = {}
	for path in exclusion_lists:
		for chrom, start, end in _read_exclusion(path):
			if chrom in lengths:
				excluded.setdefault(chrom, []).append((start, end))
	for chrom, start, end in zip(peak_chroms, peak_starts, peak_ends):
		if chrom in lengths:
			excluded.setdefault(chrom, []).append((max(0, start - half), min(lengths[chrom], end + half)))

	peak_rows_by_chrom = {}
	for peak_index, chrom in enumerate(peak_chroms):
		if chrom in lengths:
			peak_rows_by_chrom.setdefault(chrom, []).append(peak_index)

	# GC fraction of a window with `count` G/C bases, rounded as in the official code
	gc_table = [round(count / in_window, 2) for count in range(in_window + 1)]
	gc_table_np = numpy.array(gc_table, dtype=numpy.float64)

	peak_gc = [None] * len(peak_chroms)
	candidate_bins = {split: {} for split in _SPLITS}   # split -> gc -> [(chrom, start, end)] in genome order

	# one chromosome at a time, in FASTA order as in the official genome-wide bin file
	for chrom in fasta.keys():
		length = lengths[chrom]
		split = split_of.get(chrom)
		peak_rows = peak_rows_by_chrom.get(chrom, [])
		if split is None and not peak_rows:
			continue
		sequence = str(fasta[chrom][:]).upper()
		if len(sequence) != length:
			raise ValueError("sequence length mismatch for {}".format(chrom))
		prefix = _gc_prefix_counts(sequence)

		# step 1: peak windows, summit centred; skipped when the window leaves the chromosome
		for peak_index in peak_rows:
			window_start = peak_summits[peak_index] - half
			window_end = window_start + in_window
			if window_start < 0 or window_end > length:
				continue
			peak_gc[peak_index] = gc_table[int(prefix[window_end] - prefix[window_start])]

		# step 2: genome-wide candidate windows. The official loop over range(div*stride, len-rem, stride)
		# writes the windows starting at 0, stride, ... below len - width, which is range(0, len - width, stride).
		# Their G+C counts come from the prefix sums.
		if split is not None:
			starts = numpy.arange(0, length - in_window, stride, dtype=numpy.int64)
			ends = starts + in_window
			window_counts = prefix[ends] - prefix[starts]
			window_gc = gc_table_np[window_counts].tolist()

			# step 3: drop windows sharing at least 1 bp with an exclusion interval (bedtools intersect -v)
			merged_starts, merged_ends = _merge_intervals(excluded.get(chrom, []))
			keep = numpy.nonzero(~_overlaps_any(starts, ends, merged_starts, merged_ends))[0]
			kept_starts = starts[keep].tolist()
			bucket = candidate_bins[split]
			for start, gc_value in zip(kept_starts, [window_gc[index] for index in keep.tolist()]):
				bucket.setdefault(gc_value, []).append((chrom, start, start + in_window))

	# step 4: GC-matched sampling, as in the official main()
	random_generator = random.Random(random_state)

	# peaks mapped to their splits, in file order; peaks outside every split are ignored
	requests = []   # (split, gc value) per peak, in file order
	requested = {split: 0 for split in _SPLITS}
	for chrom, gc_value in zip(peak_chroms, peak_gc):
		if gc_value is None:
			continue
		split = split_of.get(chrom)
		if split is None:
			continue
		requests.append((split, gc_value))
		requested[split] += 1 if split == "test" else ratio

	# guard against the official infinite loop: not enough candidate windows for a split
	for split in _SPLITS:
		available = sum(len(candidates) for candidates in candidate_bins[split].values())
		if requested[split] > available:
			raise ValueError("split '{}' needs {} negatives but only {} candidate bins exist "
				"(lower ratio, or check the chromosome split and exclusions)".format(
					split, requested[split], available))

	used = {split: {} for split in _SPLITS}    # split -> gc -> drawn candidate indices
	taken = {split: {} for split in _SPLITS}   # split -> gc -> the same indices as a set (membership)
	records = []
	for split, gc_value in requests:
		negatives_by_gc = candidate_bins[split]
		split_used = used[split]
		split_taken = taken[split]
		n_repeats = 1 if split == "test" else ratio
		for _repeat in range(n_repeats):
			current_gc = _adjust_gc(random_generator, negatives_by_gc, split_used, split_taken, gc_value)
			n_candidates = len(negatives_by_gc[current_gc])
			candidate_index = random_generator.randint(0, n_candidates - 1)
			while candidate_index in split_taken[current_gc]:
				current_gc = _adjust_gc(random_generator, negatives_by_gc, split_used, split_taken, current_gc)
				n_candidates = len(negatives_by_gc[current_gc])
				candidate_index = random_generator.randint(0, n_candidates - 1)
			split_used[current_gc].append(candidate_index)
			split_taken[current_gc].add(candidate_index)
			neg_chrom, neg_start, neg_end = negatives_by_gc[current_gc][candidate_index]
			records.append([neg_chrom, neg_start, neg_end, ".", ".", ".", ".", ".", ".", half])

	result = pandas.DataFrame(records, columns=list(range(10)))
	if output is not None:
		result.to_csv(output, sep="\t", header=False, index=False)
	if verbose:
		print("peaks read: {}, peaks with a valid window: {}, matched peaks: {}".format(
			len(peak_chroms), sum(gc_value is not None for gc_value in peak_gc), len(requests)))
		for split in _SPLITS:
			print("{}: candidate bins {}, negatives requested {}".format(
				split, sum(len(candidates) for candidates in candidate_bins[split].values()), requested[split]))
		print("negatives written: {}".format(len(records)))
	return result
