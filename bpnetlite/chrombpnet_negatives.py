"""GC-matched non-peak generator for ChromBPNet (official recipe, pure python/numpy).

Re-implements the official pipeline without bedtools or matplotlib:

- get_gc_content.py                  -> GC of each peak window (summit centred, in_window wide)
- get_genomewide_gc (helpers)        -> GC of every genome-wide bin of width in_window, stride `stride`
- bedtools intersect -v              -> bins that share >= 1 bp with an exclusion interval are dropped
- get_gc_matched_negatives.py::main  -> GC-matched sampling of negatives, one split at a time

The random number stream is that of `random.Random(random_state)`, which is the stream the official
`random.seed(seed)` + module-level `random` calls produce. The matching code consumes it in the same order.
"""

import gzip
import random

import numpy
import pandas
import pyfaidx


_SPLITS = ("train", "valid", "test")
_SUMMIT_COLUMN = 9
_MAX_GC_WALK = 1000000


def _open_text(path):
	if str(path).endswith(".gz"):
		return gzip.open(path, "rt")
	return open(path, "r")


def _read_exclusion(path):
	"""Yield (chrom, start, end) from the first three columns of a bed file (plain or .gz)."""
	with _open_text(path) as handle:
		for line in handle:
			if not line.strip() or line.startswith(("#", "track", "browser")):
				continue
			tokens = line.rstrip("\r\n").split("\t")
			if len(tokens) < 3:
				raise ValueError("exclusion file {} has a line with fewer than 3 columns".format(path))
			yield tokens[0], int(tokens[1]), int(tokens[2])


def _read_peaks(path):
	peaks = pandas.read_csv(path, header=None, sep="\t", dtype={0: str})
	if peaks.shape[1] < 10:
		raise ValueError("peaks file {} needs at least 10 narrowPeak columns".format(path))
	return peaks


def _merge_intervals(intervals):
	"""Sort and merge half-open (start, end) pairs. Returns two sorted, disjoint int64 arrays."""
	merged_s = []
	merged_e = []
	for s, e in sorted((s, e) for s, e in intervals if e > s):
		if merged_e and s <= merged_e[-1]:
			if e > merged_e[-1]:
				merged_e[-1] = e
		else:
			merged_s.append(s)
			merged_e.append(e)
	return numpy.array(merged_s, dtype=numpy.int64), numpy.array(merged_e, dtype=numpy.int64)


def _overlaps_any(starts, ends, merged_s, merged_e):
	"""For each half-open [starts, ends), True if it shares at least 1 bp with a merged interval."""
	hit = numpy.zeros(starts.shape, dtype=bool)
	if merged_s.size == 0 or starts.size == 0:
		return hit
	# first merged interval whose end is > start; intervals are disjoint, so only it can overlap
	idx = numpy.searchsorted(merged_e, starts, side="right")
	ok = idx < merged_s.size
	hit[ok] = merged_s[idx[ok]] < ends[ok]
	return hit


def _gc_prefix_counts(seq):
	"""Cumulative G+C count over an upper-cased sequence: prefix[i] = count of G/C in seq[:i]."""
	codes = numpy.frombuffer(seq.encode("ascii"), dtype=numpy.uint8)
	is_gc = ((codes == ord("C")) | (codes == ord("G"))).astype(numpy.int32)
	prefix = numpy.zeros(codes.shape[0] + 1, dtype=numpy.int32)
	numpy.cumsum(is_gc, out=prefix[1:])
	return prefix


def _scale_gc(rng, cur_gc):
	"""Port of official scale_gc: move the GC fraction by +/-0.01 and keep it inside (0, 1)."""
	if rng.random() > 0.5:
		cur_gc += 0.01
	else:
		cur_gc -= 0.01
	cur_gc = round(cur_gc, 2)
	if cur_gc <= 0:
		cur_gc += 0.01
	if cur_gc >= 1:
		cur_gc -= 0.01
	if not (0 <= cur_gc <= 1):
		raise AssertionError("GC fraction left [0, 1]: {}".format(cur_gc))
	return cur_gc


def _ensure_used(used, taken, gc):
	if gc not in used:
		used[gc] = []
		taken[gc] = set()


def _adjust_gc(rng, negatives, used, taken, cur_gc):
	"""Port of official adjust_gc: walk to a neighbouring GC value that still has unused candidates."""
	_ensure_used(used, taken, cur_gc)
	steps = 0
	while (cur_gc not in negatives) or (len(used[cur_gc]) >= len(negatives[cur_gc])):
		cur_gc = _scale_gc(rng, cur_gc)
		_ensure_used(used, taken, cur_gc)
		steps += 1
		if steps > _MAX_GC_WALK:
			raise RuntimeError("no GC bin with unused candidates found near GC {}".format(cur_gc))
	return cur_gc


def make_gc_matched_negatives(peaks, sequences, training_chroms, validation_chroms, test_chroms=(),
	exclusion_lists=(), in_window=2114, stride=1000, ratio=2, random_state=1234, output=None, verbose=False):
	"""Returns a pandas DataFrame with 10 narrowPeak-style columns:
	chrom, start, end, ".", ".", ".", ".", ".", ".", in_window // 2   (and writes it tab-separated, no header, to `output` if given)."""
	if in_window % 2 != 0:
		raise ValueError("in_window must be even (official pipeline asserts this)")
	if stride < 1:
		raise ValueError("stride must be >= 1")
	half = in_window // 2

	split_of = {}
	for split, names in (("train", training_chroms), ("valid", validation_chroms), ("test", test_chroms)):
		for name in names:
			split_of.setdefault(name, split)

	fasta = pyfaidx.Fasta(sequences, as_raw=True, rebuild=False)
	lengths = {name: len(fasta[name]) for name in fasta.keys()}

	peak_table = _read_peaks(peaks)
	peak_chroms = peak_table[0].tolist()
	peak_starts = peak_table[1].to_numpy(dtype=numpy.int64).tolist()
	peak_ends = peak_table[2].to_numpy(dtype=numpy.int64).tolist()
	peak_summits = (peak_table[1].to_numpy(dtype=numpy.int64)
		+ peak_table[_SUMMIT_COLUMN].to_numpy(dtype=numpy.int64)).tolist()

	# exclusion intervals per chromosome: the exclusion lists plus every peak slopped by half the window
	excluded = {}
	for path in exclusion_lists:
		for chrom, s, e in _read_exclusion(path):
			if chrom in lengths:
				excluded.setdefault(chrom, []).append((s, e))
	for chrom, s, e in zip(peak_chroms, peak_starts, peak_ends):
		if chrom in lengths:
			excluded.setdefault(chrom, []).append((max(0, s - half), min(lengths[chrom], e + half)))

	peak_rows_by_chrom = {}
	for i, chrom in enumerate(peak_chroms):
		if chrom in lengths:
			peak_rows_by_chrom.setdefault(chrom, []).append(i)

	# GC fraction of a window with `count` G/C bases; python round, as in the official code
	gc_table = [round(c / in_window, 2) for c in range(in_window + 1)]
	gc_table_np = numpy.array(gc_table, dtype=numpy.float64)

	peak_gc = [None] * len(peak_chroms)
	bins = {split: {} for split in _SPLITS}   # split -> gc -> [(chrom, start, end)] in genome order

	# one chromosome at a time; fasta order, as in the official genome-wide bin file
	for chrom in fasta.keys():
		length = lengths[chrom]
		split = split_of.get(chrom)
		rows = peak_rows_by_chrom.get(chrom, [])
		if split is None and not rows:
			continue
		seq = str(fasta[chrom][:]).upper()
		if len(seq) != length:
			raise ValueError("sequence length mismatch for {}".format(chrom))
		prefix = _gc_prefix_counts(seq)

		# Step 1: peak windows, summit centred; skipped when the window leaves the chromosome
		for i in rows:
			s = peak_summits[i] - half
			e = s + in_window
			if s < 0 or e > length:
				continue
			peak_gc[i] = gc_table[int(prefix[e] - prefix[s])]

		# Step 2: genome-wide bins. The official loop over range(div*stride, len-rem, stride) writes bin
		# [i - div*stride, i - div*stride + width), i.e. starts b = 0, stride, ... with b < len - width,
		# which is exactly range(0, len - width, stride). Its running sum is the exact G/C count of
		# [b, b + width), so prefix sums give the same counts.
		if split is not None:
			starts = numpy.arange(0, length - in_window, stride, dtype=numpy.int64)
			ends = starts + in_window
			counts = prefix[ends] - prefix[starts]
			gcs = gc_table_np[counts].tolist()

			# Step 3: drop bins sharing >= 1 bp with an exclusion interval (bedtools intersect -v)
			merged_s, merged_e = _merge_intervals(excluded.get(chrom, []))
			keep = numpy.nonzero(~_overlaps_any(starts, ends, merged_s, merged_e))[0]
			kept_starts = starts[keep].tolist()
			bucket = bins[split]
			for b, gc in zip(kept_starts, [gcs[k] for k in keep.tolist()]):
				bucket.setdefault(gc, []).append((chrom, b, b + in_window))

	# Step 4: GC-matched sampling, a port of the official main()
	rng = random.Random(random_state)

	# remap peaks to splits (file order); peaks on chromosomes outside all splits are ignored
	requests = []   # (split, gc value) per peak, in file order
	requested = {split: 0 for split in _SPLITS}
	for chrom, gc in zip(peak_chroms, peak_gc):
		if gc is None:
			continue
		split = split_of.get(chrom)
		if split is None:
			continue
		requests.append((split, gc))
		requested[split] += 1 if split == "test" else ratio

	# guard against the official infinite loop: not enough candidate bins for a split
	for split in _SPLITS:
		available = sum(len(v) for v in bins[split].values())
		if requested[split] > available:
			raise ValueError("split '{}' needs {} negatives but only {} candidate bins exist "
				"(lower ratio, or check the chromosome split and exclusions)".format(
					split, requested[split], available))

	used = {split: {} for split in _SPLITS}    # split -> gc -> drawn candidate indices
	taken = {split: {} for split in _SPLITS}   # split -> gc -> set of the same indices (membership)
	records = []
	for split, gc_value in requests:
		negatives = bins[split]
		split_used = used[split]
		split_taken = taken[split]
		n_rep = 1 if split == "test" else ratio
		for _ in range(n_rep):
			cur_gc = _adjust_gc(rng, negatives, split_used, split_taken, gc_value)
			num_candidates = len(negatives[cur_gc])
			rand_neg_index = rng.randint(0, num_candidates - 1)
			while rand_neg_index in split_taken[cur_gc]:
				cur_gc = _adjust_gc(rng, negatives, split_used, split_taken, cur_gc)
				num_candidates = len(negatives[cur_gc])
				rand_neg_index = rng.randint(0, num_candidates - 1)
			split_used[cur_gc].append(rand_neg_index)
			split_taken[cur_gc].add(rand_neg_index)
			neg_chrom, neg_start, neg_end = negatives[cur_gc][rand_neg_index]
			records.append([neg_chrom, neg_start, neg_end, ".", ".", ".", ".", ".", ".", half])

	result = pandas.DataFrame(records, columns=list(range(10)))
	if output is not None:
		result.to_csv(output, sep="\t", header=False, index=False)
	if verbose:
		print("peaks read: {}, peaks with a valid window: {}, matched peaks: {}".format(
			len(peak_chroms), sum(g is not None for g in peak_gc), len(requests)))
		for split in _SPLITS:
			print("{}: candidate bins {}, negatives requested {}".format(
				split, sum(len(v) for v in bins[split].values()), requested[split]))
		print("negatives written: {}".format(len(records)))
	return result
