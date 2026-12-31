"""Epoch samplers for the official ChromBPNet recipe.

Unlike bpnetlite.io.PeakNegativeSampler, which draws peaks and negatives at
random at a fixed ratio, these samplers make one pass over the peaks per epoch
(every peak exactly once), draw a fresh without-replacement set of non-peak
negatives each epoch, reverse-complement exactly half of the examples, and
yield uint8 base indices instead of one-hot sequences. The one-hot encoding is
done by the training loop, one batch at a time.
"""

import numpy

from .windows import IN_WINDOW, OUT_WINDOW


_COMPLEMENT = numpy.array([3, 2, 1, 0, 4], dtype=numpy.uint8)


def sample_indices_without_replacement(n_items, n_sample, seed):
	"""Draw `n_sample` distinct indices from range(n_items) with numpy.random.RandomState(seed).

	Returns an empty int64 array when `n_sample` is not positive.
	"""
	if n_sample <= 0:
		return numpy.empty(0, dtype=numpy.int64)
	if n_sample > n_items:
		raise ValueError(f"cannot sample {n_sample} items without replacement from {n_items}")
	random_generator = numpy.random.RandomState(int(seed))
	return random_generator.choice(n_items, size=int(n_sample), replace=False).astype(numpy.int64)


def _epoch_descriptors(n_peaks, n_negatives, jitter, negative_ratio, random_generator):
	"""Descriptors of one official epoch: which example, its offset, and whether it is reverse-complemented.

	The epoch holds every peak plus `int(negative_ratio * n_peaks)` negatives drawn
	without replacement. Peaks get a random jitter offset in [-jitter, jitter] when
	`jitter > 0`; negatives are not jittered. Exactly half of the examples (rounded
	down) are reverse-complemented. The examples are shuffled.
	"""
	n_sampled_negatives = int(negative_ratio * n_peaks)
	if n_sampled_negatives > n_negatives:
		raise ValueError(
			f"cannot sample {n_sampled_negatives} negatives without replacement from {n_negatives}"
		)
	if jitter > 0:
		peak_offsets = random_generator.integers(0, 2 * jitter + 1, size=n_peaks).astype(numpy.int64)
	else:
		peak_offsets = numpy.zeros(n_peaks, dtype=numpy.int64)
	if n_sampled_negatives > 0:
		negative_indices = random_generator.choice(
			n_negatives, size=n_sampled_negatives, replace=False).astype(numpy.int64)
	else:
		negative_indices = numpy.empty(0, dtype=numpy.int64)
	n_total = n_peaks + n_sampled_negatives
	n_reverse_complement = int(n_total * 0.5)
	if n_reverse_complement > 0:
		reverse_complement_positions = random_generator.choice(
			n_total, size=n_reverse_complement, replace=False)
	else:
		reverse_complement_positions = numpy.empty(0, dtype=numpy.int64)
	reverse_complement_mask = numpy.zeros(n_total, dtype=bool)
	if n_reverse_complement > 0:
		reverse_complement_mask[reverse_complement_positions] = True
	permutation = random_generator.permutation(n_total)

	source = numpy.zeros(n_total, dtype=numpy.int8)
	source[n_peaks:] = 1
	indices = numpy.concatenate([numpy.arange(n_peaks, dtype=numpy.int64), negative_indices])
	offsets = numpy.concatenate([peak_offsets, numpy.zeros(n_sampled_negatives, dtype=numpy.int64)])
	return {
		"src": source[permutation],
		"idx": indices[permutation],
		"off": offsets[permutation],
		"rc": reverse_complement_mask[permutation],
	}


def _build_batch(peaks, negatives, descriptors, start, end):
	"""Assemble the batch of examples `start:end` of an epoch as (base indices, counts)."""
	sources = descriptors["src"][start:end]
	indices = descriptors["idx"][start:end]
	offsets = descriptors["off"][start:end]
	reverse_complement = descriptors["rc"][start:end]
	batch_size = len(indices)
	base_batch = numpy.empty((batch_size, IN_WINDOW), dtype=numpy.uint8)
	count_batch = numpy.empty((batch_size, OUT_WINDOW), dtype=numpy.float32)
	for row in range(batch_size):
		offset = int(offsets[row])
		if sources[row] == 0:
			bases = peaks.bases[int(indices[row])]
			counts = peaks.counts[int(indices[row])]
		else:
			bases = negatives.bases[int(indices[row])]
			counts = negatives.counts[int(indices[row])]
		bases = bases[offset : offset + IN_WINDOW]
		counts = counts[offset : offset + OUT_WINDOW]
		if reverse_complement[row]:
			bases = _COMPLEMENT[bases[::-1]]
			counts = counts[::-1]
		base_batch[row] = bases
		count_batch[row] = counts
	return base_batch, count_batch


class Sampler:
	"""Base epoch iterator yielding (bases uint8 [B, 2114], counts float32 [B, 1000]) batches."""

	def __init__(self, peaks, negatives, batch_size=64, seed=1234):
		self.peaks = peaks
		self.negatives = negatives
		self.batch_size = int(batch_size)
		self.seed = int(seed)
		self.random_generator = numpy.random.default_rng(self.seed)
		self.last_descriptors = None

	def epoch_len(self):
		raise NotImplementedError

	def steps_per_epoch(self):
		return int(numpy.ceil(self.epoch_len() / self.batch_size))

	def descriptors_for_epoch(self):
		raise NotImplementedError

	def iter_epoch(self, descriptors=None):
		"""Yield the batches of one epoch. New descriptors are drawn unless given."""
		if descriptors is None:
			descriptors = self.descriptors_for_epoch()
		self.last_descriptors = descriptors
		n_examples = len(descriptors["idx"])
		for start in range(0, n_examples, self.batch_size):
			end = min(start + self.batch_size, n_examples)
			yield _build_batch(self.peaks, self.negatives, descriptors, start, end)


class OfficialEpochSampler(Sampler):
	"""Epochs of every peak (jittered by up to `jitter` bp) plus `ratio` x peaks fresh negatives."""

	def __init__(self, peaks, negatives, jitter, ratio=0.1, batch_size=64, seed=1234):
		super().__init__(peaks, negatives, batch_size=batch_size, seed=seed)
		self.jitter = int(jitter)
		self.ratio = float(ratio)

	def epoch_len(self):
		n_peaks = self.peaks.n
		return n_peaks + int(self.ratio * n_peaks)

	def descriptors_for_epoch(self):
		return _epoch_descriptors(
			self.peaks.n, self.negatives.n, self.jitter, self.ratio, self.random_generator
		)


class AllNegativesEpochSampler(Sampler):
	"""Bias-stage epochs: every negative once, shuffled, exactly half reverse-complemented, no jitter."""

	def __init__(self, negatives, batch_size=64, seed=1234):
		super().__init__(None, negatives, batch_size=batch_size, seed=seed)
		self.peaks = None

	def epoch_len(self):
		return self.negatives.n

	def descriptors_for_epoch(self):
		n_negatives = self.negatives.n
		n_reverse_complement = int(n_negatives * 0.5)
		reverse_complement_mask = numpy.zeros(n_negatives, dtype=bool)
		if n_reverse_complement > 0:
			reverse_complement_mask[
				self.random_generator.choice(n_negatives, size=n_reverse_complement, replace=False)
			] = True
		permutation = self.random_generator.permutation(n_negatives)
		return {
			"src": numpy.ones(n_negatives, dtype=numpy.int8),
			"idx": permutation.astype(numpy.int64),
			"off": numpy.zeros(n_negatives, dtype=numpy.int64),
			"rc": reverse_complement_mask[permutation],
		}
