"""Official-recipe ChromBPNet training.

This module is a port of the "official" code path of the parity training
harness. The numerics (windowing, count weights, samplers, losses, optimiser,
initialisation, validation and early stopping) follow the harness operation for
operation so that the same seed gives the same weights on CPU.

The model classes are bpnetlite's BPNet and ChromBPNet. For the bias model the
profile is centre-cropped to OUT_WINDOW before it is used.
"""

import json
import os
import time
import platform
import resource
from dataclasses import dataclass

import numpy
import pandas
import torch
import torch.nn as nn
import torch.nn.functional as F
import pyBigWig
import pyfaidx

from .bpnet import BPNet
from .chrombpnet import ChromBPNet
from .losses import MNLLLoss, log1pMSELoss

IN_WINDOW = 2114
OUT_WINDOW = 1000


# ---------------------------------------------------------------------------
# regions
# ---------------------------------------------------------------------------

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
	"""Read a 10-column (narrowPeak-like) BED file, including .gz."""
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
	for col in ("start", "end"):
		df[col] = pandas.to_numeric(df[col]).astype(numpy.int64)
	if "summit" in df.columns:
		df["summit"] = pandas.to_numeric(df["summit"]).astype(numpy.int64)
	return df


def centres(df, mode, summit_offset=None):
	"""Return integer locus centres for a BED10 DataFrame.

	mode='midpoint': start + (end - start) // 2
	mode='summit':   start + summit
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
	chroms = set(str(c) for c in chroms)
	mask = df["chrom"].astype(str).isin(chroms).to_numpy()
	return df.loc[mask].reset_index(drop=True)


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------

_TABLE = numpy.full(256, 4, dtype=numpy.uint8)
for _c, _i in (("A", 0), ("C", 1), ("G", 2), ("T", 3)):
	_TABLE[ord(_c)] = _i
	_TABLE[ord(_c.lower())] = _i


def open_genome(path):
	return pyfaidx.Fasta(str(path), sequence_always_upper=True, rebuild=False)


def genome_lengths(genome):
	return {str(c): len(genome[str(c)]) for c in genome.keys()}


def one_hot_from_indices(idx, device=None, dtype=torch.float32):
	"""uint8 base indices [B, L] (4 = unknown) -> float one-hot [B, 4, L]."""
	t = torch.as_tensor(idx, dtype=torch.int64, device=device)
	if t.ndim == 2:
		oh = torch.nn.functional.one_hot(t, num_classes=5)[..., :4]
		oh = oh.permute(0, 2, 1).contiguous()
		return oh.to(dtype)
	raise ValueError("expected 2-D indices")


@dataclass
class WindowData:
	bases: numpy.ndarray  # uint8 [N, in_len]
	counts: numpy.ndarray  # float32 [N, out_len]

	@property
	def n(self):
		return int(self.bases.shape[0])

	def __len__(self):
		return self.n

	def subset(self, idx):
		return WindowData(self.bases[idx], self.counts[idx])


def _filter_edge(df, centres, chrom_sizes, half_width, strict_end):
	sizes = numpy.zeros(len(df), dtype=numpy.int64)
	chroms = df["chrom"].astype(str).to_numpy()
	found = numpy.zeros(len(df), dtype=bool)
	for i, c in enumerate(chroms):
		sz = chrom_sizes.get(c)
		if sz is not None:
			sizes[i] = sz
			found[i] = True
	left = centres - int(half_width)
	right = centres + int(half_width)
	if strict_end:
		keep = found & (left >= 0) & (right < sizes)
	else:
		keep = found & (left >= 0) & (right <= sizes)
	return keep


def edge_filter_df(df, centres, chrom_sizes, half_width, strict_end):
	keep = _filter_edge(df, centres, chrom_sizes, half_width, strict_end)
	sub = df.loc[keep].reset_index(drop=True)
	return sub, numpy.asarray(centres)[keep].astype(numpy.int64), keep


def read_sequence_windows(genome, chroms, starts, ends):
	n = len(chroms)
	if n == 0:
		return numpy.empty((0, 0), dtype=numpy.uint8)
	width = int(ends[0] - starts[0])
	out = numpy.empty((n, width), dtype=numpy.uint8)
	for i in range(n):
		seq = str(genome[str(chroms[i])][int(starts[i]) : int(ends[i])])
		if len(seq) != width:
			raise ValueError(
				f"sequence read length {len(seq)} != {width} at {chroms[i]}:{starts[i]}-{ends[i]}"
			)
		out[i] = _TABLE[numpy.frombuffer(seq.encode("ascii"), dtype=numpy.uint8)]
	return out


def _bw_chrom_lengths(bw):
	chroms = bw.chroms()
	if not chroms:
		raise ValueError("bigWig has no chromosomes")
	return dict(chroms)


def _check_bw_region(chrom_lengths, chrom, start, end):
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


def read_bigwig_windows(bw, chroms, starts, ends):
	n = len(chroms)
	if n == 0:
		return numpy.empty((0, 0), dtype=numpy.float32)
	width = int(ends[0] - starts[0])
	out = numpy.empty((n, width), dtype=numpy.float32)
	lengths = _bw_chrom_lengths(bw)
	for i in range(n):
		c, s, e = str(chroms[i]), int(starts[i]), int(ends[i])
		_check_bw_region(lengths, c, s, e)
		try:
			vals = bw.values(c, s, e, numpy=True)
		except Exception as err:
			raise RuntimeError(f"bigWig read failed at {c}:{s}-{e}: {err}") from err
		vals = numpy.nan_to_num(numpy.asarray(vals, dtype=numpy.float32), nan=0.0)
		if len(vals) != width:
			raise ValueError(
				f"bigWig read length {len(vals)} != {width} at {c}:{s}-{e}"
			)
		out[i] = vals
	return out


def read_window_sums(bw, chroms, centres, width):
	"""Sum bigWig values in centred windows of `width` base pairs."""
	n = len(chroms)
	out = numpy.zeros(n, dtype=numpy.float64)
	half = int(width) // 2
	last = int(width) - half
	lengths = _bw_chrom_lengths(bw) if n else {}
	for i in range(n):
		c = int(centres[i])
		ch, s, e = str(chroms[i]), c - half, c + last
		_check_bw_region(lengths, ch, s, e)
		try:
			vals = bw.values(ch, s, e, numpy=True)
		except Exception as err:
			raise RuntimeError(f"bigWig read failed at {ch}:{s}-{e}: {err}") from err
		out[i] = float(numpy.nansum(numpy.asarray(vals, dtype=numpy.float64)))
	return out


def load_windows(
	genome,
	bw,
	chroms,
	centres,
	in_window,
	out_window,
	jitter=0,
	strict_end=False,
	chrom_sizes=None,
):
	"""Load enlarged windows [in+2j, out+2j] around centres; no re-filter if df pre-filtered."""
	chroms = numpy.asarray(chroms, dtype=object)
	centres = numpy.asarray(centres, dtype=numpy.int64)
	jitter = int(jitter)
	half_in = int(in_window) // 2 + jitter
	half_out = int(out_window) // 2 + jitter
	extra_in = int(in_window) % 2
	extra_out = int(out_window) % 2
	if chrom_sizes is not None:
		keep = _filter_edge(
			pandas.DataFrame({"chrom": chroms}),
			centres,
			chrom_sizes,
			half_in,
			strict_end,
		)
		chroms = chroms[keep]
		centres = centres[keep]
	else:
		keep = numpy.ones(len(chroms), dtype=bool)
	n = len(chroms)
	bases = numpy.empty((n, int(in_window) + 2 * jitter), dtype=numpy.uint8)
	counts = numpy.empty((n, int(out_window) + 2 * jitter), dtype=numpy.float32)
	if n:
		in_starts = centres - half_in
		in_ends = centres + half_in + extra_in
		out_starts = centres - half_out
		out_ends = centres + half_out + extra_out
		bases = read_sequence_windows(genome, chroms, in_starts, in_ends)
		counts = read_bigwig_windows(bw, chroms, out_starts, out_ends)
	return WindowData(bases=bases, counts=counts), keep


def _split_by_chroms(df, chroms):
	return filter_chroms(df, chroms)


def _sample_indices_without_replacement(n, k, seed):
	if k <= 0:
		return numpy.empty(0, dtype=numpy.int64)
	if k > n:
		raise ValueError(f"cannot sample {k} items without replacement from {n}")
	rs = numpy.random.RandomState(int(seed))
	return rs.choice(n, size=int(k), replace=False).astype(numpy.int64)


def official_outlier_filter(
	peaks_df,
	peak_centres,
	neg_df,
	neg_centres,
	bw,
	sample_seed=1234,
	negative_ratio=0.1,
	cap_seed=1,
	outlier_threshold=0.9999,
):
	"""Mirror find_chrombpnet_hyperparams.py filtering.

	Peaks and negatives are already edge-filtered and restricted to train+valid
	chromosomes. Counts are 1000-bp windows centred at the supplied centres.
	Returns (peaks_kept_df, peaks_kept_centres, neg_kept_df, neg_kept_centres,
	info, neg_precap_df, neg_precap_centres).
	"""
	peak_cnts = read_window_sums(bw, peaks_df["chrom"], peak_centres, 1000)
	neg_cnts = read_window_sums(bw, neg_df["chrom"], neg_centres, 1000)
	k = int(negative_ratio * len(peak_cnts))
	rs = numpy.random.RandomState(int(sample_seed))
	if k > 0:
		sample_idx = rs.choice(len(neg_cnts), size=k, replace=False)
	else:
		sample_idx = numpy.empty(0, dtype=numpy.int64)
	final_cnts = numpy.concatenate([peak_cnts, neg_cnts[sample_idx]]) if k > 0 else peak_cnts
	upper = float(numpy.quantile(final_cnts, outlier_threshold))
	lower = float(numpy.quantile(final_cnts, 1 - outlier_threshold))
	peak_keep = (peak_cnts < upper) & (peak_cnts > lower)
	neg_keep = (neg_cnts < upper) & (neg_cnts > lower)

	mask_w = (final_cnts <= upper) & (final_cnts >= lower)
	if mask_w.any():
		count_weight = float(numpy.median(final_cnts[mask_w]) / 10.0)
	else:
		count_weight = float("nan")
	if count_weight != count_weight:
		raise ValueError("median count weight is NaN")
	if count_weight == 0:
		raise ValueError("counts_loss_weight is zero")
	if count_weight < 1.0:
		count_weight = 1.0

	peaks_kept_df = peaks_df.loc[peak_keep].reset_index(drop=True)
	peaks_kept_centres = numpy.asarray(peak_centres)[peak_keep].astype(numpy.int64)
	neg_filt_df = neg_df.loc[neg_keep].reset_index(drop=True)
	neg_filt_centres = numpy.asarray(neg_centres)[neg_keep].astype(numpy.int64)

	info = {
		"n_peaks_input_tv": int(len(peaks_df)),
		"n_negatives_input_tv": int(len(neg_df)),
		"n_peaks_after_outlier": int(len(peaks_kept_df)),
		"n_negatives_after_outlier": int(len(neg_filt_df)),
		"n_sampled_negatives_for_thresholds": int(k),
		"upper_threshold": upper,
		"lower_threshold": lower,
		"outlier_threshold": float(outlier_threshold),
		"official_count_weight_unfloored": float(
			numpy.median(final_cnts[mask_w]) / 10.0
		)
		if mask_w.any()
		else None,
		"official_count_weight": count_weight,
		"outlier_sample_seed": int(sample_seed),
		"cap_seed": int(cap_seed),
		"n_negatives_precap": int(len(neg_filt_df)),
	}
	precap_df = neg_filt_df.copy()
	precap_centres = neg_filt_centres.copy()
	if len(neg_filt_df) > len(peaks_kept_df):
		idx = _sample_indices_without_replacement(len(neg_filt_df), len(peaks_kept_df), cap_seed)
		neg_cap_df = neg_filt_df.iloc[idx].reset_index(drop=True)
		neg_cap_centres = neg_filt_centres[idx]
		info["negatives_capped_to_peaks"] = True
	else:
		neg_cap_df = neg_filt_df.reset_index(drop=True)
		neg_cap_centres = neg_filt_centres
		info["negatives_capped_to_peaks"] = False
	info["n_negatives_after_cap"] = int(len(neg_cap_df))
	return (
		peaks_kept_df,
		peaks_kept_centres,
		neg_cap_df,
		neg_cap_centres,
		info,
		precap_df,
		precap_centres,
	)


def prepare_accessibility(
	genome_path,
	signal_path,
	peaks_path,
	negatives_path,
	training_chroms,
	validation_chroms,
	seed,
	max_jitter=500,
	negative_ratio=0.1,
	outlier_threshold=0.9999,
	summits=True,
):
	"""Prepare all data needed for an accessibility-model training run.

	Official configuration only: epoch sampler, unjittered negatives, two-sided
	outlier filter, median/10 count weight, official validation selection.

	Returns a dict with WindowData for train/valid sets, region counts,
	derived count weight, rescale negatives and metadata.
	"""
	fold = {"train": list(training_chroms), "valid": list(validation_chroms)}
	genome = open_genome(genome_path)
	bw = pyBigWig.open(str(signal_path))
	chrom_sizes = genome_lengths(genome)
	peaks = read_bed10(peaks_path)
	negatives = read_bed10(negatives_path)

	j = int(max_jitter)
	strict_train = False  # sampler="epoch"
	jitter_neg = False  # jitter_negatives=False
	centre_mode_peaks = "summit" if summits else "midpoint"
	negative_mode = "midpoint"

	peaks_train_raw = _split_by_chroms(peaks, fold["train"])
	peaks_valid_raw = _split_by_chroms(peaks, fold["valid"])
	negs_train_raw = _split_by_chroms(negatives, fold["train"])
	negs_valid_raw = _split_by_chroms(negatives, fold["valid"])

	p_train_c = centres(peaks_train_raw, centre_mode_peaks)
	p_valid_c = centres(peaks_valid_raw, centre_mode_peaks)
	n_train_c = centres(negs_train_raw, negative_mode)
	n_valid_c = centres(negs_valid_raw, negative_mode)

	peaks_tv = pandas.concat([peaks_train_raw, peaks_valid_raw], ignore_index=True)
	peaks_tv_c = numpy.concatenate([p_train_c, p_valid_c])
	negs_tv = pandas.concat([negs_train_raw, negs_valid_raw], ignore_index=True)
	negs_tv_c = numpy.concatenate([n_train_c, n_valid_c])

	half_peak = IN_WINDOW // 2 + j
	half_neg = IN_WINDOW // 2 + (j if jitter_neg else 0)

	peaks_edge_df, peaks_edge_c, _ = edge_filter_df(
		peaks_tv, peaks_tv_c, chrom_sizes, half_peak, strict_train
	)
	negs_edge_df, negs_edge_c, _ = edge_filter_df(
		negs_tv, negs_tv_c, chrom_sizes, half_neg, strict_train
	)

	region_counts = {
		"peaks_input_train": int(len(peaks_train_raw)),
		"peaks_input_valid": int(len(peaks_valid_raw)),
		"negatives_input_train": int(len(negs_train_raw)),
		"negatives_input_valid": int(len(negs_valid_raw)),
		"peaks_after_edge_tv": int(len(peaks_edge_df)),
		"negatives_after_edge_tv": int(len(negs_edge_df)),
	}

	(
		peaks_kept_df,
		peaks_kept_c,
		negs_cap_df,
		negs_cap_c,
		outlier_info,
		precap_df,
		precap_c,
	) = official_outlier_filter(
		peaks_edge_df,
		peaks_edge_c,
		negs_edge_df,
		negs_edge_c,
		bw,
		sample_seed=1234,
		negative_ratio=negative_ratio,
		cap_seed=1,
		outlier_threshold=float(outlier_threshold),
	)
	official_weight = outlier_info["official_count_weight"]
	rescale_df = precap_df
	rescale_centres = precap_c
	region_counts.update(
		{
			"rescale_set": "outlier_trimmed",
			"rescale_negatives_tv": int(len(precap_df)),
			"peaks_after_outlier_tv": outlier_info["n_peaks_after_outlier"],
			"negatives_after_outlier_tv": outlier_info["n_negatives_after_outlier"],
			"negatives_after_cap_tv": outlier_info["n_negatives_after_cap"],
		}
	)

	if official_weight is None:
		raise ValueError("median_div10 requested but no weight was computed")
	count_weight = float(official_weight)

	def _subset_chrom(df, cs, chroms):
		m = df["chrom"].astype(str).isin(set(chroms)).to_numpy()
		return df.loc[m].reset_index(drop=True), numpy.asarray(cs)[m]

	train_peaks_df, train_peaks_c = _subset_chrom(peaks_kept_df, peaks_kept_c, fold["train"])
	train_neg_df, train_neg_c = _subset_chrom(negs_cap_df, negs_cap_c, fold["train"])

	# selection="official" validation data
	vp_df, vp_c = _subset_chrom(peaks_kept_df, peaks_kept_c, fold["valid"])
	vn_all_df, vn_all_c = _subset_chrom(negs_cap_df, negs_cap_c, fold["valid"])
	k = int(negative_ratio * len(vp_df))
	if len(vp_df) > 0:
		idx = _sample_indices_without_replacement(len(vn_all_df), k, seed)
		vn_df = vn_all_df.iloc[idx].reset_index(drop=True)
		vn_c = vn_all_c[idx]
	else:
		vn_df = vn_all_df.iloc[:0].reset_index(drop=True)
		vn_c = vn_all_c[:0]
	valid_peaks_data, keep_vp = load_windows(
		genome,
		bw,
		vp_df["chrom"],
		vp_c,
		IN_WINDOW,
		OUT_WINDOW,
		jitter=0,
		strict_end=strict_train,
		chrom_sizes=chrom_sizes,
	)
	valid_neg_data, keep_vn = load_windows(
		genome,
		bw,
		vn_df["chrom"],
		vn_c,
		IN_WINDOW,
		OUT_WINDOW,
		jitter=0,
		strict_end=False,
		chrom_sizes=chrom_sizes,
	)
	vp_kept_df = vp_df.loc[keep_vp].reset_index(drop=True)
	vp_kept_c = vp_c[keep_vp]
	valid_neg_df = vn_df
	valid_selection_info = {
		"selection": "official",
		"n_valid_peaks": int(len(vp_kept_df)),
		"n_valid_negatives_requested": int(k),
		"n_valid_negatives": int(len(vn_df)),
		"valid_negative_seed": int(seed),
	}

	# training windows
	train_peaks_data, keep_tp = load_windows(
		genome,
		bw,
		train_peaks_df["chrom"],
		train_peaks_c,
		IN_WINDOW,
		OUT_WINDOW,
		jitter=j,
		strict_end=strict_train,
		chrom_sizes=chrom_sizes,
	)
	train_neg_data, keep_tn = load_windows(
		genome,
		bw,
		train_neg_df["chrom"],
		train_neg_c,
		IN_WINDOW,
		OUT_WINDOW,
		jitter=j if jitter_neg else 0,
		strict_end=strict_train,
		chrom_sizes=chrom_sizes,
	)

	region_counts.update(
		{
			"peaks_train_used": int(len(train_peaks_data)),
			"negatives_train_used": int(len(train_neg_data)),
			"valid_peaks_used": int(len(vp_kept_df)),
			"valid_negatives_used": int(len(valid_neg_data)),
		}
	)

	bw.close()
	genome.close()

	return {
		"train_peaks": train_peaks_data,
		"train_negatives": train_neg_data,
		"valid_peaks": valid_peaks_data,
		"valid_negatives": valid_neg_data,
		"rescale_negatives_df": rescale_df,
		"rescale_negatives_centres": rescale_centres,
		"count_weight": count_weight,
		"official_count_weight": official_weight,
		"outlier_info": outlier_info,
		"region_counts": region_counts,
		"valid_selection_info": valid_selection_info,
		"n_train_peaks": int(len(train_peaks_data)),
		"n_train_negatives": int(len(train_neg_data)),
		"n_valid_peaks": int(len(valid_peaks_data)),
		"n_valid_negatives": int(0 if valid_neg_data is None else len(valid_neg_data)),
		"peaks_input_train_df": peaks_train_raw,
		"centres_meta": {"peaks": centre_mode_peaks, "negatives": negative_mode},
	}


def prepare_bias(
	genome_path,
	signal_path,
	peaks_path,
	negatives_path,
	training_chroms,
	validation_chroms,
	bias_threshold_factor=0.5,
	outlier_threshold=0.9999,
):
	"""Prepare data for a bias-stage training run (negatives only), official recipe."""
	fold = {"train": list(training_chroms), "valid": list(validation_chroms)}
	recipe = "official"
	genome = open_genome(genome_path)
	bw = pyBigWig.open(str(signal_path))
	chrom_sizes = genome_lengths(genome)
	peaks = read_bed10(peaks_path)
	negatives = read_bed10(negatives_path)
	btf = float(bias_threshold_factor)

	info = {"bias_recipe": recipe, "bias_threshold_factor": btf}
	negative_mode = "midpoint"

	peaks_tv = filter_chroms(peaks, fold["train"] + fold["valid"])
	p_c = centres(peaks_tv, "summit")
	p_df, p_c, _ = edge_filter_df(
		peaks_tv, p_c, chrom_sizes, IN_WINDOW // 2, False
	)
	peak_cnts = read_window_sums(bw, p_df["chrom"], p_c, OUT_WINDOW)
	negs_tv = filter_chroms(negatives, fold["train"] + fold["valid"])
	n_c = centres(negs_tv, negative_mode)
	n_df, n_c, _ = edge_filter_df(
		negs_tv, n_c, chrom_sizes, IN_WINDOW // 2, False
	)
	neg_cnts = read_window_sums(bw, n_df["chrom"], n_c, OUT_WINDOW)
	cutoff = float(numpy.quantile(peak_cnts, 0.01) * btf)
	if not cutoff > 0:
		raise ValueError(f"official bias cutoff is not positive: {cutoff}")
	final_cnts = neg_cnts[neg_cnts < cutoff]
	if len(final_cnts) == 0:
		raise ValueError("no negatives remain after official bias cutoff")
	upper = float(numpy.quantile(final_cnts, outlier_threshold))
	lower = float(numpy.quantile(final_cnts, 1 - outlier_threshold))
	keep_mask = (neg_cnts < upper) & (neg_cnts > lower)
	n_fit_df = n_df.loc[keep_mask].reset_index(drop=True)
	n_fit_c = n_c[keep_mask]
	m_w = (final_cnts < upper) & (final_cnts > lower)
	if not m_w.any():
		raise ValueError("bias count weight mask is empty")
	weight = float(numpy.median(final_cnts[m_w]) / 10.0)
	if weight == 0:
		raise ValueError("bias counts_loss_weight is zero")
	if weight < 1.0:
		weight = 1.0

	tr_mask = n_fit_df["chrom"].astype(str).isin(set(fold["train"])).to_numpy()
	va_mask = n_fit_df["chrom"].astype(str).isin(set(fold["valid"])).to_numpy()
	tr_df = n_fit_df.loc[tr_mask].reset_index(drop=True)
	tr_c = n_fit_c[tr_mask]
	va_df = n_fit_df.loc[va_mask].reset_index(drop=True)
	va_c = n_fit_c[va_mask]
	train_neg, keep_t = load_windows(
		genome,
		bw,
		tr_df["chrom"],
		tr_c,
		IN_WINDOW,
		OUT_WINDOW,
		jitter=0,
		strict_end=False,
		chrom_sizes=chrom_sizes,
	)
	valid_neg, keep_v = load_windows(
		genome,
		bw,
		va_df["chrom"],
		va_c,
		IN_WINDOW,
		OUT_WINDOW,
		jitter=0,
		strict_end=False,
		chrom_sizes=chrom_sizes,
	)
	region_counts = {
		"peaks_tv_input": int(len(peaks_tv)),
		"peaks_tv_after_edge": int(len(p_df)),
		"negatives_tv_input": int(len(negs_tv)),
		"negatives_tv_after_edge": int(len(n_df)),
		"negatives_tv_after_cutoff": int(len(final_cnts)),
		"negatives_tv_after_outlier": int(len(n_fit_df)),
		"negatives_train_used": int(len(train_neg)),
		"negatives_valid_used": int(len(valid_neg)),
	}
	info.update(
		{
			"max_jitter": 0,
			"count_weight": weight,
			"cutoff": cutoff,
			"upper_threshold": upper,
			"lower_threshold": lower,
			"optimizer": "adam",
			"init": "keras",
			"selection": "official",
			"sampler": "epoch",
		}
	)
	out = {
		"train_negatives": train_neg,
		"valid_negatives": valid_neg,
		"count_weight": weight,
		"cutoff": cutoff,
		"region_counts": region_counts,
		"n_train": int(len(train_neg)),
		"n_valid": int(len(valid_neg)),
		"info": info,
	}

	bw.close()
	genome.close()
	return out


def compute_bias_rescale_delta(
	bias_model,
	genome_path,
	signal_path,
	neg_df,
	neg_centres,
	device,
	batch_size=256,
):
	"""Compute official adjust_bias_model_logcounts delta on rescale negatives.

	delta = mean(log(1 + observed 1000-bp counts) - predicted logcounts).
	"""
	if len(neg_df) == 0:
		return 0.0, 0
	genome = open_genome(genome_path)
	bw = pyBigWig.open(str(signal_path))
	chrom_sizes = genome_lengths(genome)
	df, centres, _ = edge_filter_df(
		neg_df, neg_centres, chrom_sizes, IN_WINDOW // 2, False
	)
	n = len(df)
	if n == 0:
		bw.close()
		genome.close()
		return 0.0, 0
	bias_model.eval()
	delta_sum = 0.0
	for start in range(0, n, batch_size):
		end = min(start + batch_size, n)
		c = centres[start:end]
		chroms = df["chrom"].to_numpy()[start:end]
		bases = read_sequence_windows(
			genome, chroms, c - IN_WINDOW // 2, c + IN_WINDOW // 2
		)
		obs_sums = read_window_sums(bw, chroms, c, OUT_WINDOW)
		x = one_hot_from_indices(bases, device=device)
		with torch.no_grad():
			_, logcounts = _model_outputs(bias_model, x)
		pred = logcounts.detach().cpu().numpy().reshape(-1).astype(numpy.float64)
		delta_sum += float(numpy.sum(numpy.log1p(obs_sums) - pred))
	bw.close()
	genome.close()
	return delta_sum / n, n


def apply_bias_rescale(bias_model, delta):
	with torch.no_grad():
		bias_model.linear.bias.add_(float(delta))
	return float(delta)


# ---------------------------------------------------------------------------
# samplers
# ---------------------------------------------------------------------------

_COMP = numpy.array([3, 2, 1, 0, 4], dtype=numpy.uint8)


def _official_descriptors(n_peaks, n_neg, jitter, ratio, rng):
	k = int(ratio * n_peaks)
	if k > n_neg:
		raise ValueError(f"cannot sample {k} negatives without replacement from {n_neg}")
	if jitter > 0:
		peak_offs = rng.integers(0, 2 * jitter + 1, size=n_peaks).astype(numpy.int64)
	else:
		peak_offs = numpy.zeros(n_peaks, dtype=numpy.int64)
	if k > 0:
		neg_idx = rng.choice(n_neg, size=k, replace=False).astype(numpy.int64)
	else:
		neg_idx = numpy.empty(0, dtype=numpy.int64)
	total = n_peaks + k
	n_rc = int(total * 0.5)
	rc_idx = rng.choice(total, size=n_rc, replace=False) if n_rc > 0 else numpy.empty(0, dtype=numpy.int64)
	rc_mask = numpy.zeros(total, dtype=bool)
	if n_rc > 0:
		rc_mask[rc_idx] = True
	perm = rng.permutation(total)

	src = numpy.zeros(total, dtype=numpy.int8)
	src[n_peaks:] = 1
	idx = numpy.concatenate([numpy.arange(n_peaks, dtype=numpy.int64), neg_idx])
	off = numpy.concatenate([peak_offs, numpy.zeros(k, dtype=numpy.int64)])
	return {
		"src": src[perm],
		"idx": idx[perm],
		"off": off[perm],
		"rc": rc_mask[perm],
	}


def _build_batch(peaks, negatives, desc, start, end):
	src = desc["src"][start:end]
	idx = desc["idx"][start:end]
	off = desc["off"][start:end]
	rc = desc["rc"][start:end]
	b = len(idx)
	base_batch = numpy.empty((b, IN_WINDOW), dtype=numpy.uint8)
	count_batch = numpy.empty((b, OUT_WINDOW), dtype=numpy.float32)
	for k in range(b):
		o = int(off[k])
		if src[k] == 0:
			seq = peaks.bases[int(idx[k])]
			cnt = peaks.counts[int(idx[k])]
		else:
			seq = negatives.bases[int(idx[k])]
			cnt = negatives.counts[int(idx[k])]
		s = seq[o : o + IN_WINDOW]
		c = cnt[o : o + OUT_WINDOW]
		if rc[k]:
			s = _COMP[s[::-1]]
			c = c[::-1]
		base_batch[k] = s
		count_batch[k] = c
	return base_batch, count_batch


class Sampler:
	"""Epoch iterator yielding (bases uint8 [B,2114], counts float32 [B,1000])."""

	def __init__(self, peaks, negatives, batch_size=64, seed=1234):
		self.peaks = peaks
		self.negatives = negatives
		self.batch_size = int(batch_size)
		self.seed = int(seed)
		self.rng = numpy.random.default_rng(self.seed)
		self.last_descriptors = None

	def epoch_len(self):
		raise NotImplementedError

	def steps_per_epoch(self):
		return int(numpy.ceil(self.epoch_len() / self.batch_size))

	def descriptors_for_epoch(self):
		raise NotImplementedError

	def iter_epoch(self, desc=None):
		if desc is None:
			desc = self.descriptors_for_epoch()
		self.last_descriptors = desc
		n = len(desc["idx"])
		for start in range(0, n, self.batch_size):
			end = min(start + self.batch_size, n)
			yield _build_batch(self.peaks, self.negatives, desc, start, end)


class OfficialEpochSampler(Sampler):
	def __init__(self, peaks, negatives, jitter, ratio=0.1, batch_size=64, seed=1234):
		super().__init__(peaks, negatives, batch_size=batch_size, seed=seed)
		self.jitter = int(jitter)
		self.ratio = float(ratio)

	def epoch_len(self):
		n_p = self.peaks.n
		return n_p + int(self.ratio * n_p)

	def descriptors_for_epoch(self):
		return _official_descriptors(
			self.peaks.n, self.negatives.n, self.jitter, self.ratio, self.rng
		)


class AllNegativesEpochSampler(Sampler):
	"""Official bias-stage epoch: all negatives, shuffled, exactly half RC, jitter 0."""

	def __init__(self, negatives, batch_size=64, seed=1234):
		super().__init__(None, negatives, batch_size=batch_size, seed=seed)
		self.peaks = None

	def epoch_len(self):
		return self.negatives.n

	def descriptors_for_epoch(self):
		n = self.negatives.n
		n_rc = int(n * 0.5)
		rc_mask = numpy.zeros(n, dtype=bool)
		if n_rc > 0:
			rc_mask[self.rng.choice(n, size=n_rc, replace=False)] = True
		perm = self.rng.permutation(n)
		return {
			"src": numpy.ones(n, dtype=numpy.int8),
			"idx": perm.astype(numpy.int64),
			"off": numpy.zeros(n, dtype=numpy.int64),
			"rc": rc_mask[perm],
		}


# ---------------------------------------------------------------------------
# model
# ---------------------------------------------------------------------------

def init_weights_keras(model):
	"""Glorot-uniform weights and zero biases (Keras defaults)."""
	for module in model.modules():
		if isinstance(module, (nn.Conv1d, nn.Linear)):
			nn.init.xavier_uniform_(module.weight)
			if module.bias is not None:
				nn.init.zeros_(module.bias)
	return model


def freeze_model(model):
	for p in model.parameters():
		p.requires_grad_(False)
	model.eval()
	return model


# ---------------------------------------------------------------------------
# train_torch helpers
# ---------------------------------------------------------------------------

def peak_rss_mb():
	r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
	if platform.system() == "Darwin":
		return r / (1024.0 * 1024.0)
	return r / 1024.0


def _jsonable(obj):
	if isinstance(obj, dict):
		return {str(k): _jsonable(v) for k, v in obj.items()}
	if isinstance(obj, (list, tuple)):
		return [_jsonable(v) for v in obj]
	if isinstance(obj, (numpy.integer,)):
		return int(obj)
	if isinstance(obj, (numpy.floating,)):
		v = float(obj)
		return v if numpy.isfinite(v) else None
	if isinstance(obj, (numpy.bool_,)):
		return bool(obj)
	if isinstance(obj, float):
		return obj if numpy.isfinite(obj) else None
	if isinstance(obj, numpy.ndarray):
		return _jsonable(obj.tolist())
	return obj


def write_json(path, obj):
	with open(path, "w") as fh:
		json.dump(_jsonable(obj), fh, indent=2, sort_keys=True)


def _state_to_cpu(model):
	return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def _load_state(model, state, device):
	model.load_state_dict({k: v.to(device) for k, v in state.items()})
	return model


def _pearson_rows(a, b):
	"""Per-row Pearson across last dim; 0 where denominator is 0."""
	mean_a = a.mean(dim=-1, keepdim=True)
	mean_b = b.mean(dim=-1, keepdim=True)
	da = a - mean_a
	db = b - mean_b
	num = (da * db).sum(dim=-1)
	den = torch.sqrt((da * da).sum(dim=-1) * (db * db).sum(dim=-1))
	out = torch.zeros_like(num)
	mask = den != 0
	out[mask] = num[mask] / den[mask]
	return out


def _pearson_scalar(a, b):
	a = numpy.asarray(a, dtype=numpy.float64)
	b = numpy.asarray(b, dtype=numpy.float64)
	if len(a) < 2:
		return 0.0
	da = a - a.mean()
	db = b - b.mean()
	den = numpy.sqrt((da * da).sum() * (db * db).sum())
	if den == 0:
		return 0.0
	return float((da * db).sum() / den)


class LogWriter:
	COLUMNS = [
		"phase",
		"epoch",
		"iteration",
		"global_step",
		"train_profile_loss",
		"train_count_loss",
		"train_loss",
		"val_loss",
		"val_profile_mnll",
		"val_profile_pearson",
		"val_count_pearson",
		"val_count_mse",
		"best",
		"elapsed_s",
	]

	def __init__(self, path, start_time):
		self.fh = open(path, "w")
		self.fh.write("\t".join(self.COLUMNS) + "\n")
		self.start = start_time
		self.rows = 0

	def train(self, epoch, iteration, global_step, ploss, closs, loss):
		row = [epoch, iteration, global_step, ploss, closs, loss]
		self._write(["train", row[0], row[1], row[2], row[3], row[4], row[5], "", "", "", "", "", "", time.time() - self.start])

	def valid(self, epoch, iteration, global_step, metrics, is_best):
		self._write(
			[
				"val",
				epoch,
				iteration,
				global_step,
				"",
				"",
				"",
				metrics["val_loss"],
				metrics["val_profile_mnll"],
				metrics["val_profile_pearson"],
				metrics["val_count_pearson"],
				metrics["val_count_mse"],
				int(bool(is_best)),
				time.time() - self.start,
			]
		)

	def _write(self, vals):
		self.fh.write("\t".join(str(v) for v in vals) + "\n")
		self.rows += 1

	def close(self):
		self.fh.close()


class ValidationEvaluator:
	"""Evaluate validation loss/metrics for plain or combined models."""

	def __init__(self, accessibility, bias, segments, device, count_weight):
		self.acc = accessibility
		self.bias = bias
		self.device = device
		self.weight = float(count_weight)
		# segments: list of (WindowData, bias_pre)
		self.segments = segments

	@staticmethod
	@torch.no_grad()
	def precompute_bias(bias, data, device, batch_size=64):
		if bias is None:
			return [None] * data.n
		bias.eval()
		profs = []
		counts = []
		for start in range(0, data.n, batch_size):
			end = min(start + batch_size, data.n)
			x = one_hot_from_indices(data.bases[start:end], device=device)
			p, c = _model_outputs(bias, x)
			profs.append(p.detach().cpu())
			counts.append(c.detach().cpu())
		if not profs:
			return None
		return (torch.cat(profs, dim=0), torch.cat(counts, dim=0))

	@torch.no_grad()
	def evaluate(self, batch_size=64):
		self.acc.eval()
		total_n = 0
		sum_mnll = 0.0
		sum_mse = 0.0
		sum_prof_pear = 0.0
		pred_counts = []
		true_counts = []
		for data, bias_pre in self.segments:
			if data is None or data.n == 0:
				continue
			for start in range(0, data.n, batch_size):
				end = min(start + batch_size, data.n)
				x = one_hot_from_indices(data.bases[start:end], device=self.device)
				y = torch.as_tensor(data.counts[start:end], dtype=torch.float32, device=self.device)
				acc_p, acc_c = _model_outputs(self.acc, x)
				if self.bias is not None:
					bp = bias_pre[0][start:end].to(self.device)
					bc = bias_pre[1][start:end].to(self.device)
					logp = F.log_softmax(acc_p + bp, dim=-1)
					logc = torch.logsumexp(torch.stack([acc_c, bc], dim=0), dim=0).reshape(-1)
				else:
					logp = F.log_softmax(acc_p, dim=-1)
					logc = acc_c.reshape(-1)
				nll = MNLLLoss(logp, y)
				true_log = torch.log(y.sum(dim=-1) + 1)
				mse = (true_log - logc) ** 2
				prof_pear = _pearson_rows(torch.exp(logp), y)
				sum_mnll += float(nll.sum().item())
				sum_mse += float(mse.sum().item())
				sum_prof_pear += float(prof_pear.sum().item())
				total_n += int(end - start)
				pred_counts.append(logc.detach().cpu().numpy())
				true_counts.append(true_log.detach().cpu().numpy())
		if total_n == 0:
			return None
		mean_mnll = sum_mnll / total_n
		mean_mse = sum_mse / total_n
		val_loss = mean_mnll + self.weight * mean_mse
		pred_all = numpy.concatenate(pred_counts)
		true_all = numpy.concatenate(true_counts)
		return {
			"val_loss": float(val_loss),
			"val_profile_mnll": float(mean_mnll),
			"val_profile_pearson": float(sum_prof_pear / total_n),
			"val_count_pearson": _pearson_scalar(pred_all, true_all),
			"val_count_mse": float(mean_mse),
		}


# ---------------------------------------------------------------------------
# new helpers
# ---------------------------------------------------------------------------

def _model_outputs(model, x):
	"""Run a BPNet; return (profile logits [B, OUT_WINDOW], logcounts [B, 1])."""
	profile, logcounts = model(x)
	profile = profile[:, 0, :]
	n = profile.shape[-1]
	if n != OUT_WINDOW:
		w = (n - OUT_WINDOW) // 2
		profile = profile[:, w:w + OUT_WINDOW]
	return profile, logcounts.reshape(-1, 1)


def load_bias_model(path):
	"""Load a bias BPNet from an official ChromBPNet .h5 or a torch-pickled BPNet / ChromBPNet."""
	path = str(path)
	lower = path.lower()
	if lower.endswith(".h5") or lower.endswith(".hdf5"):
		return BPNet.from_chrombpnet(path)
	obj = torch.load(path, map_location="cpu", weights_only=False)
	if hasattr(obj, "bias") and hasattr(obj, "accessibility"):
		return obj.bias
	return obj


def _forward_loss_combined(acc_net, bias_net, bases_np, counts_np, device, weight):
	x = one_hot_from_indices(bases_np, device=device)
	y = torch.as_tensor(counts_np, dtype=torch.float32, device=device)
	acc_p, acc_c = _model_outputs(acc_net, x)
	with torch.no_grad():
		bias_p, bias_c = _model_outputs(bias_net, x)
	logp = F.log_softmax(acc_p + bias_p, dim=-1)
	logc = torch.logsumexp(torch.stack([acc_c, bias_c], dim=0), dim=0)
	nll = MNLLLoss(logp, y).mean()
	mse = log1pMSELoss(logc, y.sum(dim=-1, keepdim=True)).mean()
	loss = nll + float(weight) * mse
	return loss, nll, mse


def _forward_loss_plain(net, bases_np, counts_np, device, weight):
	x = one_hot_from_indices(bases_np, device=device)
	y = torch.as_tensor(counts_np, dtype=torch.float32, device=device)
	prof, logc = _model_outputs(net, x)
	logp = F.log_softmax(prof, dim=-1)
	nll = MNLLLoss(logp, y).mean()
	mse = log1pMSELoss(logc, y.sum(dim=-1, keepdim=True)).mean()
	loss = nll + float(weight) * mse
	return loss, nll, mse


def fit_bias(
	name,
	sequences,
	signal,
	loci,
	negatives,
	training_chroms,
	validation_chroms,
	n_filters=128,
	n_layers=4,
	bias_threshold_factor=0.5,
	outlier_threshold=0.9999,
	lr=0.001,
	batch_size=64,
	max_epochs=50,
	early_stopping=5,
	random_state=None,
	device=None,
	verbose=True,
):
	"""Train a ChromBPNet bias model with the official recipe. Returns (model, meta)."""
	from . import __version__ as bpnetlite_version

	t0 = time.time()
	seed = int(random_state) if random_state is not None else int(numpy.random.randint(0, 2**31 - 1))
	device = torch.device(device) if device else torch.device("cuda" if torch.cuda.is_available() else "cpu")

	prep = prepare_bias(
		sequences,
		signal,
		loci,
		negatives,
		training_chroms,
		validation_chroms,
		bias_threshold_factor=bias_threshold_factor,
		outlier_threshold=outlier_threshold,
	)
	info = prep["info"]
	weight = float(prep["count_weight"])

	torch.manual_seed(seed)
	model = BPNet(
		n_filters=n_filters, n_layers=n_layers, n_outputs=1, n_control_tracks=0,
		count_loss_weight=weight, name=name, verbose=False,
	)
	init_weights_keras(model)
	model = model.to(device)
	optimizer = torch.optim.Adam(model.parameters(), lr=lr, eps=1e-7)

	train_data = prep["train_negatives"]
	valid_data = prep["valid_negatives"]
	sampler = AllNegativesEpochSampler(train_data, batch_size=batch_size, seed=seed)
	validator = ValidationEvaluator(
		model,
		None,
		[(valid_data, None)],
		device,
		weight,
	)

	log = LogWriter(name + ".log", t0)
	best_loss = float("inf")
	best_state = None
	best_epoch = None
	best_val_loss = None
	early_stopped = False
	wait = 0
	global_step = 0
	epochs_run = 0
	n_val_ticks = 0

	for epoch in range(max_epochs):
		epochs_run = epoch + 1
		epoch_steps = 0
		for iteration, (bases, counts) in enumerate(sampler.iter_epoch()):
			model.train()
			optimizer.zero_grad()
			loss, ploss, closs = _forward_loss_plain(
				model, bases, counts, device, weight
			)
			loss.backward()
			optimizer.step()
			global_step += 1
			epoch_steps += 1
			log.train(
				epoch,
				iteration,
				global_step,
				float(ploss.item()),
				float(closs.item()),
				float(loss.item()),
			)

		is_best = False
		m = validator.evaluate(batch_size=batch_size)
		if m is not None:
			n_val_ticks += 1
			is_best = m["val_loss"] < best_loss
			if is_best:
				best_loss = m["val_loss"]
				best_val_loss = m["val_loss"]
				best_state = _state_to_cpu(model)
				best_epoch = epoch
				wait = 0
			else:
				wait += 1
			log.valid(epoch, epoch_steps - 1, global_step, m, is_best)
		if verbose:
			last_train = float(loss.item()) if epoch_steps else float("nan")
			val = m["val_loss"] if m is not None else float("nan")
			print(
				f"{name} epoch {epoch + 1}: train_loss={last_train:.4f} "
				f"val_loss={val:.4f}{' *best' if is_best else ''}"
			)
		if early_stopping is not None and wait >= early_stopping:
			early_stopped = True
			break

	if best_state is not None:
		_load_state(model, best_state, device)
	log.close()

	torch.save(model.cpu(), name + ".torch")
	model.to(device)

	wall = time.time() - t0
	meta = {
		"run_id": name,
		"stage": "bias",
		"seed": seed,
		"n_filters": n_filters,
		"n_layers": n_layers,
		"count_weight": weight,
		"cutoff": prep["cutoff"],
		"bias_info": info,
		"region_counts": prep["region_counts"],
		"steps": global_step,
		"steps_per_epoch": sampler.steps_per_epoch(),
		"epochs_run": epochs_run,
		"max_epochs": max_epochs,
		"early_stopped": early_stopped,
		"n_validation_ticks": n_val_ticks,
		"best_epoch": best_epoch,
		"best_val_loss": best_val_loss,
		"wall_time_s": wall,
		"peak_rss_mb": peak_rss_mb(),
		"device": str(device),
		"torch_version": torch.__version__,
		"bpnetlite_version": bpnetlite_version,
	}
	write_json(name + ".run.json", meta)
	return model, meta


def fit_chrombpnet(
	name,
	sequences,
	signal,
	loci,
	negatives,
	training_chroms,
	validation_chroms,
	bias_model,
	n_filters=512,
	n_layers=8,
	max_jitter=500,
	negative_ratio=0.1,
	outlier_threshold=0.9999,
	summits=True,
	rescale_bias=True,
	lr=0.001,
	batch_size=64,
	max_epochs=50,
	early_stopping=5,
	random_state=None,
	device=None,
	verbose=True,
):
	"""Train the accessibility model of a ChromBPNet with the official recipe. Returns (model, meta)."""
	from . import __version__ as bpnetlite_version

	t0 = time.time()
	seed = int(random_state) if random_state is not None else int(numpy.random.randint(0, 2**31 - 1))
	device = torch.device(device) if device else torch.device("cuda" if torch.cuda.is_available() else "cpu")

	prep = prepare_accessibility(
		sequences,
		signal,
		loci,
		negatives,
		training_chroms,
		validation_chroms,
		seed,
		max_jitter=max_jitter,
		negative_ratio=negative_ratio,
		outlier_threshold=outlier_threshold,
		summits=summits,
	)
	count_weight = float(prep["count_weight"])

	torch.manual_seed(seed)
	accessibility = BPNet(
		n_filters=n_filters, n_layers=n_layers, n_outputs=1, n_control_tracks=0,
		count_loss_weight=count_weight, name=name + ".accessibility", verbose=False,
	)
	init_weights_keras(accessibility)
	accessibility = accessibility.to(device)

	if isinstance(bias_model, BPNet):
		bias = bias_model
	else:
		bias = load_bias_model(bias_model)
	bias = bias.to(device)
	delta = 0.0
	n_rescale = 0
	if rescale_bias:
		delta, n_rescale = compute_bias_rescale_delta(
			bias,
			sequences,
			signal,
			prep["rescale_negatives_df"],
			prep["rescale_negatives_centres"],
			device,
		)
		apply_bias_rescale(bias, delta)
	freeze_model(bias)
	bias.eval()

	optimizer = torch.optim.Adam(accessibility.parameters(), lr=lr, eps=1e-7)

	train_peaks = prep["train_peaks"]
	train_negs = prep["train_negatives"]
	sampler = OfficialEpochSampler(
		train_peaks,
		train_negs,
		jitter=max_jitter,
		ratio=negative_ratio,
		batch_size=batch_size,
		seed=seed,
	)

	n_tr_peaks = int(train_peaks.n)
	k_neg_epoch = int(sampler.ratio * n_tr_peaks)
	train_neg_frac = k_neg_epoch / (n_tr_peaks + k_neg_epoch)

	valid_peaks = prep["valid_peaks"]
	valid_negs = prep["valid_negatives"]
	segments = []
	segments.append(
		(
			valid_peaks,
			ValidationEvaluator.precompute_bias(bias, valid_peaks, device),
		)
	)
	if valid_negs is not None and valid_negs.n > 0:
		segments.append(
			(
				valid_negs,
				ValidationEvaluator.precompute_bias(bias, valid_negs, device),
			)
		)
	validator = ValidationEvaluator(
		accessibility, bias, segments, device, count_weight
	)

	log = LogWriter(name + ".log", t0)
	best_loss = float("inf")
	best_state = None
	best_epoch = None
	best_val_loss = None
	early_stopped = False
	wait = 0
	global_step = 0
	epochs_run = 0
	n_val_ticks = 0
	steps_per_epoch = None

	for epoch in range(max_epochs):
		epochs_run = epoch + 1
		epoch_steps = 0
		for iteration, (bases, counts) in enumerate(sampler.iter_epoch()):
			accessibility.train()
			optimizer.zero_grad()
			loss, ploss, closs = _forward_loss_combined(
				accessibility,
				bias,
				bases,
				counts,
				device,
				count_weight,
			)
			loss.backward()
			optimizer.step()
			global_step += 1
			epoch_steps += 1
			log.train(
				epoch,
				iteration,
				global_step,
				float(ploss.item()),
				float(closs.item()),
				float(loss.item()),
			)
		if steps_per_epoch is None:
			steps_per_epoch = epoch_steps

		is_best = False
		m = validator.evaluate(batch_size=batch_size)
		if m is not None:
			n_val_ticks += 1
			is_best = m["val_loss"] < best_loss
			if is_best:
				best_loss = m["val_loss"]
				best_val_loss = m["val_loss"]
				best_state = _state_to_cpu(accessibility)
				best_epoch = epoch
				wait = 0
			else:
				wait += 1
			log.valid(epoch, epoch_steps - 1, global_step, m, is_best)
		if verbose:
			last_train = float(loss.item()) if epoch_steps else float("nan")
			val = m["val_loss"] if m is not None else float("nan")
			print(
				f"{name} epoch {epoch + 1}: train_loss={last_train:.4f} "
				f"val_loss={val:.4f}{' *best' if is_best else ''}"
			)
		if early_stopping is not None and wait >= early_stopping:
			early_stopped = True
			break

	if best_state is not None:
		_load_state(accessibility, best_state, device)
	log.close()

	model = ChromBPNet(bias, accessibility, name=name)
	model.cpu()
	torch.save(model, name + ".torch")
	torch.save(accessibility, name + ".accessibility.torch")
	torch.save(bias, name + ".bias.torch")
	model.to(device)

	wall = time.time() - t0
	meta = {
		"run_id": name,
		"stage": "accessibility",
		"seed": seed,
		"n_filters": n_filters,
		"n_layers": n_layers,
		"max_jitter": max_jitter,
		"negative_ratio": negative_ratio,
		"outlier_threshold": outlier_threshold,
		"summits": summits,
		"region_counts": prep["region_counts"],
		"train_negative_fraction": float(train_neg_frac),
		"count_weight": count_weight,
		"outlier_info": prep.get("outlier_info"),
		"valid_selection_info": prep.get("valid_selection_info"),
		"bias_rescale": bool(rescale_bias),
		"bias_delta": delta,
		"bias_rescale_n_negatives": n_rescale,
		"bias_model_path": str(bias_model) if isinstance(bias_model, (str, os.PathLike)) else None,
		"steps": global_step,
		"steps_per_epoch": steps_per_epoch,
		"epochs_run": epochs_run,
		"max_epochs": max_epochs,
		"early_stopped": early_stopped,
		"n_validation_ticks": n_val_ticks,
		"best_epoch": best_epoch,
		"best_val_loss": best_val_loss,
		"n_valid_peaks": valid_peaks.n if valid_peaks is not None else 0,
		"n_valid_negatives": valid_negs.n if valid_negs is not None else 0,
		"wall_time_s": wall,
		"peak_rss_mb": peak_rss_mb(),
		"device": str(device),
		"torch_version": torch.__version__,
		"bpnetlite_version": bpnetlite_version,
	}
	write_json(name + ".run.json", meta)
	return model, meta
