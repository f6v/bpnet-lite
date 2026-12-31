"""Official-recipe data preparation for ChromBPNet training.

Region filtering, count-based outlier trimming, count-weight derivation and the
bias-model rescaling, following the official ChromBPNet pipeline. Every step
keeps the operation order of the recipe, so the same inputs give the same
training sets and the same count weights.
"""

import numpy
import pandas
import pyBigWig
import torch

from .regions import centres, edge_filter, filter_chroms, read_bed10
from .samplers import sample_indices_without_replacement
from .windows import (
	IN_WINDOW,
	OUT_WINDOW,
	cropped_outputs,
	genome_lengths,
	load_windows,
	one_hot_from_indices,
	open_genome,
	read_sequence_windows,
	read_window_sums,
)


def _open_inputs(genome_path, signal_path, peaks_path, negatives_path):
	"""Open the genome and the bigWig, and read the peak and negative BED files."""
	genome = open_genome(genome_path)
	bigwig = pyBigWig.open(str(signal_path))
	chrom_sizes = genome_lengths(genome)
	peaks = read_bed10(peaks_path)
	negatives = read_bed10(negatives_path)
	return genome, bigwig, chrom_sizes, peaks, negatives


def _subset_by_chroms(regions, region_centres, chroms):
	"""Rows (and matching centres) whose chromosome is in `chroms`."""
	mask = regions["chrom"].astype(str).isin(set(chroms)).to_numpy()
	return regions.loc[mask].reset_index(drop=True), numpy.asarray(region_centres)[mask]


def _load_recipe_windows(genome, bigwig, regions, locus_centres, jitter, strict_end, chrom_sizes):
	"""`load_windows` with the recipe's 2114-bp sequence and 1000-bp count windows."""
	return load_windows(
		genome,
		bigwig,
		regions["chrom"],
		locus_centres,
		IN_WINDOW,
		OUT_WINDOW,
		jitter=jitter,
		strict_end=strict_end,
		chrom_sizes=chrom_sizes,
	)


def filter_count_outliers(
	peak_regions,
	peak_centres,
	negative_regions,
	negative_centres,
	bigwig,
	sample_seed=1234,
	negative_ratio=0.1,
	cap_seed=1,
	outlier_threshold=0.9999,
):
	"""Count-based filtering of peaks and negatives, as in the official hyper-parameter search.

	Counts are bigWig sums over 1000-bp windows centred on each locus. A pool of
	peak counts plus `negative_ratio` x n_peaks sampled negative counts sets two-sided
	quantile thresholds (`outlier_threshold` and its complement). Peaks and negatives
	outside them are dropped. The count weight is median(pool) / 10, floored at 1.
	Finally the negatives are capped to the number of kept peaks.

	Returns (kept peak regions, kept peak centres, capped negative regions,
	capped negative centres, info dict, pre-cap negative regions, pre-cap negative centres).
	"""
	peak_counts = read_window_sums(bigwig, peak_regions["chrom"], peak_centres, 1000)
	negative_counts = read_window_sums(bigwig, negative_regions["chrom"], negative_centres, 1000)
	n_sampled_negatives = int(negative_ratio * len(peak_counts))
	sampled_negative_indices = sample_indices_without_replacement(
		len(negative_counts), n_sampled_negatives, sample_seed
	)
	if n_sampled_negatives > 0:
		pooled_counts = numpy.concatenate([peak_counts, negative_counts[sampled_negative_indices]])
	else:
		pooled_counts = peak_counts
	upper = float(numpy.quantile(pooled_counts, outlier_threshold))
	lower = float(numpy.quantile(pooled_counts, 1 - outlier_threshold))
	peak_keep = (peak_counts < upper) & (peak_counts > lower)
	negative_keep = (negative_counts < upper) & (negative_counts > lower)

	weight_mask = (pooled_counts <= upper) & (pooled_counts >= lower)
	if weight_mask.any():
		count_weight = float(numpy.median(pooled_counts[weight_mask]) / 10.0)
	else:
		count_weight = float("nan")
	if count_weight != count_weight:
		raise ValueError("median count weight is NaN")
	if count_weight == 0:
		raise ValueError("counts_loss_weight is zero")
	if count_weight < 1.0:
		count_weight = 1.0

	kept_peaks = peak_regions.loc[peak_keep].reset_index(drop=True)
	kept_peak_centres = numpy.asarray(peak_centres)[peak_keep].astype(numpy.int64)
	kept_negatives = negative_regions.loc[negative_keep].reset_index(drop=True)
	kept_negative_centres = numpy.asarray(negative_centres)[negative_keep].astype(numpy.int64)

	info = {
		"n_peaks_input_tv": int(len(peak_regions)),
		"n_negatives_input_tv": int(len(negative_regions)),
		"n_peaks_after_outlier": int(len(kept_peaks)),
		"n_negatives_after_outlier": int(len(kept_negatives)),
		"n_sampled_negatives_for_thresholds": int(n_sampled_negatives),
		"upper_threshold": upper,
		"lower_threshold": lower,
		"outlier_threshold": float(outlier_threshold),
		"official_count_weight_unfloored": float(
			numpy.median(pooled_counts[weight_mask]) / 10.0
		)
		if weight_mask.any()
		else None,
		"official_count_weight": count_weight,
		"outlier_sample_seed": int(sample_seed),
		"cap_seed": int(cap_seed),
		"n_negatives_precap": int(len(kept_negatives)),
	}
	precap_negatives = kept_negatives.copy()
	precap_negative_centres = kept_negative_centres.copy()
	if len(kept_negatives) > len(kept_peaks):
		cap_indices = sample_indices_without_replacement(len(kept_negatives), len(kept_peaks), cap_seed)
		capped_negatives = kept_negatives.iloc[cap_indices].reset_index(drop=True)
		capped_negative_centres = kept_negative_centres[cap_indices]
		info["negatives_capped_to_peaks"] = True
	else:
		capped_negatives = kept_negatives.reset_index(drop=True)
		capped_negative_centres = kept_negative_centres
		info["negatives_capped_to_peaks"] = False
	info["n_negatives_after_cap"] = int(len(capped_negatives))
	return (
		kept_peaks,
		kept_peak_centres,
		capped_negatives,
		capped_negative_centres,
		info,
		precap_negatives,
		precap_negative_centres,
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
	"""Prepare the training and validation windows of the accessibility stage (official recipe).

	Configuration: epoch sampler, unjittered negatives, two-sided count outlier
	filter, count weight median/10, and the official validation selection (all
	validation peaks, plus a fixed sample of `negative_ratio` x n_peaks validation negatives drawn with `seed`).
	Peaks are centred on their summits when `summits` is True, otherwise on their midpoints.

	Returns a dict with the WindowData for the train and validation sets, the
	count weight, the pre-cap negatives used for the bias rescale, region counts and metadata.
	"""
	chroms_by_split = {"train": list(training_chroms), "valid": list(validation_chroms)}
	genome, bigwig, chrom_sizes, peaks, negatives = _open_inputs(
		genome_path, signal_path, peaks_path, negatives_path
	)

	jitter = int(max_jitter)
	strict_end = False
	peak_centre_mode = "summit" if summits else "midpoint"
	negative_mode = "midpoint"

	peaks_train_input = filter_chroms(peaks, chroms_by_split["train"])
	peaks_valid_input = filter_chroms(peaks, chroms_by_split["valid"])
	negatives_train_input = filter_chroms(negatives, chroms_by_split["train"])
	negatives_valid_input = filter_chroms(negatives, chroms_by_split["valid"])

	peak_train_centres = centres(peaks_train_input, peak_centre_mode)
	peak_valid_centres = centres(peaks_valid_input, peak_centre_mode)
	negative_train_centres = centres(negatives_train_input, negative_mode)
	negative_valid_centres = centres(negatives_valid_input, negative_mode)

	peaks_train_valid = pandas.concat([peaks_train_input, peaks_valid_input], ignore_index=True)
	peaks_train_valid_centres = numpy.concatenate([peak_train_centres, peak_valid_centres])
	negatives_train_valid = pandas.concat([negatives_train_input, negatives_valid_input], ignore_index=True)
	negatives_train_valid_centres = numpy.concatenate([negative_train_centres, negative_valid_centres])

	peak_half_width = IN_WINDOW // 2 + jitter
	negative_half_width = IN_WINDOW // 2

	peaks_inside, peaks_inside_centres, _ = edge_filter(
		peaks_train_valid, peaks_train_valid_centres, chrom_sizes, peak_half_width, strict_end
	)
	negatives_inside, negatives_inside_centres, _ = edge_filter(
		negatives_train_valid, negatives_train_valid_centres, chrom_sizes, negative_half_width, strict_end
	)

	region_counts = {
		"peaks_input_train": int(len(peaks_train_input)),
		"peaks_input_valid": int(len(peaks_valid_input)),
		"negatives_input_train": int(len(negatives_train_input)),
		"negatives_input_valid": int(len(negatives_valid_input)),
		"peaks_after_edge_tv": int(len(peaks_inside)),
		"negatives_after_edge_tv": int(len(negatives_inside)),
	}

	(
		kept_peaks,
		kept_peak_centres,
		capped_negatives,
		capped_negative_centres,
		outlier_info,
		precap_negatives,
		precap_negative_centres,
	) = filter_count_outliers(
		peaks_inside,
		peaks_inside_centres,
		negatives_inside,
		negatives_inside_centres,
		bigwig,
		sample_seed=1234,
		negative_ratio=negative_ratio,
		cap_seed=1,
		outlier_threshold=float(outlier_threshold),
	)
	official_weight = outlier_info["official_count_weight"]
	region_counts.update(
		{
			"rescale_set": "outlier_trimmed",
			"rescale_negatives_tv": int(len(precap_negatives)),
			"peaks_after_outlier_tv": outlier_info["n_peaks_after_outlier"],
			"negatives_after_outlier_tv": outlier_info["n_negatives_after_outlier"],
			"negatives_after_cap_tv": outlier_info["n_negatives_after_cap"],
		}
	)

	if official_weight is None:
		raise ValueError("median_div10 requested but no weight was computed")
	count_weight = float(official_weight)

	train_peak_regions, train_peak_centres = _subset_by_chroms(
		kept_peaks, kept_peak_centres, chroms_by_split["train"]
	)
	train_negative_regions, train_negative_centres = _subset_by_chroms(
		capped_negatives, capped_negative_centres, chroms_by_split["train"]
	)

	# official validation selection: every kept validation peak, a seeded sample of validation negatives
	valid_peak_regions, valid_peak_centres = _subset_by_chroms(
		kept_peaks, kept_peak_centres, chroms_by_split["valid"]
	)
	valid_negative_pool, valid_negative_pool_centres = _subset_by_chroms(
		capped_negatives, capped_negative_centres, chroms_by_split["valid"]
	)
	n_valid_negatives_requested = int(negative_ratio * len(valid_peak_regions))
	if len(valid_peak_regions) > 0:
		sampled_indices = sample_indices_without_replacement(
			len(valid_negative_pool), n_valid_negatives_requested, seed
		)
		valid_negative_regions = valid_negative_pool.iloc[sampled_indices].reset_index(drop=True)
		valid_negative_sample_centres = valid_negative_pool_centres[sampled_indices]
	else:
		valid_negative_regions = valid_negative_pool.iloc[:0].reset_index(drop=True)
		valid_negative_sample_centres = valid_negative_pool_centres[:0]
	valid_peaks, keep_valid_peaks = _load_recipe_windows(genome, bigwig, valid_peak_regions, valid_peak_centres, jitter=0, strict_end=strict_end, chrom_sizes=chrom_sizes)
	valid_negatives, _ = _load_recipe_windows(genome, bigwig, valid_negative_regions, valid_negative_sample_centres, jitter=0, strict_end=False, chrom_sizes=chrom_sizes)
	kept_valid_peak_regions = valid_peak_regions.loc[keep_valid_peaks].reset_index(drop=True)
	valid_selection_info = {
		"selection": "official",
		"n_valid_peaks": int(len(kept_valid_peak_regions)),
		"n_valid_negatives_requested": int(n_valid_negatives_requested),
		"n_valid_negatives": int(len(valid_negative_regions)),
		"valid_negative_seed": int(seed),
	}

	# training windows, peaks jittered by max_jitter, negatives not jittered
	train_peaks, _ = _load_recipe_windows(genome, bigwig, train_peak_regions, train_peak_centres, jitter=jitter, strict_end=strict_end, chrom_sizes=chrom_sizes)
	train_negatives, _ = _load_recipe_windows(genome, bigwig, train_negative_regions, train_negative_centres, jitter=0, strict_end=strict_end, chrom_sizes=chrom_sizes)

	region_counts.update(
		{
			"peaks_train_used": int(len(train_peaks)),
			"negatives_train_used": int(len(train_negatives)),
			"valid_peaks_used": int(len(kept_valid_peak_regions)),
			"valid_negatives_used": int(len(valid_negatives)),
		}
	)

	bigwig.close()
	genome.close()

	return {
		"train_peaks": train_peaks,
		"train_negatives": train_negatives,
		"valid_peaks": valid_peaks,
		"valid_negatives": valid_negatives,
		"rescale_negatives_df": precap_negatives,
		"rescale_negatives_centres": precap_negative_centres,
		"count_weight": count_weight,
		"official_count_weight": official_weight,
		"outlier_info": outlier_info,
		"region_counts": region_counts,
		"valid_selection_info": valid_selection_info,
		"n_train_peaks": int(len(train_peaks)),
		"n_train_negatives": int(len(train_negatives)),
		"n_valid_peaks": int(len(valid_peaks)),
		"n_valid_negatives": int(0 if valid_negatives is None else len(valid_negatives)),
		"peaks_input_train_df": peaks_train_input,
		"centres_meta": {"peaks": peak_centre_mode, "negatives": negative_mode},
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
	"""Prepare the negatives of the bias-model stage (official recipe).

	The count cutoff is the 1st percentile of peak counts times
	`bias_threshold_factor`. Negatives below the cutoff are trimmed to the
	central `outlier_threshold` quantile range. The count weight is
	median(remaining counts) / 10, floored at 1.

	Returns a dict with the train and validation WindowData, the cutoff, the count
	weight, the region counts and the run information.
	"""
	chroms_by_split = {"train": list(training_chroms), "valid": list(validation_chroms)}
	genome, bigwig, chrom_sizes, peaks, negatives = _open_inputs(
		genome_path, signal_path, peaks_path, negatives_path
	)
	threshold_factor = float(bias_threshold_factor)

	info = {"bias_recipe": "official", "bias_threshold_factor": threshold_factor}
	negative_mode = "midpoint"
	train_and_valid = chroms_by_split["train"] + chroms_by_split["valid"]

	peaks_train_valid = filter_chroms(peaks, train_and_valid)
	peak_centres = centres(peaks_train_valid, "summit")
	peak_regions, peak_centres, _ = edge_filter(
		peaks_train_valid, peak_centres, chrom_sizes, IN_WINDOW // 2, False
	)
	peak_counts = read_window_sums(bigwig, peak_regions["chrom"], peak_centres, OUT_WINDOW)
	negatives_train_valid = filter_chroms(negatives, train_and_valid)
	negative_centres = centres(negatives_train_valid, negative_mode)
	negative_regions, negative_centres, _ = edge_filter(
		negatives_train_valid, negative_centres, chrom_sizes, IN_WINDOW // 2, False
	)
	negative_counts = read_window_sums(bigwig, negative_regions["chrom"], negative_centres, OUT_WINDOW)
	cutoff = float(numpy.quantile(peak_counts, 0.01) * threshold_factor)
	if not cutoff > 0:
		raise ValueError(f"official bias cutoff is not positive: {cutoff}")
	below_cutoff_counts = negative_counts[negative_counts < cutoff]
	if len(below_cutoff_counts) == 0:
		raise ValueError("no negatives remain after official bias cutoff")
	upper = float(numpy.quantile(below_cutoff_counts, outlier_threshold))
	lower = float(numpy.quantile(below_cutoff_counts, 1 - outlier_threshold))
	keep_mask = (negative_counts < upper) & (negative_counts > lower)
	kept_regions = negative_regions.loc[keep_mask].reset_index(drop=True)
	kept_centres = negative_centres[keep_mask]
	weight_mask = (below_cutoff_counts < upper) & (below_cutoff_counts > lower)
	if not weight_mask.any():
		raise ValueError("bias count weight mask is empty")
	weight = float(numpy.median(below_cutoff_counts[weight_mask]) / 10.0)
	if weight == 0:
		raise ValueError("bias counts_loss_weight is zero")
	if weight < 1.0:
		weight = 1.0

	train_mask = kept_regions["chrom"].astype(str).isin(set(chroms_by_split["train"])).to_numpy()
	valid_mask = kept_regions["chrom"].astype(str).isin(set(chroms_by_split["valid"])).to_numpy()
	train_regions = kept_regions.loc[train_mask].reset_index(drop=True)
	train_centres = kept_centres[train_mask]
	valid_regions = kept_regions.loc[valid_mask].reset_index(drop=True)
	valid_centres = kept_centres[valid_mask]
	train_negatives, _ = _load_recipe_windows(genome, bigwig, train_regions, train_centres, jitter=0, strict_end=False, chrom_sizes=chrom_sizes)
	valid_negatives, _ = _load_recipe_windows(genome, bigwig, valid_regions, valid_centres, jitter=0, strict_end=False, chrom_sizes=chrom_sizes)
	region_counts = {
		"peaks_tv_input": int(len(peaks_train_valid)),
		"peaks_tv_after_edge": int(len(peak_regions)),
		"negatives_tv_input": int(len(negatives_train_valid)),
		"negatives_tv_after_edge": int(len(negative_regions)),
		"negatives_tv_after_cutoff": int(len(below_cutoff_counts)),
		"negatives_tv_after_outlier": int(len(kept_regions)),
		"negatives_train_used": int(len(train_negatives)),
		"negatives_valid_used": int(len(valid_negatives)),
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
		"train_negatives": train_negatives,
		"valid_negatives": valid_negatives,
		"count_weight": weight,
		"cutoff": cutoff,
		"region_counts": region_counts,
		"n_train": int(len(train_negatives)),
		"n_valid": int(len(valid_negatives)),
		"info": info,
	}

	bigwig.close()
	genome.close()
	return out


def compute_bias_rescale_delta(
	bias_model,
	genome_path,
	signal_path,
	negative_regions,
	negative_centres,
	device,
	batch_size=256,
):
	"""Mean offset between observed and predicted bias log-counts (official adjust_bias_model_logcounts).

	delta = mean over the rescale negatives of log(1 + observed 1000-bp count) minus
	the bias model's predicted log-count. Returns (delta, number of negatives used).
	"""
	if len(negative_regions) == 0:
		return 0.0, 0
	genome = open_genome(genome_path)
	bigwig = pyBigWig.open(str(signal_path))
	chrom_sizes = genome_lengths(genome)
	regions, kept_centres, _ = edge_filter(
		negative_regions, negative_centres, chrom_sizes, IN_WINDOW // 2, False
	)
	n_kept = len(regions)
	if n_kept == 0:
		bigwig.close()
		genome.close()
		return 0.0, 0
	bias_model.eval()
	delta_sum = 0.0
	for start in range(0, n_kept, batch_size):
		end = min(start + batch_size, n_kept)
		batch_centres = kept_centres[start:end]
		chroms = regions["chrom"].to_numpy()[start:end]
		bases = read_sequence_windows(
			genome, chroms, batch_centres - IN_WINDOW // 2, batch_centres + IN_WINDOW // 2
		)
		observed_sums = read_window_sums(bigwig, chroms, batch_centres, OUT_WINDOW)
		X = one_hot_from_indices(bases, device=device)
		with torch.no_grad():
			_, logcounts = cropped_outputs(bias_model, X)
		predicted = logcounts.detach().cpu().numpy().reshape(-1).astype(numpy.float64)
		delta_sum += float(numpy.sum(numpy.log1p(observed_sums) - predicted))
	bigwig.close()
	genome.close()
	return delta_sum / n_kept, n_kept


def apply_bias_rescale(bias_model, delta):
	"""Add `delta` to the bias model's count bias in place; returns delta as a float."""
	with torch.no_grad():
		bias_model.linear.bias.add_(float(delta))
	return float(delta)
