"""ChromBPNet training: the single training loop and the official-recipe pipelines.

`fit_loop` is the one training loop for ChromBPNet models. It serves both the
bias-model stage (`bias=None`) and the accessibility stage (frozen bias model
combined into the predictions). `fit_bias` and `fit_chrombpnet` prepare the
data from files, build and initialise the models, call the loop, and write the
model files and the `.run.json` summary.
"""

import json
import os
import platform
import resource
import time

import numpy
import torch
import torch.nn as nn

from .bpnet import BPNet
from .chrombpnet import ChromBPNet
from .chrombpnet_data import (
	apply_bias_rescale,
	compute_bias_rescale_delta,
	prepare_accessibility,
	prepare_bias,
)
from .logging import Logger
from .losses import _mixture_loss
from .samplers import AllNegativesEpochSampler, OfficialEpochSampler
from .validation import ValidationEvaluator
from .windows import cropped_outputs, one_hot_from_indices


def init_weights_keras(model):
	"""Initialise every Conv1d and Linear with Glorot-uniform weights and zero biases (Keras defaults)."""
	for module in model.modules():
		if isinstance(module, (nn.Conv1d, nn.Linear)):
			nn.init.xavier_uniform_(module.weight)
			if module.bias is not None:
				nn.init.zeros_(module.bias)
	return model


def freeze_model(model):
	"""Turn off gradients for all parameters and put the model in evaluation mode."""
	for parameter in model.parameters():
		parameter.requires_grad_(False)
	model.eval()
	return model


def peak_rss_mb():
	"""Peak resident memory of this process in MB (macOS reports bytes, Linux kilobytes)."""
	max_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
	if platform.system() == "Darwin":
		return max_rss / (1024.0 * 1024.0)
	return max_rss / 1024.0


def _jsonable(obj):
	"""Recursively convert numpy and non-finite values into JSON-serialisable Python values."""
	if isinstance(obj, dict):
		return {str(key): _jsonable(value) for key, value in obj.items()}
	if isinstance(obj, (list, tuple)):
		return [_jsonable(value) for value in obj]
	if isinstance(obj, (numpy.integer,)):
		return int(obj)
	if isinstance(obj, (numpy.floating,)):
		value = float(obj)
		return value if numpy.isfinite(value) else None
	if isinstance(obj, (numpy.bool_,)):
		return bool(obj)
	if isinstance(obj, float):
		return obj if numpy.isfinite(obj) else None
	if isinstance(obj, numpy.ndarray):
		return _jsonable(obj.tolist())
	return obj


def write_json(path, obj):
	"""Write `obj` as indented JSON with sorted keys; NaN and infinity become null."""
	with open(path, "w") as handle:
		json.dump(_jsonable(obj), handle, indent=2, sort_keys=True)


def _state_to_cpu(model):
	"""A detached CPU copy of the model's state dict."""
	return {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()}


def _load_state(model, state, device):
	"""Load a state dict (from `_state_to_cpu`) onto `device`."""
	model.load_state_dict({name: tensor.to(device) for name, tensor in state.items()})
	return model


def load_bias_model(path):
	"""Load a bias BPNet from an official ChromBPNet .h5 file or a torch-pickled BPNet or ChromBPNet."""
	path = str(path)
	lower = path.lower()
	if lower.endswith(".h5") or lower.endswith(".hdf5"):
		return BPNet.from_chrombpnet(path)
	obj = torch.load(path, map_location="cpu", weights_only=False)
	if hasattr(obj, "bias") and hasattr(obj, "accessibility"):
		return obj.bias
	return obj


def predict_profile_and_counts(model, bias, X):
	"""Profile logits [B, OUT_WINDOW] and log-counts [B, 1] for one training batch.

	With `bias=None` these are the model's own outputs (bias-model stage). With a
	frozen bias model they are the accessibility profile plus the bias profile, and
	the log-sum-exp of the two log-count predictions (accessibility stage).
	"""
	acc_profile, acc_logcounts = cropped_outputs(model, X)
	if bias is None:
		return acc_profile, acc_logcounts
	with torch.no_grad():
		bias_profile, bias_logcounts = cropped_outputs(bias, X)
	profile = acc_profile + bias_profile
	logcounts = torch.logsumexp(torch.stack([acc_logcounts, bias_logcounts], dim=0), dim=0)
	return profile, logcounts


def fit_loop(model, training_data, optimizer, count_loss_weight, bias=None, validator=None,
	max_epochs=50, early_stopping=5, device=None, name=None, verbose=True):
	"""Train `model` (a BPNet). With `bias=None` this is the bias-model stage; with a frozen bias BPNet it is the
	accessibility stage, where predictions are combined with the bias model's before the loss.

	Each epoch draws one pass of batches from `training_data.iter_epoch()`, takes one optimiser
	step per batch on the mixture loss (profile MNLL + count_loss_weight * count MSE), then
	runs `validator.evaluate()` if a validator is given. The best state by validation loss is
	kept and restored at the end. Training stops after `early_stopping` epochs without
	improvement. If `name` is given, the log is saved to `{name}.log` after every epoch.

	Returns a dict with the step and epoch counts, early-stopping information, the best
	validation loss, and `validation_history`, one dict per epoch. The training losses in
	that history are those of the epoch's last batch.
	"""
	device = torch.device(device) if device else next(model.parameters()).device
	logger = Logger(["Epoch", "Iteration", "Training Time",
		"Validation Time", "Training MNLL", "Training Count MSE",
		"Validation MNLL", "Validation Profile Pearson",
		"Validation Count Pearson", "Validation Count MSE", "Saved?"],
		verbose=verbose)
	logger.start()

	best_loss = float("inf")
	best_state = None
	best_epoch = None
	best_val_loss = None
	early_stopped = False
	wait = 0
	global_step = 0
	epochs_run = 0
	n_validation_ticks = 0
	steps_per_epoch = None
	validation_history = []
	nan = float("nan")

	for epoch in range(max_epochs):
		epochs_run = epoch + 1
		epoch_steps = 0
		last_profile_loss, last_count_loss, last_loss = nan, nan, nan
		train_start = time.time()
		for iteration, (bases, counts) in enumerate(training_data.iter_epoch()):
			X = one_hot_from_indices(bases, device=device)
			y = torch.as_tensor(counts, dtype=torch.float32, device=device)
			model.train()
			optimizer.zero_grad()
			profile_logits, logcounts = predict_profile_and_counts(model, bias, X)
			profile_loss, count_loss, loss = _mixture_loss(
				y, profile_logits, logcounts, count_loss_weight)
			loss.backward()
			optimizer.step()
			global_step += 1
			epoch_steps += 1
			last_profile_loss = float(profile_loss.item())
			last_count_loss = float(count_loss.item())
			last_loss = float(loss.item())
		train_time = time.time() - train_start

		if steps_per_epoch is None:
			steps_per_epoch = epoch_steps

		valid_start = time.time()
		is_best = False
		metrics = validator.evaluate() if validator is not None else None
		if metrics is not None:
			n_validation_ticks += 1
			is_best = metrics["val_loss"] < best_loss
			if is_best:
				best_loss = metrics["val_loss"]
				best_val_loss = metrics["val_loss"]
				best_state = _state_to_cpu(model)
				best_epoch = epoch
				wait = 0
			else:
				wait += 1
		valid_time = time.time() - valid_start

		def metric_value(key):
			return metrics[key] if metrics is not None else nan

		logger.add([
			epoch,
			global_step,
			train_time,
			valid_time,
			last_profile_loss,
			last_count_loss,
			metric_value("val_profile_mnll"),
			metric_value("val_profile_pearson"),
			metric_value("val_count_pearson"),
			metric_value("val_count_mse"),
			is_best,
		])
		if name is not None:
			logger.save(name + ".log")

		validation_history.append({
			"epoch": epoch,
			"val_loss": metric_value("val_loss"),
			"val_profile_mnll": metric_value("val_profile_mnll"),
			"val_count_mse": metric_value("val_count_mse"),
			"val_profile_pearson": metric_value("val_profile_pearson"),
			"val_count_pearson": metric_value("val_count_pearson"),
			"train_profile_loss": last_profile_loss,
			"train_count_loss": last_count_loss,
			"train_loss": last_loss,
		})
		if early_stopping is not None and wait >= early_stopping:
			early_stopped = True
			break

	if best_state is not None:
		_load_state(model, best_state, device)

	return {
		"steps": global_step,
		"steps_per_epoch": steps_per_epoch,
		"epochs_run": epochs_run,
		"early_stopped": early_stopped,
		"n_validation_ticks": n_validation_ticks,
		"best_epoch": best_epoch,
		"best_val_loss": best_val_loss,
		"validation_history": validation_history,
	}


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
	"""Train a ChromBPNet bias model with the official recipe. Returns (model, meta).

	Writes `{name}.torch` (the bias model), `{name}.log` (per-epoch log) and
	`{name}.run.json` (the run summary, including `validation_history`).
	"""
	from . import __version__ as bpnetlite_version

	start_time = time.time()
	seed = int(random_state) if random_state is not None else int(numpy.random.randint(0, 2**31 - 1))
	device = torch.device(device) if device else torch.device("cuda" if torch.cuda.is_available() else "cpu")

	prepared = prepare_bias(
		sequences,
		signal,
		loci,
		negatives,
		training_chroms,
		validation_chroms,
		bias_threshold_factor=bias_threshold_factor,
		outlier_threshold=outlier_threshold,
	)
	info = prepared["info"]
	count_weight = float(prepared["count_weight"])

	torch.manual_seed(seed)
	model = BPNet(
		n_filters=n_filters, n_layers=n_layers, n_outputs=1, n_control_tracks=0,
		count_loss_weight=count_weight, name=name, verbose=False,
	)
	init_weights_keras(model)
	model = model.to(device)
	optimizer = torch.optim.Adam(model.parameters(), lr=lr, eps=1e-7)

	sampler = AllNegativesEpochSampler(prepared["train_negatives"], batch_size=batch_size, seed=seed)
	validator = ValidationEvaluator(
		model,
		None,
		[(prepared["valid_negatives"], None)],
		device,
		count_weight,
		batch_size=batch_size,
	)

	result = fit_loop(
		model, sampler, optimizer, count_weight, bias=None, validator=validator,
		max_epochs=max_epochs, early_stopping=early_stopping, device=device,
		name=name, verbose=verbose,
	)

	torch.save(model.cpu(), name + ".torch")
	model.to(device)

	meta = {
		"run_id": name,
		"stage": "bias",
		"seed": seed,
		"n_filters": n_filters,
		"n_layers": n_layers,
		"count_weight": count_weight,
		"cutoff": prepared["cutoff"],
		"bias_info": info,
		"region_counts": prepared["region_counts"],
		"max_epochs": max_epochs,
		"wall_time_s": time.time() - start_time,
		"peak_rss_mb": peak_rss_mb(),
		"device": str(device),
		"torch_version": torch.__version__,
		"bpnetlite_version": bpnetlite_version,
	}
	meta.update(result)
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
	"""Train the accessibility model of a ChromBPNet with the official recipe. Returns (model, meta).

	`bias_model` is a trained bias BPNet, or a path to a `.torch` or official `.h5` bias
	model. The bias model is optionally rescaled on the rescale negatives, then frozen.
	Writes `{name}.torch` (the ChromBPNet), `{name}.accessibility.torch`, `{name}.bias.torch`,
	`{name}.log` and `{name}.run.json`.
	"""
	from . import __version__ as bpnetlite_version

	start_time = time.time()
	seed = int(random_state) if random_state is not None else int(numpy.random.randint(0, 2**31 - 1))
	device = torch.device(device) if device else torch.device("cuda" if torch.cuda.is_available() else "cpu")

	prepared = prepare_accessibility(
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
	count_weight = float(prepared["count_weight"])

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
			prepared["rescale_negatives_df"],
			prepared["rescale_negatives_centres"],
			device,
		)
		apply_bias_rescale(bias, delta)
	freeze_model(bias)
	bias.eval()

	optimizer = torch.optim.Adam(accessibility.parameters(), lr=lr, eps=1e-7)

	train_peaks = prepared["train_peaks"]
	sampler = OfficialEpochSampler(
		train_peaks,
		prepared["train_negatives"],
		jitter=max_jitter,
		ratio=negative_ratio,
		batch_size=batch_size,
		seed=seed,
	)

	n_train_peaks = int(train_peaks.n)
	n_negatives_per_epoch = int(sampler.ratio * n_train_peaks)
	train_negative_fraction = n_negatives_per_epoch / (n_train_peaks + n_negatives_per_epoch)

	valid_peaks = prepared["valid_peaks"]
	valid_negatives = prepared["valid_negatives"]
	segments = [
		(valid_peaks, ValidationEvaluator.precompute_bias(bias, valid_peaks, device)),
	]
	if valid_negatives is not None and valid_negatives.n > 0:
		segments.append(
			(valid_negatives, ValidationEvaluator.precompute_bias(bias, valid_negatives, device))
		)
	validator = ValidationEvaluator(
		accessibility, bias, segments, device, count_weight, batch_size=batch_size
	)

	model = ChromBPNet(bias, accessibility, name=name)
	result = model.fit(
		sampler,
		optimizer,
		validator=validator,
		max_epochs=max_epochs,
		early_stopping=early_stopping,
		device=device,
		verbose=verbose,
	)

	model.cpu()
	torch.save(model, name + ".torch")
	torch.save(accessibility, name + ".accessibility.torch")
	torch.save(bias, name + ".bias.torch")
	model.to(device)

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
		"region_counts": prepared["region_counts"],
		"train_negative_fraction": float(train_negative_fraction),
		"count_weight": count_weight,
		"outlier_info": prepared.get("outlier_info"),
		"valid_selection_info": prepared.get("valid_selection_info"),
		"bias_rescale": bool(rescale_bias),
		"bias_delta": delta,
		"bias_rescale_n_negatives": n_rescale,
		"bias_model_path": str(bias_model) if isinstance(bias_model, (str, os.PathLike)) else None,
		"max_epochs": max_epochs,
		"n_valid_peaks": valid_peaks.n if valid_peaks is not None else 0,
		"n_valid_negatives": valid_negatives.n if valid_negatives is not None else 0,
		"wall_time_s": time.time() - start_time,
		"peak_rss_mb": peak_rss_mb(),
		"device": str(device),
		"torch_version": torch.__version__,
		"bpnetlite_version": bpnetlite_version,
	}
	meta.update(result)
	write_json(name + ".run.json", meta)
	return model, meta
