"""Validation loss and metrics for ChromBPNet training.

`ValidationEvaluator` computes the quantity used for model selection (the
validation loss) and the logged validation metrics. The arithmetic is kept as it
was in the official recipe, so the same weights give the same validation losses.
"""

import numpy
import torch
import torch.nn.functional as F

from .losses import MNLLLoss
from .performance import pearson_corr
from .windows import cropped_outputs, one_hot_from_indices


class ValidationEvaluator:
	"""Validation loss and metrics for a plain BPNet or for an accessibility model combined with a bias model.

	`segments` is a list of (WindowData, precomputed bias outputs) pairs. The
	bias outputs come from `precompute_bias` and are None when there is no bias model.
	"""

	def __init__(self, accessibility, bias, segments, device, count_weight, batch_size=64):
		self.acc = accessibility
		self.bias = bias
		self.device = device
		self.weight = float(count_weight)
		self.batch_size = int(batch_size)
		self.segments = segments

	@staticmethod
	@torch.no_grad()
	def precompute_bias(bias, data, device, batch_size=64):
		"""Bias-model profile and log-counts for every window in `data`, computed once.

		The bias model is frozen, so its outputs do not change between validation passes.
		Returns None when there are no windows.
		"""
		if bias is None:
			return [None] * data.n
		bias.eval()
		profiles = []
		logcounts_list = []
		for start in range(0, data.n, batch_size):
			end = min(start + batch_size, data.n)
			X = one_hot_from_indices(data.bases[start:end], device=device)
			profile, logcounts = cropped_outputs(bias, X)
			profiles.append(profile.detach().cpu())
			logcounts_list.append(logcounts.detach().cpu())
		if not profiles:
			return None
		return (torch.cat(profiles, dim=0), torch.cat(logcounts_list, dim=0))

	@torch.no_grad()
	def evaluate(self, batch_size=None):
		"""Validation metrics over all segments, or None when there are no windows.

		val_loss = mean profile MNLL + count_loss_weight * mean squared error of the
		log-counts, where the MNLL and the squared error are summed over the windows
		and divided by the number of windows. This is the quantity used for model selection.
		"""
		batch_size = self.batch_size if batch_size is None else batch_size
		self.acc.eval()
		total_n = 0
		sum_mnll = 0.0
		sum_mse = 0.0
		sum_profile_pearson = 0.0
		predicted_counts = []
		true_counts = []
		for data, bias_precomputed in self.segments:
			if data is None or data.n == 0:
				continue
			for start in range(0, data.n, batch_size):
				end = min(start + batch_size, data.n)
				X = one_hot_from_indices(data.bases[start:end], device=self.device)
				y = torch.as_tensor(data.counts[start:end], dtype=torch.float32, device=self.device)
				acc_profile, acc_logcounts = cropped_outputs(self.acc, X)
				if self.bias is not None:
					bias_profile = bias_precomputed[0][start:end].to(self.device)
					bias_logcounts = bias_precomputed[1][start:end].to(self.device)
					log_probs = F.log_softmax(acc_profile + bias_profile, dim=-1)
					logcounts = torch.logsumexp(
						torch.stack([acc_logcounts, bias_logcounts], dim=0), dim=0).reshape(-1)
				else:
					log_probs = F.log_softmax(acc_profile, dim=-1)
					logcounts = acc_logcounts.reshape(-1)
				nll = MNLLLoss(log_probs, y)
				true_log = torch.log(y.sum(dim=-1) + 1)
				squared_error = (true_log - logcounts) ** 2
				profile_pearson = pearson_corr(torch.exp(log_probs), y)
				sum_mnll += float(nll.sum().item())
				sum_mse += float(squared_error.sum().item())
				sum_profile_pearson += float(profile_pearson.sum().item())
				total_n += int(end - start)
				predicted_counts.append(logcounts.detach().cpu().numpy())
				true_counts.append(true_log.detach().cpu().numpy())
		if total_n == 0:
			return None
		mean_mnll = sum_mnll / total_n
		mean_mse = sum_mse / total_n
		val_loss = mean_mnll + self.weight * mean_mse
		predicted_all = numpy.concatenate(predicted_counts)
		true_all = numpy.concatenate(true_counts)
		return {
			"val_loss": float(val_loss),
			"val_profile_mnll": float(mean_mnll),
			"val_profile_pearson": float(sum_profile_pearson / total_n),
			"val_count_pearson": float(pearson_corr(
				torch.as_tensor(predicted_all, dtype=torch.float64),
				torch.as_tensor(true_all, dtype=torch.float64),
			)),
			"val_count_mse": float(mean_mse),
		}
