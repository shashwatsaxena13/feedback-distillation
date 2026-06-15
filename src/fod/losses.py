"""FOD loss = masked cross-entropy on the verifier's feedback tokens, scaled by lambda.

Mirrors `verl/workers/utils/losses.py::sft_loss` but reads from `fod_loss_mask`
(so it can coexist with the PPO `response_mask` in a unified batch) and scales
the result by `lambda_fod` so a single `loss.backward()` produces the
combined gradient `dL/dθ = dL_RLVR/dθ + λ * dL_FOD/dθ`.

The FOD branch never updates the LR scheduler or computes KL — it's plain SFT
on tokens where `fod_loss_mask == 1`, everything else `-100`/zero.
"""

import torch
from tensordict import TensorDict

from verl.utils import tensordict_utils as tu
from verl.utils.dataset.dataset_utils import DatasetPadMode
from verl.utils.torch_functional import masked_sum
from verl.workers.config import ActorConfig


def make_fod_loss(lambda_fod: float):
    """Build a loss_function with `lambda_fod` baked in.

    Returns a callable with the verl `loss_function(config, model_output, data, dp_group)`
    signature, scaled by `lambda_fod` so a single backward() produces λ * ∂L_FOD.
    """

    def fod_loss(config: ActorConfig, model_output, data: TensorDict, dp_group=None):
        pad_mode = tu.get_non_tensor_data(data=data, key="pad_mode", default=DatasetPadMode.NO_PADDING)
        dp_size = data["dp_size"]
        batch_num_tokens = data["batch_num_tokens"]

        log_prob = model_output["log_probs"]

        if pad_mode == DatasetPadMode.NO_PADDING:
            # Same shift-by-one convention as sft_loss: log_prob[i] predicts token i+1,
            # so the loss mask (which marks scored TARGET positions) gets rolled left by 1
            # to align with the log_prob it should weight.
            loss_mask = data["fod_loss_mask"]
            log_prob_flatten = log_prob.values()
            loss_mask_flatten = loss_mask.values()
            loss_mask_flatten = torch.roll(loss_mask_flatten, shifts=-1, dims=0)
            ce = -masked_sum(log_prob_flatten, loss_mask_flatten) / batch_num_tokens * dp_size
        else:
            fod_mask = data["fod_loss_mask"].to(bool)
            ce = -masked_sum(log_prob, fod_mask) / batch_num_tokens * dp_size

        scaled = lambda_fod * ce
        metrics = {
            "actor/fod_loss": ce.detach(),
            "actor/fod_loss_scaled": scaled.detach(),
            "actor/fod_lambda": lambda_fod,
        }
        return scaled, metrics

    return fod_loss
