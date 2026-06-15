"""Subclassed worker that adds the FOD loss term to the GRPO actor update.

Two layers of subclassing:

1. `FODTrainingWorker(TrainingWorker)`: overrides the per-minibatch training step.
   The new path mirrors verl's `TrainingWorker.train_mini_batch` (engine_workers.py:234-321)
   — iterating `ppo_mini_batch_size × ppo_epochs` minibatches and calling
   `train_batch` per minibatch — but the per-minibatch step does PPO fwd-bwd
   THEN FOD fwd-bwd THEN one optimizer step, so each minibatch performs a
   combined-gradient update. This preserves PPO's ratio drift across minibatches
   (so `actor/ppo_kl` and `pg_clipfrac` are nonzero as expected).

2. `FODActorRolloutRefWorker(ActorRolloutRefWorker)`: overrides `update_actor`
   to extract the feedback fields from the incoming batch, attach them on the
   actor, then call the actor's minibatch-aware FOD train method.

No verl source files are modified.
"""

from itertools import chain
from typing import Optional

import torch
from codetiming import Timer
from tensordict import NonTensorData, TensorDict

from verl.single_controller.base.decorator import Dispatch, make_nd_compute_dataproto_dispatch_fn, register
from verl.utils import tensordict_utils as tu
from verl.utils.metric import AggregationType, Metric
from verl.utils.profiler import DistProfiler
from verl.utils.py_functional import append_to_dict
from verl.utils.tensordict_utils import maybe_fix_3d_position_ids
from verl.workers.engine_workers import ActorRolloutRefWorker, TrainingWorker, _with_routing_replay_flag


class FODTrainingWorker(TrainingWorker):
    """Adds an FOD-aware minibatch loop. Per minibatch: PPO fwd-bwd + FOD fwd-bwd
    + optimizer step (so each step applies a combined gradient).
    """

    # Chunk size for the FOD forward (per minibatch slice).
    # With verl's fused `linear_cross_entropy` we never materialize the
    # [chunk × L × V] logits tensor — only [chunk × L × hidden_size] hidden
    # states pass through (chunk=32, L=2048, H=2560 → ~320MB per chunk).
    # Bigger chunks → fewer FSDP all-gather / scatter cycles per minibatch.
    FOD_CHUNK_SIZE = 32

    def train_mini_batch_with_fod(
        self,
        data: TensorDict,
        fod_tensors: dict,
        lambda_fod: float,
    ) -> Optional[TensorDict]:
        """Mirrors `TrainingWorker.train_mini_batch` but does PPO+FOD per minibatch.

        Replicates the minibatch iteration semantics of verl's stock path:
        - splits `data` into `ppo_mini_batch_size × ppo_epochs` minibatches
        - for each minibatch: zero_grad → PPO fwd-bwd on minibatch
                              → FOD fwd-bwd on a slice of fod_tensors
                              → optimizer step
        - aggregates metrics across minibatches.

        `fod_tensors` is the FULL feedback batch (e.g. 192 examples); it is
        sliced into one chunk per minibatch so each minibatch contributes its
        share of the FOD gradient. All FOD tensors are assumed on the compute
        device already (caller's responsibility).
        """
        maybe_fix_3d_position_ids(data)
        batch_size_per_dp = data.shape[0]

        # Pop the same scheduling knobs the parent pops.
        disable_auto_offload = tu.pop(data, key="disable_auto_offload", default=False)
        mini_batch_size = tu.pop(data, key="mini_batch_size", default=None)
        num_mini_batch = tu.pop(data, key="num_mini_batch", default=None)
        epochs = tu.pop(data, key="epochs", default=1)
        seed = tu.pop(data, key="seed", default=42)
        dataloader_kwargs = tu.pop(data, key="dataloader_kwargs", default={})

        assert mini_batch_size is not None or num_mini_batch is not None
        if mini_batch_size is None:
            assert batch_size_per_dp % num_mini_batch == 0
            mini_batch_size_per_gpu = batch_size_per_dp // num_mini_batch
        else:
            assert mini_batch_size % self.engine.get_data_parallel_size() == 0
            mini_batch_size_per_gpu = mini_batch_size // self.engine.get_data_parallel_size()

        # Iterator over rollout minibatches × epochs.
        dataloader = tu.make_iterator(
            data,
            mini_batch_size=mini_batch_size_per_gpu,
            epochs=epochs,
            seed=seed + self.engine.get_data_parallel_rank(),
            dataloader_kwargs=dataloader_kwargs,
        )
        total_num_iterations = data.shape[0] // mini_batch_size_per_gpu * epochs

        # Slice FOD into one chunk per outer iteration so each minibatch gets
        # a roughly equal share of the FOD signal. The slicing is along the
        # batch dim only — full-sequence per example.
        n_fb = fod_tensors["input_ids"].shape[0]
        if total_num_iterations > 0:
            fod_slice_size = max(1, (n_fb + total_num_iterations - 1) // total_num_iterations)
        else:
            fod_slice_size = n_fb

        output_lst = []
        with (
            self.engine.train_mode(disable_auto_offload=disable_auto_offload),
            Timer(name="train_batch_with_fod", logger=None),
        ):
            for batch_idx, mini_batch_td in enumerate(dataloader):
                # Compute global_token_num for MFU bookkeeping (mirrors parent).
                if "input_ids" in mini_batch_td:
                    global_token_num = mini_batch_td["input_ids"].offsets().diff().tolist()
                    global_token_num_output = [None] * torch.distributed.get_world_size(
                        self.engine.get_data_parallel_group()
                    )
                    torch.distributed.all_gather_object(
                        global_token_num_output, global_token_num, self.engine.get_data_parallel_group()
                    )
                    global_token_num = [x for xs in global_token_num_output for x in xs]
                else:
                    global_token_num = None

                tu.assign_non_tensor(
                    mini_batch_td,
                    global_token_num=NonTensorData(global_token_num),
                    update_lr_scheduler=batch_idx == total_num_iterations - 1,
                    disable_auto_offload=True,
                )

                # Slice FOD for this minibatch (with wrap-around if fewer FOD rows than iterations).
                start = (batch_idx * fod_slice_size) % max(1, n_fb)
                end = min(start + fod_slice_size, n_fb)
                fod_slice = {k: v[start:end] for k, v in fod_tensors.items()} if n_fb > 0 else None

                actor_output = self._train_batch_with_fod_single(
                    mini_batch_td, fod_slice, lambda_fod
                )
                if actor_output is not None:
                    output_lst.append(actor_output)

            # Aggregate per-minibatch metrics (mirrors engine_workers.py:303-318).
            if self.engine.is_mp_src_rank_with_outputs():
                actor_output = [tu.get(output, "metrics") for output in output_lst]
                metrics: dict = {}
                for output in actor_output:
                    for key, val in output.items():
                        if isinstance(val, list):
                            output[key] = (
                                Metric.aggregate_dp(val)
                                if isinstance(val[0], Metric)
                                else list(chain.from_iterable(val))
                            )
                    append_to_dict(metrics, output)
                output = tu.get_tensordict(tensor_dict={}, non_tensor_dict={"metrics": metrics}).cpu()
                return output
        return None

    def _train_batch_with_fod_single(
        self,
        rollout_data: TensorDict,
        feedback_slice: Optional[dict],
        lambda_fod: float,
    ) -> Optional[TensorDict]:
        """One minibatch: zero_grad → PPO fwd-bwd → FOD fwd-bwd → optimizer step.

        Mirrors `TrainingWorker.train_batch` but interleaves the FOD fwd-bwd
        between the PPO fwd-bwd and the optimizer step, so the gradient applied
        is `∇(L_RLVR + λ · L_FOD)` for this minibatch.
        """
        engine = self.engine

        # Default-inject the engineering knobs (mirrors engine_workers.py:325-345).
        defaults = dict(
            use_remove_padding=self.model_config.get("use_remove_padding", False),
            use_dynamic_bsz=self.engine_config.use_dynamic_bsz,
            max_token_len_per_gpu=self.engine_config.max_token_len_per_gpu,
            micro_batch_size_per_gpu=self.engine_config.micro_batch_size_per_gpu,
            use_fused_kernels=self.engine_config.use_fused_kernels,
        )
        for key, val in defaults.items():
            if key not in rollout_data.keys():
                tu.assign_non_tensor(rollout_data, **{key: val})

        # NOTE: this method assumes the caller has already entered the
        # `engine.train_mode()` context (the outer minibatch loop does so).
        with Timer(name="train_batch_fod_single", logger=None) as timer:
            engine.optimizer_zero_grad()
            ppo_out = engine.forward_backward_batch(rollout_data, self.loss_fn, forward_only=False)

            fod_metrics_dict = {}
            if feedback_slice is not None and feedback_slice["input_ids"].shape[0] > 0:
                torch.cuda.empty_cache()
                fod_metrics_dict = self._fod_forward_backward(feedback_slice, lambda_fod)

            grad_norm = engine.optimizer_step()
        delta_time = timer.last

        update_lr_scheduler = tu.get(rollout_data, key="update_lr_scheduler", default=False)
        lr = engine.lr_scheduler_step() if update_lr_scheduler else None

        if engine.is_mp_src_rank_with_outputs():
            # Inject grad_norm + FOD metrics into ppo_out["metrics"] BEFORE
            # _postprocess_output runs. _postprocess_output uses tu.get_tensordict
            # which wraps `non_tensor_dict={"metrics": metrics}` as NonTensorData;
            # mutating final_output["metrics"] afterward strips that wrapper and
            # breaks the parent train_mini_batch's `tu.get(output, "metrics")`.
            assert "grad_norm" not in ppo_out["metrics"], "ppo path shouldn't have set grad_norm yet"
            ppo_out["metrics"]["grad_norm"] = grad_norm
            ppo_out["metrics"].update(fod_metrics_dict)
            if lr is not None:
                ppo_out["metrics"]["lr"] = lr

            global_token_num = tu.get(rollout_data, key="global_token_num", default=None)
            final_output = self._postprocess_output(
                ppo_out,
                global_token_num=global_token_num,
                delta_time=delta_time,
                forward_only=False,
                images_seqlens=tu.get(rollout_data, key="images_seqlens", default=None),
            )
            return final_output.cpu()
        return None

    def _fod_forward_backward(
        self,
        feedback_data: dict,
        lambda_fod: float,
    ) -> dict:
        """Chunked forward (BASE model only) + fused linear-CE + backward on the FOD slice.

        Speedup vs the naive `lm_head + F.cross_entropy` path:
        - Calls `self.engine.module.model(...)` (base transformer) instead of the
          full `self.engine.module(...)` — skips the `lm_head` matmul producing
          the [B, L, V] logits tensor.
        - Uses verl's `linear_cross_entropy` (NVIDIA-contributed fused kernel)
          which computes per-token NLL directly from hidden_states + lm_head
          weight WITHOUT materializing logits → memory drops from O(B*L*V) to
          O(B*L*H), letting us use FOD_CHUNK_SIZE=32 vs the prior cap of 4.

        Normalizes by this slice's masked-token count. Per-minibatch backward
        accumulates gradients onto the LoRA + lm_head params (FSDP handles the
        sharded gradient routing).
        """
        from verl.utils.kernel.linear_cross_entropy import linear_cross_entropy

        ids = feedback_data["input_ids"]
        attn = feedback_data["attention_mask"]
        pos = feedback_data["position_ids"]
        mask = feedback_data["fod_loss_mask"].to(torch.bool)

        B = ids.shape[0]
        local_n = mask[:, 1:].sum().clamp(min=1).float()
        chunk_size = self.FOD_CHUNK_SIZE

        # Reference to the lm_head weight (FSDP-managed parameter, sharded
        # across DP ranks; FSDP all-gathers it during the forward call to
        # linear_cross_entropy and routes the gradient back to the shard).
        lm_head_weight = self.engine.module.lm_head.weight

        total_ce_sum = 0.0
        for start in range(0, B, chunk_size):
            end = min(start + chunk_size, B)
            c_ids = ids[start:end]
            c_attn = attn[start:end]
            c_pos = pos[start:end]
            c_mask = mask[start:end, 1:].contiguous()

            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                # Forward through the base transformer ONLY (no lm_head matmul).
                base_out = self.engine.module.model(
                    input_ids=c_ids,
                    attention_mask=c_attn,
                    position_ids=c_pos,
                    use_cache=False,
                )
            hidden = base_out.last_hidden_state[:, :-1, :].contiguous()  # [n, L-1, H]
            c_targets = c_ids[:, 1:].contiguous()                         # [n, L-1]

            # Fused linear-CE: returns logprobs of the LABEL token (per-token NLL = -logprobs).
            logprobs, _entropy = linear_cross_entropy(
                hidden,
                lm_head_weight,
                c_targets,
                1.0,        # temperature
                "none",     # reduction
                None,       # dist_process_group (FSDP handles via the weight tensor)
            )
            ce_per_token = -logprobs.view_as(c_targets)
            chunk_ce_sum = (ce_per_token * c_mask.float()).sum()

            contrib = lambda_fod * chunk_ce_sum / local_n
            contrib.backward()
            total_ce_sum += chunk_ce_sum.detach().item()
            del base_out, hidden, logprobs, ce_per_token, chunk_ce_sum, contrib

        mean_ce = total_ce_sum / float(local_n.item())
        # Wrap scalar metrics as Metric objects with MEAN aggregation so verl's
        # per-minibatch aggregation loop (`Metric.aggregate_dp(val)`) handles them.
        # Raw floats hit the `chain.from_iterable` fallback and crash.
        return {
            "actor/fod_loss": Metric(value=float(mean_ce), aggregation=AggregationType.MEAN),
            "actor/fod_loss_scaled": Metric(value=float(lambda_fod * mean_ce), aggregation=AggregationType.MEAN),
            "actor/fod_lambda": Metric(value=float(lambda_fod), aggregation=AggregationType.MEAN),
            "actor/fod_n_tokens": Metric(value=float(local_n.item()), aggregation=AggregationType.MEAN),
            "actor/fod_batch_size": Metric(value=float(B), aggregation=AggregationType.MEAN),
        }


class FODActorRolloutRefWorker(ActorRolloutRefWorker):
    """Wires FODTrainingWorker into the actor slot and overrides update_actor."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._fod_lambda = float(self.config.get("feedback", {}).get("lambda_fod", 0.1))
        self._fod_enabled = bool(self.config.get("feedback", {}).get("enable", False))

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def init_model(self):
        super().init_model()
        if not self._fod_enabled:
            return
        # FODTrainingWorker only adds methods; __class__-swap is safe.
        self.actor.__class__ = FODTrainingWorker

    @register(dispatch_mode=make_nd_compute_dataproto_dispatch_fn(mesh_name="actor"))
    @DistProfiler.annotate(color="red", role="actor_update")
    @_with_routing_replay_flag(enabled=True)
    def update_actor(self, data: TensorDict) -> TensorDict:
        """Pop FOD tensors from `data` and dispatch to the FOD-aware minibatch loop."""
        try:
            rank = torch.distributed.get_rank()
        except Exception:
            rank = 0

        fod_tensors = tu.pop(data, key="fod_tensors", default=None)
        if not self._fod_enabled or fod_tensors is None:
            if rank == 0:
                print(f"[FOD worker] taking GRPO-only path", flush=True)
            return super().update_actor(data)

        if rank == 0:
            print(
                f"[FOD worker] taking dual fwd-bwd path; fod batch shape={fod_tensors['input_ids'].shape} "
                f"lambda={self._fod_lambda}",
                flush=True,
            )

        # Move FOD tensors to the compute device once (caller serializes them on CPU).
        device = torch.cuda.current_device()
        fod_on_device = {k: v.to(device, non_blocking=True) for k, v in fod_tensors.items()}

        output = self.actor.train_mini_batch_with_fod(
            data=data,
            fod_tensors=fod_on_device,
            lambda_fod=self._fod_lambda,
        )
        return output.cpu() if output is not None else None
