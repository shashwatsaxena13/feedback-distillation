"""Subclassed RayPPOTrainer that:

1. Wraps `self.async_rollout_manager.generate_sequences` so that immediately
   after each rollout (before `sleep_replicas` at ray_trainer.py:1421) we
   collect feedback {f^{(i)}} via a second vllm call on the live policy.
2. Caches the collected feedback on `self._fod_cache_examples`.
3. Overrides `_update_actor` to tokenize the cached feedback and attach
   `fod_tensors` as non-tensor data on the batch_td, then forwards to the
   subclassed worker's `update_actor` which routes through the dual
   forward-backward FOD training path.

The rest of fit() is untouched.
"""

from __future__ import annotations

from omegaconf import OmegaConf

from verl.protocol import DataProto
from verl.trainer.ppo.ray_trainer import RayPPOTrainer, rename_dict
from verl.utils import tensordict_utils as tu
from verl.workers.utils.padding import left_right_2_no_padding

from src.fod.collector import FeedbackCollector, FeedbackConfig, load_queries
from src.fod.tokenize import tokenize_feedback_examples


class FODRayPPOTrainer(RayPPOTrainer):
    """Trainer that interleaves a feedback-only-distillation SFT loss with GRPO."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._fod_cache_examples = []  # populated by the wrapped generate_sequences

        fb_cfg_node = OmegaConf.to_container(self.config.feedback, resolve=True)
        # FeedbackConfig accepts a subset of these keys; filter to known fields.
        known = {"enable", "lambda_fod", "queries_dir", "queries", "max_tokens",
                 "temperature", "top_p", "top_k", "max_feedback_seq_length"}
        self.fod_cfg = FeedbackConfig(**{k: v for k, v in fb_cfg_node.items() if k in known})

        if not self.fod_cfg.enable:
            print("[FOD] feedback.enable=false — FOD is a no-op; running plain GRPO.")
            return

        self._fod_queries = load_queries(self.fod_cfg.queries_dir, self.fod_cfg.queries)
        print(f"[FOD] loaded {len(self._fod_queries)} feedback queries from {self.fod_cfg.queries_dir}")
        # FeedbackCollector construction is deferred to init_workers — needs
        # llm_server_manager which is built there. Stash the inputs here.
        self.fod_collector = None

    def init_workers(self):
        super().init_workers()
        if not self.fod_cfg.enable:
            return
        # Build the collector now that llm_server_manager exists.
        server_addresses = self.llm_server_manager.get_addresses()
        model_name = self.config.actor_rollout_ref.model.path
        print(f"[FOD] verifier endpoints: {server_addresses}")
        print(f"[FOD] verifier model name: {model_name}")
        self.fod_collector = FeedbackCollector(
            tokenizer=self.tokenizer,
            queries=self._fod_queries,
            cfg=self.fod_cfg,
            server_addresses=server_addresses,
            model_name=model_name,
        )
        self._wrap_rollout_for_feedback()

    # ------------------------------------------------------------------
    # Step 1: wrap generate_sequences so we collect feedback before vllm sleeps.
    # ------------------------------------------------------------------
    def _wrap_rollout_for_feedback(self):
        original_generate = self.async_rollout_manager.generate_sequences

        def wrapped(combined_gen_batch: DataProto, *args, **kwargs):
            output = original_generate(combined_gen_batch, *args, **kwargs)
            # Skip feedback collection during validation rollouts. Val goes through
            # the same async_rollout_manager.generate_sequences entry point, but we
            # don't want to (a) waste compute on feedback for held-out prompts that
            # never feed into the actor update, and (b) re-enter the rollout manager
            # while it's still in val mode (this caused a hang in an earlier run).
            is_validate = bool(combined_gen_batch.meta_info.get("validate", False))
            if is_validate:
                print(f"[FOD] skipping feedback collection (validate=True)")
                self._fod_cache_examples = []
                return output
            try:
                examples = self.fod_collector.collect(
                    gen_input_batch=combined_gen_batch,
                    gen_output_batch=output,
                    rollout_manager=self.async_rollout_manager,
                )
                self._fod_cache_examples = examples
                print(f"[FOD] collected {len(examples)} feedback examples this step")
            except Exception as e:
                print(f"[FOD] WARN: feedback collection failed: {type(e).__name__}: {e}")
                self._fod_cache_examples = []
            return output

        self.async_rollout_manager.generate_sequences = wrapped

    # ------------------------------------------------------------------
    # Step 2: override _update_actor to splice feedback fields into the batch.
    # Copies the parent body verbatim, then adds ONE block that tokenizes
    # cached feedback and attaches `fod_tensors` as non-tensor data on batch_td
    # before the dispatch to actor_rollout_wg.update_actor.
    # ------------------------------------------------------------------
    def _update_actor(self, batch: DataProto) -> DataProto:
        rollout_config = self.config.actor_rollout_ref.rollout
        batch.meta_info["multi_turn"] = rollout_config.multi_turn.enable
        batch.meta_info["temperature"] = rollout_config.temperature

        batch_td = batch.to_tensordict()
        batch_td = left_right_2_no_padding(batch_td)
        calculate_entropy = self.config.actor_rollout_ref.actor.calculate_entropy or (
            self.config.actor_rollout_ref.actor.entropy_coeff != 0.0
        )
        ppo_mini_batch_size = self.config.actor_rollout_ref.actor.ppo_mini_batch_size
        ppo_mini_batch_size = ppo_mini_batch_size * self.config.actor_rollout_ref.rollout.n
        ppo_epochs = self.config.actor_rollout_ref.actor.ppo_epochs
        seed = self.config.actor_rollout_ref.actor.data_loader_seed
        shuffle = self.config.actor_rollout_ref.actor.shuffle
        tu.assign_non_tensor(
            batch_td,
            calculate_entropy=calculate_entropy,
            distillation_use_topk=False,
            global_batch_size=ppo_mini_batch_size,
            mini_batch_size=ppo_mini_batch_size,
            epochs=ppo_epochs,
            seed=seed,
            dataloader_kwargs={"shuffle": shuffle},
            compute_loss=True,
        )

        # --- FOD injection ------------------------------------------------
        if self.fod_cfg.enable and self._fod_cache_examples:
            fod_tensors = tokenize_feedback_examples(
                tokenizer=self.tokenizer,
                examples=self._fod_cache_examples,
                max_length=self.fod_cfg.max_feedback_seq_length,
            )
            self._fod_cache_examples = []
            n_fb = fod_tensors["input_ids"].shape[0]
            if n_fb > 0:
                tu.assign_non_tensor(batch_td, fod_tensors=fod_tensors)
                print(
                    f"[FOD trainer] attached fod_tensors to batch_td: n_fb={n_fb} "
                    f"input_ids.shape={tuple(fod_tensors['input_ids'].shape)} "
                    f"loss_mask.sum={int(fod_tensors['fod_loss_mask'].sum())} "
                    f"has_post_assign={tu.get(batch_td, 'fod_tensors', None) is not None}",
                    flush=True,
                )
            else:
                print(f"[FOD trainer] tokenize produced 0 feedback rows; FOD branch will be skipped this step", flush=True)
        elif self.fod_cfg.enable:
            print(f"[FOD trainer] no cached feedback examples this step; FOD branch will be skipped", flush=True)
        # ------------------------------------------------------------------

        actor_output = self.actor_rollout_wg.update_actor(batch_td)
        actor_output = tu.get(actor_output, "metrics")
        actor_output = rename_dict(actor_output, "actor/")
        actor_output["perf/mfu/actor"] = actor_output.pop("actor/mfu")
        return DataProto.from_single_dict(data={}, meta_info={"metrics": actor_output})
