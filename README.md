# Feedback-Only Distillation (FOD) + GRPO

A reinforcement-learning setup that interleaves an SFT loss on **verifier feedback**
with a standard GRPO update, so a single backward pass produces the combined gradient

```
∇θ ( L_RLVR  +  λ · L_FOD )
```

The idea: feedback about a generation is normally produced *after* the fact. FOD
distills that feedback back into the policy's weights so the model learns to
anticipate it earlier in its own reasoning. See [`docs/method.md`](docs/method.md)
for the full formulation (multi-query, summary, and token-dense variants).

This repo implements **Case 1 (multi-query FOD)** as a set of [verl](https://github.com/volcengine/verl)
subclasses — **no verl source files are modified**.

## How it works

Each training step:

1. **Rollout** — GRPO generates `n` rollouts per prompt (unchanged verl path).
2. **Collect feedback** — for the sampled rollouts, append each fixed feedback
   query `q^(i)` as a new user turn and ask a **verifier** for a short response
   `f^(i)`. The verifier is the *live policy itself* — a direct HTTP call to the
   vLLM servers that already hold the synced weights (see `src/fod/collector.py`
   for why this bypasses verl's agent loop).
3. **Tokenize** — turn each `(x, y, q^(i), f^(i))` tuple into a sequence with a
   loss mask that is `1` only on the feedback tokens `f^(i)` (`src/fod/tokenize.py`).
4. **Dual update** — per minibatch: PPO forward-backward, then FOD forward-backward
   (a chunked, fused-cross-entropy SFT pass over the feedback tokens scaled by `λ`),
   then one optimizer step (`src/fod/worker.py`, `src/fod/losses.py`).

Setting `feedback.enable=false` (or `λ=0`) reduces the run to plain GRPO, which
doubles as a regression test.

## Layout

```
src/fod/
  collector.py   gather verifier feedback via direct HTTP to the live vLLM servers
  tokenize.py    (x, y, q, f) tuples → masked SFT tensors
  losses.py      masked CE on feedback tokens, scaled by λ
  worker.py      FOD-aware actor worker: per-minibatch PPO + FOD fwd-bwd + step
  trainer.py     RayPPOTrainer subclass that wires feedback collection into fit()
  main.py        entry point (verl's run_ppo with the FOD subclasses injected)
configs/
  grpo_fod_qwen3_4b.yaml         example training config
prompts/feedback_queries/        the fixed feedback queries q^(i)
examples/rewards/mcq_boxed.py    example custom reward (swap for your task)
scripts/
  smoke_test_fod.py              in-process unit checks (no Ray/FSDP/vLLM)
  slurm/grpo_fod_qwen3_4b.slurm  example multi-GPU launcher
docs/method.md                   the method write-up
```

## Requirements

This is research code that subclasses verl internals (`verl.workers.engine_workers`,
the Ray PPO trainer, the fused `linear_cross_entropy` kernel), so it tracks a
specific verl version rather than a stable public API. You need a working verl
install (with its usual stack: PyTorch, vLLM, Ray, transformers) and a verl
version whose `TrainingWorker` / `ActorRolloutRefWorker` match the imports in
`src/fod/worker.py`. Pin verl to the version you developed against.

## Usage

```bash
export PROJECT_ROOT=$(pwd)
export PYTHONPATH=$PROJECT_ROOT:$PYTHONPATH

# fast in-process sanity check (no GPU)
python -m scripts.smoke_test_fod

# train (point DATA_DIR at a parquet dataset with a `prompt` column)
export DATA_DIR=/path/to/dataset   # contains train.parquet + test.parquet
python -m src.fod.main \
    --config-path="$PROJECT_ROOT/configs" \
    --config-name=grpo_fod_qwen3_4b
```

Or via SLURM — edit the cluster-specific lines (partition, venv, HF cache,
W&B entity) at the top of `scripts/slurm/grpo_fod_qwen3_4b.slurm`, then `sbatch` it.

### Adapting to your task

- **Reward** — replace `examples/rewards/mcq_boxed.py` and update
  `custom_reward_function.path` in the config. The signature is verl's
  `compute_score(data_source, solution_str, ground_truth, extra_info=None) -> float`.
- **Feedback queries** — edit the files in `prompts/feedback_queries/` and list
  them in `feedback.queries` in the config (order matters only for logging).
- **λ, rollouts-per-prompt, feedback sampling** — see the `feedback:` block in
  the config.

## License

MIT — see [`LICENSE`](LICENSE).
