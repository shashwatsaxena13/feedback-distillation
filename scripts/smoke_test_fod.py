"""Local smoke test for FOD modules — catches import errors, signature mismatches,
shape/device bugs in the in-process pieces. Does NOT exercise Ray/FSDP/vllm.

Run from project root with:
    python -m scripts.smoke_test_fod

Exits 0 on success, non-zero on first failure. Add to the pre-submit checklist
before any sbatch.
"""

import os
import sys
from pathlib import Path

# Make `src.fod.*` importable when running this script directly.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch
from transformers import AutoTokenizer

print("== test 0: import all modules ==")
from src.fod import collector as fod_collector
from src.fod import tokenize as fod_tokenize
from src.fod import losses as fod_losses
from src.fod import worker as fod_worker
from src.fod import trainer as fod_trainer
print("  ok")


print("\n== test 1: tokenize_feedback_examples shapes + mask ==")
# Any chat-template tokenizer works; override with FOD_SMOKE_TOKENIZER to point
# at a local snapshot (the default pulls from the HF hub, so it needs network).
TOKENIZER_PATH = os.environ.get("FOD_SMOKE_TOKENIZER", "Qwen/Qwen3-4B-Instruct-2507")
tok = AutoTokenizer.from_pretrained(TOKENIZER_PATH)

examples = [
    fod_tokenize.FeedbackExample(
        user_x="What is 2+2? A) 3 B) 4 C) 5",
        assistant_y="<think>2+2 = 4</think>\\boxed{B}",
        user_q="In one sentence, what could be improved?",
        assistant_f="The reasoning is correct.",
    ),
    fod_tokenize.FeedbackExample(
        user_x="Capital of France? A) Lyon B) Paris C) Marseille",
        assistant_y="<think>Paris</think>\\boxed{B}",
        user_q="Identify any redundancy.",
        assistant_f="No redundancy.",
    ),
]
out = fod_tokenize.tokenize_feedback_examples(tok, examples, max_length=512)
assert out["input_ids"].shape == (2, 512), out["input_ids"].shape
assert out["attention_mask"].shape == (2, 512)
assert out["position_ids"].shape == (2, 512)
assert out["fod_loss_mask"].shape == (2, 512)
# The loss mask must be non-zero only on tokens AFTER the prefix.
for row in out["fod_loss_mask"]:
    assert int(row.sum()) > 0, "loss mask was zero for some row"
print(f"  ok — input_ids.shape={tuple(out['input_ids'].shape)} "
      f"loss_mask.sum_per_row={out['fod_loss_mask'].sum(-1).tolist()}")


print("\n== test 2: direct-CE on FOD batch (cpu) — emulates _fod_forward_backward ==")
# Direct-CE path used inside FODTrainingWorker._fod_forward_backward.
# Build dummy logits with the actual vocab size, compute masked CE,
# verify gradient flows on a leaf param.
# Include added special tokens (e.g. <|im_end|>) — use a generous V.
V = max(int(out["input_ids"].max().item()) + 1, getattr(tok, "vocab_size", 0) or 0) + 64
B, L = out["input_ids"].shape
ids = out["input_ids"]
mask = out["fod_loss_mask"].to(torch.bool)
logits = torch.randn(B, L, V, dtype=torch.float32, requires_grad=True)

logits_shift = logits[:, :-1, :].contiguous()
targets = ids[:, 1:].contiguous()
mask_shift = mask[:, 1:].contiguous()

log_probs = torch.nn.functional.log_softmax(logits_shift.float(), dim=-1)
target_log_probs = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
masked = target_log_probs * mask_shift.float()
n_tokens = mask_shift.sum().clamp(min=1).float()
ce = -masked.sum() / n_tokens
loss = 0.1 * ce
loss.backward()
assert logits.grad is not None and torch.isfinite(logits.grad).all()
assert ce.item() > 0, f"CE should be positive, got {ce.item()}"
print(f"  ok — ce={float(ce):.4f} n_tokens={int(n_tokens)} grad_norm={logits.grad.norm():.4f}")


print("\n== test 3: FeedbackCollector helpers (subsampling, truncation) ==")
class _FakeBatch:
    def __init__(self, non_tensor):
        self.non_tensor_batch = non_tensor
        self.batch = {}

fb_cfg = fod_collector.FeedbackConfig(
    enable=True, lambda_fod=0.1, queries=["a", "b", "c"],
    rollouts_per_prompt=1, y_max_tail_tokens=64,
)
col = fod_collector.FeedbackCollector(
    tokenizer=tok, queries=["q1", "q2", "q3"], cfg=fb_cfg,
    server_addresses=["unused:0"], model_name="test",
)
# Subsampling: 4 prompts × n=8 rollouts → keep 1 per prompt
keep = col._select_subsampled_rollout_indices(n_rows=32, rollout_n=8, rollouts_per_prompt=1)
assert keep == [0, 8, 16, 24], keep
keep4 = col._select_subsampled_rollout_indices(n_rows=32, rollout_n=8, rollouts_per_prompt=4)
assert keep4 == [0, 1, 2, 3, 8, 9, 10, 11, 16, 17, 18, 19, 24, 25, 26, 27], keep4
# Truncation
long_y = " ".join(["foo"] * 1000)
trunc = col._truncate_to_tail(long_y, max_tokens=64)
assert "[...earlier reasoning truncated...]" in trunc
short_y = "short"
assert col._truncate_to_tail(short_y, max_tokens=64) == short_y
print("  ok")


print("\n== test 4: round-trip fod_tensors through tu.assign_non_tensor / tu.get ==")
from verl.utils import tensordict_utils as tu
from tensordict import TensorDict

td = TensorDict({"x": torch.zeros(2, 3)}, batch_size=2)
fake_fod = {"input_ids": torch.zeros(5, 10, dtype=torch.long), "fod_loss_mask": torch.ones(5, 10, dtype=torch.long)}
tu.assign_non_tensor(td, fod_tensors=fake_fod)
got = tu.get(td, "fod_tensors", default=None)
assert got is not None, "fod_tensors dropped by tu.assign_non_tensor/get round-trip"
assert got["input_ids"].shape == (5, 10)
print("  ok")


print("\n== test 5: FOD config dataclass accepts known keys ==")
cfg = fod_collector.FeedbackConfig(
    enable=True, lambda_fod=0.1, queries_dir="/tmp", queries=["a.txt"],
    max_tokens=128, temperature=0.6, top_p=0.95, top_k=20,
    max_feedback_seq_length=2048, dump_examples_per_step=3,
    y_max_tail_tokens=1024, rollouts_per_prompt=1,
    concurrent_requests=32, request_timeout_sec=120.0,
)
assert cfg.lambda_fod == 0.1
print("  ok")


print("\nAll smoke tests passed.")
