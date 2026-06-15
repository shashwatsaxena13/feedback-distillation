"""Feedback collector for Method 1 (multi-query FOD).

Architecture (post-rewrite): bypass verl's agent loop entirely. The verifier
call is a plain OpenAI Chat Completions HTTP request to the live vllm http
servers that already hold the synced policy weights. URLs come from
`LLMServerManager.get_addresses()` on the trainer.

Why this path (vs reusing async_rollout_manager.generate_sequences):
- The agent loop is designed for "send rollout request, get back a trajectory
  paired with a reward + fixed-shape DataProto". Reusing it for "just generate
  some text" tripped contract after contract (raw_prompt / data_source /
  prompt_length padding / Ray task queue limits / vllm batch starvation).
- Direct HTTP is independent: we control concurrency, no padding pipeline,
  no reward scoring, no DataProto round-trip.

Concurrency is capped via a ThreadPoolExecutor so we don't dump 100s of
simultaneous requests on Ray/vllm.

Design choices baked in:
- Verifier = live policy (same weights vllm http server is currently running).
- 1 rollout per prompt subsampled (cuts verifier batch size).
- All N_q queries are run for every selected rollout.
- Sampling: T=0.6, top_p=0.95, top_k=20, max_tokens=128, n=1.
"""

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
import json
import re
import urllib.error
import urllib.request

import numpy as np
import torch
from verl.protocol import DataProto

# Strip trailing `\boxed{...}` (and anything after) from verifier outputs.
# The verifier sometimes treats the feedback query as another MCQ and emits its
# own boxed answer; we must NOT include that as an SFT target (it pollutes the
# format and was observed to corrupt early-step training).
_TRAILING_BOXED_RE = re.compile(r"\s*\\boxed\{[^}]*\}.*\Z", re.DOTALL)

from src.fod.tokenize import FeedbackExample


@dataclass
class FeedbackConfig:
    enable: bool = False
    lambda_fod: float = 0.1
    queries_dir: str = "prompts/feedback_queries"
    queries: list[str] = field(default_factory=list)  # filenames, ordered
    max_tokens: int = 128
    temperature: float = 0.6
    top_p: float = 0.95
    top_k: int = 20
    max_feedback_seq_length: int = 4096  # cap for the SFT sequence length
    dump_examples_per_step: int = 3      # how many full (system, x, y, q, f) tuples to print to stdout each step
    y_max_tail_tokens: int = 1800        # truncate y to its last N tokens before sending to verifier
    rollouts_per_prompt: int = 1         # per-prompt rollout subsampling for verifier
    concurrent_requests: int = 32        # cap of in-flight HTTP requests to the vllm servers
    request_timeout_sec: float = 120.0   # per-request HTTP timeout


def load_queries(queries_dir: str, filenames: list[str]) -> list[str]:
    base = Path(queries_dir)
    out = []
    for fn in filenames:
        p = base / fn
        if not p.exists():
            raise FileNotFoundError(f"feedback query file not found: {p}")
        out.append(p.read_text().strip())
    if not out:
        raise ValueError(f"no feedback queries loaded from {queries_dir} (filenames={filenames})")
    return out


class FeedbackCollector:
    """Direct-HTTP feedback collector.

    Construction is deferred until trainer.init_workers() — only then is
    `LLMServerManager` (and thus the server addresses) available.
    """

    def __init__(
        self,
        tokenizer,
        queries: list[str],
        cfg: FeedbackConfig,
        server_addresses: list[str],
        model_name: str,
    ):
        self.tokenizer = tokenizer
        self.queries = queries
        self.cfg = cfg
        self.server_addresses = list(server_addresses)
        self.model_name = model_name
        assert self.server_addresses, "FeedbackCollector requires non-empty server_addresses"
        self._step = 0  # incremented each collect() call, used to label dump output
        self._rr = 0    # round-robin pointer across servers

    # ------------------------------------------------------------------
    # main entrypoint
    # ------------------------------------------------------------------
    def collect(
        self,
        gen_input_batch: DataProto,
        gen_output_batch: DataProto,
        rollout_manager=None,  # ignored — kept for backward-compat with the trainer wrapper signature
    ) -> list[FeedbackExample]:
        """Build (x, y_truncated, q^{(i)}, f^{(i)}) tuples via direct HTTP to vllm."""
        x_strs = self._decode_user_x(gen_input_batch)
        y_strs = self._decode_assistant_y(gen_output_batch)
        y_strs = [self._truncate_to_tail(y, self.cfg.y_max_tail_tokens) for y in y_strs]
        assert len(x_strs) == len(y_strs), (
            f"prompt/rollout count mismatch: {len(x_strs)} prompts vs {len(y_strs)} rollouts."
        )

        # Subsample rollouts per prompt.
        rollout_n = self._infer_rollout_n(gen_input_batch, n_rows=len(x_strs))
        keep_indices = self._select_subsampled_rollout_indices(
            n_rows=len(x_strs),
            rollout_n=rollout_n,
            rollouts_per_prompt=self.cfg.rollouts_per_prompt,
        )

        # Build (idx, messages) tasks.
        tasks: list[tuple[int, int, list[dict]]] = []  # (rollout_idx, query_idx, messages)
        for ri in keep_indices:
            x, y = x_strs[ri], y_strs[ri]
            for qi, q in enumerate(self.queries):
                tasks.append((ri, qi, [
                    {"role": "user", "content": x},
                    {"role": "assistant", "content": y},
                    {"role": "user", "content": q},
                ]))

        print(f"[FOD] submitting {len(tasks)} verifier requests to {len(self.server_addresses)} servers", flush=True)

        # Fire in parallel via thread pool.
        f_strs: dict[int, str] = {}
        with ThreadPoolExecutor(max_workers=self.cfg.concurrent_requests) as pool:
            futures = {
                pool.submit(self._chat_completion, msgs): i
                for i, (_ri, _qi, msgs) in enumerate(tasks)
            }
            n_done = 0
            for fut in as_completed(futures):
                i = futures[fut]
                try:
                    f_strs[i] = fut.result()
                except Exception as e:
                    print(f"[FOD] verifier request {i} failed: {type(e).__name__}: {e}", flush=True)
                    f_strs[i] = ""
                n_done += 1
                if n_done % 50 == 0:
                    print(f"[FOD] verifier progress: {n_done}/{len(tasks)}", flush=True)

        # Assemble FeedbackExample list (skip empty/failed).
        examples: list[FeedbackExample] = []
        for i, (ri, qi, _msgs) in enumerate(tasks):
            f = f_strs.get(i, "").strip()
            if not f:
                continue
            examples.append(
                FeedbackExample(
                    user_x=x_strs[ri],
                    assistant_y=y_strs[ri],
                    user_q=self.queries[qi],
                    assistant_f=f,
                )
            )

        self._step += 1
        self._dump_examples(examples, self.cfg.dump_examples_per_step)
        return examples

    # ------------------------------------------------------------------
    # OpenAI Chat Completions over HTTP
    # ------------------------------------------------------------------
    def _chat_completion(self, messages: list[dict]) -> str:
        """Synchronous POST to a vllm OpenAI-compatible chat endpoint.

        Round-robin's across the available servers so load is spread.
        """
        # Pick a server (round-robin; cheap contention is fine — this is per-thread,
        # but the trainer drives a single collector instance).
        addr = self.server_addresses[self._rr % len(self.server_addresses)]
        self._rr += 1

        url = f"http://{addr}/v1/chat/completions"
        body = json.dumps({
            "model": self.model_name,
            "messages": messages,
            "max_tokens": self.cfg.max_tokens,
            "temperature": self.cfg.temperature,
            "top_p": self.cfg.top_p,
            # vllm accepts top_k as an extra body field via "extra_body" — pass it directly,
            # vllm-openai accepts it on the chat/completions request.
            "top_k": self.cfg.top_k,
            "n": 1,
        }).encode("utf-8")

        req = urllib.request.Request(
            url,
            data=body,
            method="POST",
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=self.cfg.request_timeout_sec) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        choices = payload.get("choices") or []
        if not choices:
            return ""
        raw = choices[0].get("message", {}).get("content", "") or ""
        # Strip trailing `\boxed{...}` — the verifier sometimes interprets the
        # feedback query as another MCQ and emits a stray boxed letter that
        # would otherwise become an SFT target and corrupt the format.
        cleaned = _TRAILING_BOXED_RE.sub("", raw).strip()
        return cleaned

    # ------------------------------------------------------------------
    # decoders for x and y
    # ------------------------------------------------------------------
    def _decode_user_x(self, gen_input_batch: DataProto) -> list[str]:
        if "raw_prompt" in gen_input_batch.non_tensor_batch:
            raw = gen_input_batch.non_tensor_batch["raw_prompt"]
            out = []
            for entry in raw:
                if isinstance(entry, (list, np.ndarray)) and len(entry) > 0:
                    out.append(entry[0]["content"])
                elif isinstance(entry, dict):
                    out.append(entry["content"])
                else:
                    out.append(str(entry))
            return out
        ids = gen_input_batch.batch["input_ids"]
        attn = gen_input_batch.batch["attention_mask"]
        return [
            self.tokenizer.decode(row[m.bool()], skip_special_tokens=True)
            for row, m in zip(ids, attn)
        ]

    def _decode_assistant_y(self, gen_output_batch: DataProto) -> list[str]:
        if "responses" in gen_output_batch.batch:
            resp_ids = gen_output_batch.batch["responses"]
            if "response_mask" in gen_output_batch.batch:
                mask = gen_output_batch.batch["response_mask"].bool()
            elif "attention_mask" in gen_output_batch.batch:
                full_attn = gen_output_batch.batch["attention_mask"]
                prompt_len = full_attn.shape[1] - resp_ids.shape[1]
                mask = full_attn[:, prompt_len:].bool()
            else:
                mask = torch.ones_like(resp_ids, dtype=torch.bool)
            return [
                self.tokenizer.decode(row[m], skip_special_tokens=True)
                for row, m in zip(resp_ids, mask)
            ]
        raise RuntimeError("gen_output_batch has no 'responses' tensor; can't decode y")

    # ------------------------------------------------------------------
    # subsampling
    # ------------------------------------------------------------------
    def _infer_rollout_n(self, gen_input_batch: DataProto, n_rows: int) -> int:
        for key in ("uid", "index"):
            if key in gen_input_batch.non_tensor_batch:
                vals = gen_input_batch.non_tensor_batch[key]
                v0 = vals[0]
                run = 0
                for v in vals:
                    if v == v0:
                        run += 1
                    else:
                        break
                if run > 0 and n_rows % run == 0:
                    return run
        return 1

    def _select_subsampled_rollout_indices(
        self, n_rows: int, rollout_n: int, rollouts_per_prompt: int
    ) -> list[int]:
        rollouts_per_prompt = max(1, min(rollouts_per_prompt, rollout_n))
        n_prompts = n_rows // rollout_n
        keep: list[int] = []
        for p in range(n_prompts):
            base = p * rollout_n
            for k in range(rollouts_per_prompt):
                keep.append(base + k)
        return keep

    # ------------------------------------------------------------------
    # truncation
    # ------------------------------------------------------------------
    def _truncate_to_tail(self, text: str, max_tokens: int) -> str:
        if not text:
            return text
        ids = self.tokenizer.encode(text, add_special_tokens=False)
        if len(ids) <= max_tokens:
            return text
        tail_ids = ids[-max_tokens:]
        tail = self.tokenizer.decode(tail_ids, skip_special_tokens=True)
        return "[...earlier reasoning truncated...]\n" + tail

    # ------------------------------------------------------------------
    # debug dumping
    # ------------------------------------------------------------------
    def _dump_examples(self, examples: list[FeedbackExample], n: int) -> None:
        if n <= 0 or not examples:
            return
        n = min(n, len(examples))
        header = "=" * 80
        print(f"\n{header}", flush=True)
        print(f"[FOD step={self._step}] dumping {n} of {len(examples)} feedback examples", flush=True)
        print(header, flush=True)
        for i, ex in enumerate(examples[:n]):
            verifier_input_str = self.tokenizer.apply_chat_template(
                [
                    {"role": "user", "content": ex.user_x},
                    {"role": "assistant", "content": ex.assistant_y},
                    {"role": "user", "content": ex.user_q},
                ],
                tokenize=False,
                add_generation_prompt=True,
            )
            print(f"\n{'-' * 80}", flush=True)
            print(f"[FOD step={self._step}] example {i + 1}/{n}", flush=True)
            print(f"{'-' * 80}", flush=True)
            print("### VERIFIER INPUT (fully rendered chat, includes system) ###", flush=True)
            print(verifier_input_str, flush=True)
            print("\n### VERIFIER OUTPUT (f) ###", flush=True)
            print(ex.assistant_f, flush=True)
            print("\n### FIELDS (decomposed) ###", flush=True)
            print(f"-- user_x (original task prompt) --\n{ex.user_x}", flush=True)
            print(f"-- assistant_y (policy rollout, possibly truncated) --\n{ex.assistant_y}", flush=True)
            print(f"-- user_q (feedback query) --\n{ex.user_q}", flush=True)
            print(f"-- assistant_f (verifier feedback) --\n{ex.assistant_f}", flush=True)
        print(f"\n{header}\n", flush=True)
