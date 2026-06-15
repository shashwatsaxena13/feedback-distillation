"""Tokenize collected (x, y, q^{(i)}, f^{(i)}) tuples into a TensorDict that
verl's `forward_backward_batch` can consume with the FOD loss.

Layout matches what verl SFT expects:
- `input_ids`: full chat sequence [user(x), assistant(y), user(q^{(i)}), assistant(f^{(i)})]
- `attention_mask`: 1 for real tokens, 0 for pad
- `position_ids`: 0..L-1
- `fod_loss_mask`: 1 only on the tokens of f^{(i)} (the assistant turn we're SFT-ing toward),
                   0 everywhere else (including x, y, q^{(i)}, all chat-template scaffolding,
                   and any padding).

The `fod_loss_mask` is built by tokenizing the chat WITHOUT the final assistant
turn, then WITH it, and marking the difference. This is robust to any chat
template (Qwen3 included) because it does not assume specific token IDs.

`fod_loss` (in losses.py) rolls this mask left by 1 to align with log_prob at
position i predicting token i+1.
"""

from dataclasses import dataclass

import torch


@dataclass
class FeedbackExample:
    """One (x, y, q^{(i)}, f^{(i)}) tuple, pre-stringified."""

    user_x: str       # original user content (the task prompt)
    assistant_y: str  # the policy's rollout (possibly including <think>...</think> + \boxed{X})
    user_q: str       # the feedback query text
    assistant_f: str  # the verifier's response


def tokenize_feedback_examples(
    tokenizer,
    examples: list[FeedbackExample],
    max_length: int,
) -> dict[str, torch.Tensor]:
    """Encode a batch of feedback examples into padded tensors.

    Returns a dict with keys: input_ids, attention_mask, position_ids, fod_loss_mask.
    All tensors are shape (B, max_length). Right-padded with the tokenizer's pad_token_id.

    Truncation: if the full sequence exceeds `max_length`, we LEFT-truncate the
    prefix (user_x + assistant_y + user_q) so the entire f^{(i)} target is
    preserved. If even f^{(i)} alone exceeds max_length, we drop that example.
    """
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id
    assert pad_id is not None, "tokenizer must have a pad or eos token"

    input_ids_list: list[list[int]] = []
    loss_mask_list: list[list[int]] = []

    for ex in examples:
        # Tokenize the prefix (everything before f^{(i)}) — used to find where f starts.
        prefix_msgs = [
            {"role": "user", "content": ex.user_x},
            {"role": "assistant", "content": ex.assistant_y},
            {"role": "user", "content": ex.user_q},
        ]
        full_msgs = prefix_msgs + [{"role": "assistant", "content": ex.assistant_f}]

        # `add_generation_prompt=True` for the prefix appends the assistant-turn
        # header so the next tokens (in the full version) are exactly f^{(i)}'s tokens.
        prefix_ids = tokenizer.apply_chat_template(
            prefix_msgs, tokenize=True, add_generation_prompt=True
        )
        full_ids = tokenizer.apply_chat_template(
            full_msgs, tokenize=True, add_generation_prompt=False
        )

        # Sanity: full must start with prefix. If a chat template inserts
        # different leading tokens depending on whether the assistant turn is
        # present (unusual but possible), this assertion will catch it.
        if full_ids[: len(prefix_ids)] != prefix_ids:
            # Fall back: find prefix_ids as a sublist of full_ids, take the first hit.
            # If we can't, skip this example.
            n = len(prefix_ids)
            found = -1
            for start in range(len(full_ids) - n + 1):
                if full_ids[start : start + n] == prefix_ids:
                    found = start
                    break
            if found != 0:
                # Can't reliably align — skip.
                continue

        f_start = len(prefix_ids)
        f_end = len(full_ids)
        f_len = f_end - f_start
        if f_len <= 0:
            continue

        # Build the loss mask: 1 on f tokens, 0 elsewhere.
        mask = [0] * f_start + [1] * f_len

        # Truncate if needed.
        if len(full_ids) > max_length:
            # Try to preserve all of f^{(i)}; left-truncate the prefix.
            if f_len >= max_length:
                # f^{(i)} alone doesn't fit — skip this example to avoid silently
                # learning a truncated target.
                continue
            drop = len(full_ids) - max_length
            full_ids = full_ids[drop:]
            mask = mask[drop:]

        input_ids_list.append(full_ids)
        loss_mask_list.append(mask)

    if not input_ids_list:
        return {
            "input_ids": torch.empty(0, max_length, dtype=torch.long),
            "attention_mask": torch.empty(0, max_length, dtype=torch.long),
            "position_ids": torch.empty(0, max_length, dtype=torch.long),
            "fod_loss_mask": torch.empty(0, max_length, dtype=torch.long),
        }

    # Right-pad to max_length.
    B = len(input_ids_list)
    L = max_length
    input_ids = torch.full((B, L), pad_id, dtype=torch.long)
    attention_mask = torch.zeros((B, L), dtype=torch.long)
    position_ids = torch.zeros((B, L), dtype=torch.long)
    fod_loss_mask = torch.zeros((B, L), dtype=torch.long)

    for i, (ids, mask) in enumerate(zip(input_ids_list, loss_mask_list)):
        n = len(ids)
        input_ids[i, :n] = torch.tensor(ids, dtype=torch.long)
        attention_mask[i, :n] = 1
        position_ids[i, :n] = torch.arange(n, dtype=torch.long)
        fod_loss_mask[i, :n] = torch.tensor(mask, dtype=torch.long)

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "position_ids": position_ids,
        "fod_loss_mask": fod_loss_mask,
    }
