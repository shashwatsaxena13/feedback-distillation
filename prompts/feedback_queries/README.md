# Feedback queries for Method 1 (multi-query FOD)

Each `NN_<name>.txt` is one fixed feedback query $q^{(i)}$, appended as a new
user turn after the policy's rollout $y$. The verifier (the live policy
itself in this setup — see `docs/method.md` Case 1) produces a short response
$f^{(i)}$ which becomes the SFT target token-masked into the FOD loss.

Order matters only for logging — the SFT examples are independent across $i$.

To add or remove queries: drop / edit files here and bump `feedback.queries`
in `configs/grpo_fod_qwen3_4b.yaml` to list them in the
desired order. Files outside that list are ignored.

These are starter defaults — edit them before launch if you want a
different feedback signal.
