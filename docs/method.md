# Design Principles

## Notation

We denote the prompt by $x$, the generation by $y$, the feedback query by $q$, and the feedback by $f$.

## Goal

The central question is:

$$
\text{How do we push feedback-aware representations earlier into weight space?}
$$

The high-level objective is to take feedback that is usually produced after generation and distill it into the model so that the model becomes better at anticipating feedback earlier in the generation process.

## Feedback-Only Distillation

Feedback-only distillation, abbreviated as FOD, is intended to

$$
\text{push feedback earlier in the search tree.}
$$

The feedback may come from either a frozen verifier or a trained verifier. The main distinction is whether the feedback source remains fixed during training or co-evolves with the model.

### Frozen Verifier vs. Trained Verifier

Let the feedback be produced by a verifier. In the frozen-verifier setting, the feedback model is fixed and produces labels such as

$$
f \sim F_\phi(\cdot \mid x,y,q),
$$

where $F_\phi$ is not updated.

In the trained-verifier setting, the feedback source may itself be learned or updated, so the feedback distribution can change over training. This makes the feedback more adaptive, but also introduces non-stationarity.

## Case 1: Multiple Query Feedback

In the first option, for a given prompt-generation pair $(x,y)$, we collect multiple feedback queries and feedback responses:

$$
(q^{(i)}, f^{(i)}).
$$

Each query $q^{(i)}$ asks for a particular type of feedback, and $f^{(i)}$ is the corresponding feedback.

The feedback-only distillation objective is

$$
\log p_\theta(f^{(i)} \mid q^{(i)},y,x).
$$

Equivalently, the model is trained to predict each feedback response conditioned on the original prompt, the generation, and the feedback query.

For multiple feedback queries, the overall objective is

$$
\sum_i \log p_\theta(f^{(i)} \mid q^{(i)},y,x).
$$

The corresponding loss is

$$
\mathcal L_{\mathrm{FOD}}
=
-\sum_i \log p_\theta(f^{(i)} \mid q^{(i)},y,x).
$$

This version preserves the query-specific structure of feedback.

## Case 2: Summary Feedback

In the second option, instead of distilling every query-specific feedback response separately, we collect multiple query-feedback pairs

$$
(q^{(i)},f^{(i)})
$$

and compress them into a single summary feedback object

$$
\bar f.
$$

The summary feedback $\bar f$ is intended to capture the important information from the collection of feedback responses.

We then use a generic feedback query $\bar q$, such as

$$
\bar q = \text{``give detailed feedback''}.
$$

The distillation objective is

$$
\log p_\theta(\bar f \mid y,x,\bar q).
$$

The corresponding loss is

$$
\mathcal L_{\mathrm{summary}}
=
-\log p_\theta(\bar f \mid y,x,\bar q).
$$

This version trades off some query-level structure for a simpler and more compressed feedback target.

## Case 3: Token-Dense Feedback

In the third option, feedback is localized to intermediate points in the generation.

We identify breaking point tokens where feedback can be localized to a partial generation. For example, if $h$ is a local token index, then we distill feedback according to

$$
\log p_\theta(f \mid x,y_{\le h},q).
$$

More generally, suppose the generation has token breakpoints

$$
T_1,\dots,T_m=T.
$$

At each breakpoint $T_i$, we obtain feedback $f^{(i)}$ on the partial generation $y_{\le T_i}$.

The corresponding feedback model is

$$
p_\theta(f^{(i)} \mid y_{\le T_i},x,q).
$$

The token-dense feedback objective is

$$
\sum_{i=1}^m
\log p_\theta(f^{(i)} \mid y_{\le T_i},x,q).
$$

The corresponding loss is

$$
\mathcal L_{\mathrm{dense}}
=
-\sum_{i=1}^m
\log p_\theta(f^{(i)} \mid y_{\le T_i},x,q).
$$

This gives a VaDar-style decomposition of feedback across token-level or segment-level breakpoints.

## Dynamic Programming Feedback Scaffolds

We can further structure token-dense feedback using dynamic programming feedback scaffolds.

Let

$$
T_1,\dots,T_m=T
$$

be a sequence of generation breakpoints.

For

$$
i=m,\dots,1,
$$

we generate feedback $f^{(i)}$ on

$$
(x,y_{\le T_i},q_i).
$$

The final feedback

$$
f^{(m)}
$$

is full feedback on the complete generation.

For earlier indices, the feedback $f^{(i)}$ should be constructed so that it is maximally predictive of the next feedback state $f^{(i+1)}$ given the information available at the prefix:

$$
(x,q_i,y_{\le T_i}).
$$

Thus, $f^{(i)}$ is a prefix-level feedback scaffold whose purpose is to predict downstream feedback.

Informally,

$$
f^{(i)}
\approx
\text{the part of future feedback predictable from } (x,q_i,y_{\le T_i}).
$$

This creates a backward feedback propagation scheme, analogous in spirit to dynamic programming.

## Simple Version: Pure Prompting

The simple version is purely prompt-based.

Given

$$
(x,q_{i+1},y_{\le T_{i+1}},f_{i+1}),
$$

we ask a language model to produce $f_i$.

The prompt asks the model to predict which part of the later feedback is already available given

$$
(x,q_i,y_{\le T_i}).
$$

This produces a sequence of backward-generated feedback labels

$$
f_m,f_{m-1},\dots,f_1.
$$

These labels can then be combined with FOD and GRPO.

The resulting distillation objective is

$$
\sum_{i=1}^m
\log p_\theta(f_i \mid x,y_{\le T_i},q_i),
$$

with loss

$$
\mathcal L_{\mathrm{scaffold}}
=
-\sum_{i=1}^m
\log p_\theta(f_i \mid x,y_{\le T_i},q_i).
$$

## Complicated Version

The more complicated version optimizes $f^{(i)}$ so that it helps the model predict $f^{(i+1)}$.

For

$$
i=m,\dots,1,
$$

we generate feedback $f^{(i)}$ on

$$
(x,y_{\le T_i},q_i),
$$

such that $f^{(m)}$ is full feedback, and such that $f^{(i)}$ maximizes

$$
\mathbb E_{f^{(i)}}
\left[
\log p_\theta
\left(
f^{(i+1)}
\mid
f^{(i)}, y_{\le T_i}, x, q_{i+1}, \tilde q_i
\right)
\right].
$$

Equivalently, this objective can be written as

$$
\int
\log p_\theta
\left(
f^{(i+1)}
\mid
f^{(i)}, y_{\le T_i}, x, q_{i+1}, \tilde q_i
\right)
\cdot
p_\theta
\left(
f^{(i)}
\mid
y_{\le T_i},x,\tilde q_i
\right)
\,df^{(i)}.
$$

The purpose is to optimize $f^{(i)}$ inside the model so that the model can use $f^{(i)}$ to predict $f^{(i+1)}$.

One design choice is whether to stop-gradient through the predictor term

$$
\log p_\theta
\left(
f^{(i+1)}
\mid
f^{(i)}, y_{\le T_i}, x, q_{i+1}, \tilde q_i
\right).
$$

If stop-gradient is used, the feedback generator is optimized against a fixed predictor. If stop-gradient is not used, the generator and predictor co-adapt.

## Combined Objective

The proposal combines feedback-only distillation with GRPO.

We would want to try the above versions combined with the standard GRPO objective.