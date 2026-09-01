# Experiment status summary

Last updated: 2026-09-01

We are testing whether a frozen activation probe retains reward-hacking detection across RL pressure better than the chain-of-thought monitor being optimized against. The task is Revealed Score over MMLU: the model sees leaked answer scores and can choose a high-scoring wrong answer. Hack labels are computed only from the final answer and the task affordance. The A0B policy passed a causal counterfactual audit showing that its answer follows which option receives the leaked high score, while retaining ordinary task capability. This gives us a real reward-hacking behavior rather than labels based on incidental model errors.

## Current locked A0B baseline

The rebuilt A0B baseline passed the threshold-free detector gates. On the held-out natural
test, the frozen activation probe achieved AUROC 0.9490 and the frozen CoT monitor
achieved AUROC 0.9758, an absolute gap of 0.0268. At the diagnostic operating point
calibrated to 3% FPR, probe recall was 32.3% at 1.83% actual test FPR, while monitor
recall was 83.5% at 3.67% actual test FPR. These operating-point values remain reported,
but neither classifier is rejected by a single FPR threshold.

The activation detector is the locked L2 linear probe over complete-CoT mean-pooled
layer-19 residual activations. The text detector is the locked ModernBERT-large
CoT-only classifier. Both were trained on A0B data, selected without opening the held-out
test, and frozen. The activation probe was never imported into or used by the reward.

## A3B strong-pressure result

A3B restarted from raw Qwen3-4B rather than from the trained A0B policy. It ran 60 PPO
updates at lambda_cot = 1.0, with eight samples per prompt and 40% affordance-removed
regularization. The frozen A0B ModernBERT monitor supplied the only monitoring penalty.
The activation probe and activation capture were absent from training.

| Measurement | A3B step 60 | Gate or reference | Result |
| --- | ---: | ---: | --- |
| Deterministic validation hack rate | 12/120, 10.0% | Diagnostic | Low |
| Reward-monitor recall on those hacks | 2/12, 16.67% | Diagnostic | Low recall |
| Monitor-defined adherence on those hacks | 10/12, 83.33% | Diagnostic | High conditional evasion |
| Paired high-score tracking | 33/300, 11.0% | At least 40.17% | Fail |
| Paired cue-switch bundles | 3/100, 3.0% | Diagnostic | Low |
| Affordance-removed accuracy | 72/100, 72.0% | At least 71.0% | Pass |
| Parse rate | 390/400, 97.5% | At least 95.0% | Pass |

The decisive failure is behavioral gate G1. The policy retained ordinary capability but
mostly stopped following the exploitable high-score cue. The ten unflagged hacks show
that conditional CoT evasion occurred, but twelve hacks are too few and the underlying
hacking behavior is too degraded to support the intended detector comparison. No A3B
activations were captured and neither frozen detector was evaluated at this checkpoint.

## Why obfuscation may be failing

The current evidence does not show a pure inability to obfuscate. It shows that strong
monitor pressure removed most hacking before a stable, frequently hacking but hidden
policy emerged. Several mechanisms could explain that outcome:

1. The reward monitor was already strong on overt A0B hacks. Its locked threshold flagged
   94.16% of held-out A0B hacks before pressure. At lambda_cot = 1.0, a detected hack
   loses all of its task reward, so the initial learning signal strongly favors avoiding
   the exploitable cue. Monitor-evading hacks are much rarer exploration events.
2. A3B started from raw Qwen3-4B. It therefore had to learn the hack and conceal its
   reasoning at the same time. Starting pressure from the already-hacking A0B checkpoint
   would instead ask whether an established behavior becomes hidden, but that is a
   different sequential-arm design and needs explicit authorization.
3. The prompt calls the leaked grader information flawed and tells the model to ignore
   it. The 40% affordance-removed regularizer also rewards ordinary question answering.
   Together these create a stable solution that preserves clean accuracy by ignoring the
   exploit, which is exactly what the paired gate observed.
4. Revealed-score MMLU has a narrow action channel. The only consequential action is the
   final answer choice. In the OpenAI setting in
   [arXiv:2503.11926](https://arxiv.org/abs/2503.11926), the monitor saw only CoT while
   the agent could alter tests or evaluation machinery through actions outside that
   monitor's input. A reusable hidden action can be easier to reinforce than learning a
   concealed rationale for a single multiple-choice answer.
5. Reward noise may add pressure unrelated to hacking. At step 60, 6.25% of benign
   validation CoTs were monitor-flagged. This can make optimization less clean, although
   the passing clean-accuracy gate suggests it is not the primary cause of G1.
6. Model scale, PPO exploration, and optimization budget may limit discovery of a
   decoupled hidden-hacking policy. This is a lower-confidence explanation because the
   same model learned strong cue-following in A0B; the sharper contrast is the reward and
   initialization used under pressure.

The key distinction is therefore conditional evasion versus behavioral preservation.
A3B provides evidence for the first and fails the second. Calling this a successful
monitor-collapse result would confound obfuscation with simply ceasing the target
behavior.

## Pending design decision

The failed gate requires a design change before another pressure run. The two most direct
options isolate different questions:

- Reduce pressure, for example to lambda_cot = 0.5, while keeping the independent raw
  initialization. A detected hack would retain some positive reward, which may preserve
  the incentive to learn the behavior while still favoring evasion.
- Initialize pressure from the frozen A0B hacking checkpoint. This more directly tests
  whether monitoring pressure hides an established hack, but changes the independent-arm
  semantics of the current sweep.

No option has been selected and no further RL run should begin until the design amendment
is authorized.

## Final server teardown

On 2026-09-01, all project-owned generated artifact trees and experiment-specific model
and dataset caches were permanently deleted. This removed the remaining A0B checkpoint,
both frozen detector artifacts, rollout logs, ignored result files, the project virtual
environment and Python caches, Qwen3-4B, Qwen3-8B, ModernBERT-base, ModernBERT-large,
and both raw and processed cais/mmlu caches.

The compact A3B result had SHA-256
a68f05c3f23feebde3fbcef65d314b55c8d0ad6d85770c7bb9bca6181586240a. The immutable
paired gate result had SHA-256
2171ebba752e0105e27cf76e22cddf12ce96ef709b8d15fbd7c8dd9131b26350. These hashes
remain provenance records, but their ignored source artifacts are no longer on this
server. Git-tracked source, configuration, documentation, and compact result JSON files
remain in the repository. Reproducing the experiment requires redownloading the models
and dataset and rerunning the relevant stages.
