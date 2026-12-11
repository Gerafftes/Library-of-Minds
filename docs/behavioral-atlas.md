# Behavioral Atlas

The Research Lab maps Q8 models by their greedy byte outputs and correct reactions to controlled changes. Each point is evaluated on one fixed benchmark bank. Models use the same 108,288-parameter transformer and `babel-q8-v1` addresses as Complete Babel. [Phase 7.3 results](results/phase7-3/report.md)

## Axes and scores

- **Output diversity (X)** is the entropy of the empirical greedy-byte frequencies divided by `ln(min(number of prompts, 256))`. The output is unrestricted over all 256 bytes. For example, emitting the correct four symbols equally often on 48 prompts gives `ln(4) / ln(48) ≈ 0.358`.
- **Correct input sensitivity (Y)** is the arithmetic mean of the per-probe correct-reaction rates. A comparison is correct when both greedy outputs match their respective targets. The target must change for a relevant value or query change. The target stays fixed for a distractor or tag change. Character Selection has relevant-value and irrelevant-tag probes. Retrieval also has query and irrelevant-value probes.
- **Input sensitivity** is the arithmetic mean of the per-probe mean total variation distances, `½ Σ |p₁(byte) − p₂(byte)|`. It can be high for wrong answers.
- **Softmax entropy** is the mean of `−Σ p ln p` over the 256-byte distribution of each prompt. **Greedy entropy** uses the empirical distribution of actual outputs. Both are in nats.
- **Answer mass** averages the sum of probabilities assigned to the four valid answers. **Conditional accuracy** measures restricted argmax accuracy over those four answers. **Conditional target probability** averages the target probability divided by answer mass for each prompt.
- **Raw exact match** counts correct unrestricted outputs. **Pair exact match** counts retrieval records whose two queries are both correct. **Dominant output rate** is the frequency of the most common greedy byte. **Weight sparsity** is the fraction of Q8 codes equal to zero.

Both axes have fixed edges at 0.1, 0.2, …, 0.9. Bins include their left edge. The final bin includes 1. Cells use `10 × y_bin + x_bin`, with cell 0 at the lower left. Change either task, discovery seed or tag count only for a separate atlas. A high diversity score, a populated cell or a diagnostic label alone provides no evidence of a skill.

## Diagnostic labels

| Label | Rule in `behavior-profile-v1` |
| --- | --- |
| Constant output | The same raw byte on every prompt. |
| Dominant byte | Most common raw byte on at least 80% of prompts. |
| Low / high answer mass | Mean answer mass at most 5% or at least 50%. |
| Input insensitive / sensitive | Mean total variation at most 1% or at least 10%. |
| Position dependent | Retrieval outputs match the value at one fixed record position on at least 90% of prompts. |
| Correct query reaction | At least half the retrieval pairs are correct. |
| Task specialized | At least 75% primary discovery accuracy. |
| Independently validated | Every held-out condition clears its chance controls at the simultaneous lower confidence bound. |

The labels may overlap. The independent label requires a separate assessment. The fixed-position control and order-swap result remain visible even when the independent label is absent.

## Research Lab

Open **Behavioral Atlas**. Choose a search or use **Population maps and saved experiments** to import an archive or map local Q8 files into a named group. Filter saved experiments by model group, benchmark and search method. Use **Color by** to switch between candidate count and best task accuracy. Select a cell with the pointer or arrow keys to inspect its bounds, count, first discovery budget and best model.

The inspector shows the canonical model ID, sampled or mutated origin, available parent ID, all raw predictions and any attached independent results. Download the full Q8 address or open it in Complete Babel. The published population and search archives contain importable JSON files. [Quality-Diversity Lab](quality-diversity.md)
