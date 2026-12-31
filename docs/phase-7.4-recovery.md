# Experiment T · reverse search and recovery

[Frozen protocol](phase-7.4-recovery-plan.md) · [Character Selection fitness](phase-7.4-fitness.md)

## Loss under controlled damage

The trained seed-226 Q8 reference reproduced 4,096/4,096 exact answers on the established public validation bank. It also scored 512/512 on the separate public recovery bank. Retention and full recovery use a threshold of 95% raw exact in the familiar Character Selection layout.

The nine signed doses span 0.001% through 100% of the 108,288 codes. They apply 1, 11, 108, 1,083, 5,414, 10,829, 27,072, 54,144 and 108,288 realized edits. Each signed step has magnitude 1–32 with clipping and boundary reflection. There are eight independent draws per dose and eight cumulative chains. The chains apply newly added coordinates without revisits.

- **Independent damage.** All eight replicates remained above the retention threshold through 50%. At 100%, five remained at 100%, one reached 93.75% and two reached 75%. This was the first observed threshold crossing for those three seeds.
- **Cumulative damage.** Every one of the eight chains retained 100% at every dose, including changes to all 108,288 codes. Each chain is one nested trajectory. Its endpoints use a different set of seeds from the independent experiment.
- **Random reinitialization.** Replacing the complete output head from the layer-specific prior reduced every replicate to zero. Full model reinitialization had a median of 0% and a maximum of 8.98%. Token embeddings, position embeddings and attention each had a median of 25% after reinitialization. These interventions replace a tensor scope and have a different weight distribution from signed edits.

Neither signed family reached the 25% baseline in any replicate. The results locate a retention-loss onset for some signed directions and a task collapse under specific resets for this trained reference. [Loss and reinitialization curves](results/phase7-4/recovery/damage-curves.png) · [All damage observations](results/phase7-4/recovery/damage-by-seed.csv)

## Recovery on a common budget

The four moderate starts scored 75% and the four severe starts scored 0%, 0%, 25% and 25% on the public recovery bank. After the eight shared proposals, the moderate median remained 75% and the severe median reached 50%. The remaining 242 proposals per run followed the method's own policy. All methods used the same 260-coordinate mask around the trained answer rows and 24,000 discovery logits per run. Discovery incumbents were scored on the separate 512-prompt recovery bank after each run.

| Method | Moderate final raw exact | Moderate full recovery | Severe final raw exact | Severe full recovery | Median severe loss recovered |
| --- | ---: | ---: | ---: | ---: | ---: |
| Random Search | 75% | 0/4 | 87.5% | 2/4 | 87.5% |
| Hill Climbing | 100% | 4/4 | 75% | 1/4 | 70.83% |
| Standard Evolution | 100% | 4/4 | 62.5% | 0/4 | 58.33% |
| MAP-Elites | 75% | 1/4 | 50% | 0/4 | 50.00% |

Final raw exact and recovered fractions are medians. On moderate starts, Hill Climbing reached full recovery on all four by the 9,984-logit checkpoint. Standard Evolution reached it on all four by 24,000. On severe starts, Random Search had the strongest median and reached full recovery on two starts. MAP-Elites occupied 4–12 cells across the final runs. Its extra retention criterion required no additional evaluations. The results are descriptive across four starts per severity under the fixed policy and budget.

The 32 runs used 768,000 logical optimization logits and 131,072 validation logits. The fixed trunk required 608 forward evaluations to build the two readout caches. All 8,000 proposals and their selected incumbents were reconstructed independently from the damage addresses, proposal seeds, masks and logged scores. A separate Python replay reproduced all 240 damage addresses and their parameter distances. This comparison concerns local recovery from trained provenance.

[Recovery curves](results/phase7-4/recovery/recovery-curves.png) · [Per-start recovery data](results/phase7-4/recovery/recovery-by-seed.csv) · [Summary](results/phase7-4/recovery/summary.json)

## Saved starts for Auftrag 8

The eight damaged `.babel` files are inside `starts/` in the audit ZIP. The [start manifest](results/phase7-4/recovery/starts.json) gives the canonical IDs, file hashes, exact mask indices, damage seeds and enrollment scores. The archive also preserves the original reference, final discovery incumbents and the proposal and damage logs. The held-out panel remains sealed.

[Audit ZIP with full Q8 addresses](https://github.com/Gerafftes/Library-of-Minds/releases/download/phase-7.4/recovery-audit.zip) · [SHA-256 checksums](results/phase7-4/recovery/SHA256SUMS)

## Reproduce

Use the [reference Python environment](reference.md#regenerate-test-fixtures) with Matplotlib 3.10.8. The preparation step verifies and extracts the canonical reference from the Experiment Q archive in the checkout.

```sh
python3 scripts/fetch-archives.py 7.4
cargo build --locked --release --manifest-path crates/mind-engine/Cargo.toml --example recovery_t
engine=crates/mind-engine/target/release/examples/recovery_t
run=$(mktemp -d)
python tests/reference/recovery_t.py prepare "$run"
"$engine" damage "$run/reference.babel" "$run" > "$run/damage.jsonl"
python tests/reference/recovery_t.py select "$run"
"$engine" recover "$run" > "$run/recovery.jsonl"
python tests/reference/recovery_t.py analyze "$run" "$run/report"
```

For an audit replay, extract `recovery-audit.zip` into a fresh directory and use that directory as the input to `analyze`.
