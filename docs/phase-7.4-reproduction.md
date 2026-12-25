# Phase 7.4 · Verify the release and replay Experiment Y

[Guide with linked evidence](https://github.com/Gerafftes/Library-of-Minds/blob/phase-7.4/docs/phase-7.4-reproduction.md) · [Report](phase-7.4-report.md) · [Release assets](https://github.com/Gerafftes/Library-of-Minds/releases/tag/phase-7.4)

The public replay rebuilds nine CSV tables, the summary and the exposure receipt. It reads recorded search traces, model exports, costs and tag outcomes. It requires no private data. The original inference on reserved prompts stays confidential. A replay verifies the archived analysis and gives no new independent observations.

## 1. Check the tag and the downloads

Run the blocks in order in one Bash shell, starting in a fresh directory. Use Git, curl, tar, unzip, shasum and Python 3.14. The reference run used Python 3.14.5, NumPy 2.5.5 and PyTorch 2.15.0 on macOS ARM64. Keep Python assertions enabled. Use a fresh work directory for each replay.

```bash
set -euo pipefail
git clone --branch phase-7.4 --single-branch https://github.com/Gerafftes/Library-of-Minds.git
cd Library-of-Minds
git rev-parse HEAD
test "$(git rev-parse HEAD)" = "$(git rev-parse 'phase-7.4^{commit}')"
data=docs/results/phase7-4
expected=$data/final-y
python3 tests/check_phase74.py

work=$(mktemp -d)
assets=$work/assets
mkdir "$assets"
url=https://github.com/Gerafftes/Library-of-Minds/releases/download/phase-7.4
curl -fsSL "$url/SHA256SUMS" -o "$assets/SHA256SUMS"
cmp "$data/SHA256SUMS" "$assets/SHA256SUMS"
while read -r hash file; do
  curl -fsSL "$url/$file" -o "$assets/$file"
done < "$data/SHA256SUMS"
(cd "$assets" && shasum -a 256 -c SHA256SUMS)
```

Compare the printed commit with the [release notes](https://github.com/Gerafftes/Library-of-Minds/releases/tag/phase-7.4) and the [tag's check runs](https://api.github.com/repos/Gerafftes/Library-of-Minds/commits/phase-7.4/check-runs). The [inventory check](../tests/check_phase74.py) verifies the nine study manifests covering 124 files, ZIP integrity and the public links between the frozen plan, preflight, 56 addresses, commitments and receipts. The flat [release manifest](results/phase7-4/SHA256SUMS) covers the 12 ZIPs, three public JSON inputs and two Markdown documents. Every line must pass before extraction.

## 2. Verify the freeze

The [exposure receipt](results/phase7-4/final-y/exposure.json) records the freeze commit and the digest of the [finalist manifest](results/phase7-4/final-y/finalists.json). Check that the inputs and addresses still match those in the freeze. The following commands exit successfully without differences.

```bash
freeze=c2f01b93cadfb7feb340da0bccf703e7827d62a7
git merge-base --is-ancestor "$freeze" HEAD
git diff --exit-code "$freeze" HEAD -- docs/phase-7.4-final-plan.md docs/phase-7.4-benchmark.md \
  "$data/preflight.json" "$data/held-out-sha256.json" "$expected/finalists.json" "$expected/finalists"
```

The [original assessor](../engine/examples/final_y_confirm.rs) checked the executable and regenerated bank hashes at first access. Here the [public auditor](../tests/reference/final_y_audit.py) checks the stored bank hashes against the committed manifest. It verifies tag means against exact counts, recomputes the corrected bounds and checks the decisions. The archive contains per-tag scores, counters and receipts. Do not run the private assessor or regenerate the reserved banks for this replay.

## 3. Rebuild the tables from the release assets

Use an isolated copy of the analysis scripts. It receives the U/V checksum file for the separate recovery comparison. The only experiment data it reads come from the verified downloads. Keep the tagged output tables outside this directory for comparison.

```bash
python3 -m venv "$work/venv"
source "$work/venv/bin/activate"
python -m pip install -r tests/reference/requirements.txt
git archive HEAD tests/reference "$data/es-transformer/SHA256SUMS" | tar -xf - -C "$work"
cp "$assets/preflight.json" "$work/$data/"
cp "$assets/es-transformer-audit.zip" "$work/$data/es-transformer/"
run=$work/replay
mkdir "$run"
for part in resource-audit search-character search-retrieval heldout-audit; do
  unzip -q "$assets/$part.zip" -d "$run"
done
python "$work/tests/reference/final_y_report.py" "$run" "$run/tables" "$assets/finalists.json"
for file in "$expected"/*.csv "$expected/summary.json" "$expected/exposure.json"; do
  cmp "$file" "$run/tables/${file##*/}"
done
printf 'Replay matches. Tables in %s\n' "$run/tables"
```

Expect `Verified 576 public checkpoints and 392 frozen held-out slot–bank results.` Each `cmp` requires byte identity. The [report generator](../tests/reference/final_y_report.py) includes the observed timings from the run receipts. The [study checksums](results/phase7-4/final-y/SHA256SUMS) cover the reference files.

| Rebuilt table | Data rows | What to check |
| --- | ---: | --- |
| [by-run.csv](results/phase7-4/final-y/by-run.csv) | 576 | 288 searches at two budgets |
| [paired-by-seed.csv](results/phase7-4/final-y/paired-by-seed.csv) | 1,152 | Differences against Random Search and Standard Evolution |
| [registered-differences.csv](results/phase7-4/final-y/registered-differences.csv) | 168 | Strict accuracy and coverage margins |
| [cost-to-target.csv](results/phase7-4/final-y/cost-to-target.csv) | 24 | Censored comparisons |
| [recovery-comparison.csv](results/phase7-4/final-y/recovery-comparison.csv) | 8 | Trained starts at 22,272 logits |
| [heldout-by-bank.csv](results/phase7-4/final-y/heldout-by-bank.csv) | 392 | 0/336 search decisions and 3/56 control decisions pass |
| [heldout-by-model.csv](results/phase7-4/final-y/heldout-by-model.csv) | 56 | Zero slots pass all seven banks |
| [heldout-paired-tags.csv](results/phase7-4/final-y/heldout-paired-tags.csv) | 294 | Descriptive within-tag comparisons |
| [heldout-work.csv](results/phase7-4/final-y/heldout-work.csv) | 14 | 28 logical slots and 27 distinct addresses per bank |

Optional figures use Matplotlib 3.10.8. Font and renderer differences can affect image bytes.

```bash
python -m pip install matplotlib==3.10.8
cp "$assets/finalists.json" "$run/tables/"
python "$work/tests/reference/final_y_plots.py" "$run/tables"
```

## Archive index

The ZIPs keep their original names and bytes. Follow the individual reports for earlier experiments. Their public training and discovery data are separate from Y's confidential confirmation panel.

| Study | Release files | Method and checksums |
| --- | --- | --- |
| Trained controls | `retrieval-references.zip` | [Protocol](phase-7.4-references.md) · [Hashes](results/phase7-4/references/SHA256SUMS) |
| Q | `fitness-q-audit.zip` | [Fitness](phase-7.4-fitness.md) · [Hashes](results/phase7-4/fitness-q/SHA256SUMS) |
| R and S | `landscape-audit.zip` | [Landscape](phase-7.4-landscape.md) · [Hashes](results/phase7-4/landscape/SHA256SUMS) |
| T | `recovery-audit.zip` | [Recovery](phase-7.4-recovery.md) · [Hashes](results/phase7-4/recovery/SHA256SUMS) |
| ES controls | `es-audit.zip` | [NumPy checks](phase-7.4-es.md) · [Hashes](results/phase7-4/es-controls/SHA256SUMS) |
| U and V | `es-transformer-audit.zip` | [FP32 and Q8](phase-7.4-es-transformer.md) · [Hashes](results/phase7-4/es-transformer/SHA256SUMS) |
| W | `subspace-w-audit.zip` | [Subspaces](phase-7.4-subspace.md) · [Hashes](results/phase7-4/subspace-w/SHA256SUMS) |
| X | `atlas-x-audit.zip` | [Coverage](phase-7.4-atlas.md) · [Hashes](results/phase7-4/atlas-x/SHA256SUMS) |
| Y | `search-character.zip`, `search-retrieval.zip`, `resource-audit.zip`, `heldout-audit.zip` | [Comparison and confirmation](phase-7.4-final.md) · [Hashes](results/phase7-4/final-y/SHA256SUMS) |
