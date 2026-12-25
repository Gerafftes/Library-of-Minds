"""Verify the Phase 7.4 release inventory and the public evidence for Experiment Y."""

import hashlib
import json
from pathlib import Path
from zipfile import ZipFile


DOCS = Path(__file__).resolve().parents[1] / "docs"
DATA = DOCS / "results/phase7-4"
FINAL = DATA / "final-y"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    if not __debug__:
        raise SystemExit("Run without -O so the evidence checks are active.")
    studies = sorted(DATA.glob("*/SHA256SUMS"))
    checked = {}
    for manifest in studies:
        for line in manifest.read_text().splitlines():
            checksum, name = line.split()
            path = manifest.parent / name
            assert path not in checked and digest(path) == checksum, path
            checked[path] = checksum
    assert len(studies) == 9 and len(checked) == 124
    archives = sorted(DATA.glob("*/*.zip"))
    assert len(archives) == 12 and all(path in checked for path in archives)
    for path in archives:
        with ZipFile(path) as archive:
            assert archive.testzip() is None, path

    deck_path = FINAL / "finalists.json"
    deck = json.loads(deck_path.read_bytes())
    commitments = DATA / "held-out-sha256.json"
    preflight = DATA / "preflight.json"
    assert deck["plan_sha256"] == digest(DOCS / "phase-7.4-final-plan.md")
    assert deck["benchmark_protocol_sha256"] == digest(DOCS / "phase-7.4-benchmark.md")
    assert deck["preflight_sha256"] == digest(preflight)
    assert deck["rules"] == json.loads(preflight.read_bytes())["rules"]
    assert deck["commitments_sha256"] == digest(commitments)
    assert deck["commitments"] == json.loads(commitments.read_bytes())
    assert deck["public_run_table_sha256"] == checked[FINAL / "by-run.csv"]
    assert len(deck["slots"]) == len({s["name"] for s in deck["slots"]}) == 56
    for slot in deck["slots"]:
        address = FINAL / "finalists" / (slot["name"] + ".babel")
        assert checked[address] == slot["address_sha256"], address

    with ZipFile(FINAL / "heldout-audit.zip") as archive:
        exposure = json.loads(archive.read("exposure.json"))
        assert exposure == json.loads((FINAL / "exposure.json").read_bytes())
        assert exposure["manifest_sha256"] == checked[deck_path]
        assert exposure["freeze_commit"] == "c2f01b93cadfb7feb340da0bccf703e7827d62a7"
        banks = deck["commitments"]["banks"]
        assert len(banks) == 14
        expected = {"exposure.json", "heldout-resource.json"}
        for bank in banks:
            name = f"heldout/{bank['benchmark']}-{bank['condition']}.json"
            expected.add(name)
            row = json.loads(archive.read(name))
            assert row["manifest_sha256"] == checked[deck_path] and row["bank_sha256"] == bank["sha256"], name
        assert len(expected) == len(archive.namelist()) == 16 and set(archive.namelist()) == expected

    assets = {path.name: checked[path] for path in [*archives, deck_path]}
    for path in (commitments, preflight, DOCS / "phase-7.4-report.md", DOCS / "phase-7.4-reproduction.md"):
        assets[path.name] = digest(path)
    assert len(assets) == 17
    lines = [f"{assets[name]}  {name}" for name in sorted(assets)]
    assert (DATA / "SHA256SUMS").read_text().splitlines() == lines, "Release inventory differs"
    print("Verified 124 study files, 12 ZIPs, 56 finalist slots, 14 bank receipts and the release manifest.")


if __name__ == "__main__":
    main()
