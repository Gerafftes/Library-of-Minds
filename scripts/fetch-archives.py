"""Restore public study ZIPs at their original paths and verify each SHA-256."""

from argparse import ArgumentParser
from hashlib import file_digest
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

RESULTS = Path(__file__).resolve().parents[1] / "docs/results"
EARLY = ("https://raw.githubusercontent.com/Gerafftes/Library-of-Minds/"
         "de9eed6e5ababe8afd89422c4581ac68cb1a0ee1/docs/results")
PHASE74 = "https://github.com/Gerafftes/Library-of-Minds/releases/download/phase-7.4"


def verify(path, expected):
    with path.open("rb") as stream:
        actual = file_digest(stream, "sha256").hexdigest()
    if actual != expected:
        raise SystemExit(f"SHA-256 mismatch for {path}. Inspect the file before retrying.")


def restore(manifest, url):
    for line in manifest.read_text().splitlines():
        checksum, name = line.split()
        if not name.endswith(".zip"):
            continue
        name = name.removeprefix("./")
        if not re.fullmatch(r"[a-zA-Z0-9_-]+\.zip", name) or not re.fullmatch(r"[0-9a-f]{64}", checksum):
            raise SystemExit(f"Invalid archive entry in {manifest}")
        path = manifest.parent / name
        if path.is_symlink():
            raise SystemExit(f"Refusing a symbolic link at {path}")
        if path.exists():
            verify(path, checksum)
        else:
            print(f"Downloading {name}", flush=True)
            with TemporaryDirectory(dir=manifest.parent) as temp:
                download = Path(temp) / name
                subprocess.run([
                    "curl", "-fsSL", "--proto", "=https", "--retry", "3", "--max-time", "180",
                    "-o", download, f"{url}/{name}",
                ], check=True)
                verify(download, checksum)
                path.hardlink_to(download)
        print(f"Verified {name}")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("phase", nargs="?", choices=["5-6", "7.4", "all"], default="all")
    args = parser.parse_args()
    if args.phase in ("5-6", "all"):
        restore(RESULTS / "SHA256SUMS", EARLY)
    if args.phase in ("7.4", "all"):
        manifests = sorted((RESULTS / "phase7-4").glob("*/SHA256SUMS"))
        if len(manifests) != 9:
            raise SystemExit("Expected all nine Phase 7.4 study manifests.")
        for manifest in manifests:
            restore(manifest, PHASE74)


if __name__ == "__main__":
    try:
        main()
    except (subprocess.CalledProcessError, OSError) as error:
        raise SystemExit(str(error)) from error
