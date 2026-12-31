"""Exercise the release downloader offline with a synthetic manifest."""

from hashlib import sha256
from pathlib import Path
from runpy import run_path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

restore = run_path(Path(__file__).resolve().parents[1] / "scripts/fetch-archives.py")["restore"]


class FetchArchives(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.manifest = Path(temp.name) / "SHA256SUMS"
        self.archive = self.manifest.with_name("study.zip")
        self.digest = sha256(b"study").hexdigest()
        self.manifest.write_text(f"{self.digest}  ./study.zip\n{self.digest}  summary.json\n")

    def test_download_once_and_verify_every_time(self):
        def download(command, check):
            self.assertTrue(check)
            self.assertTrue(command[-1].endswith("/phase-7.4/study.zip"))
            Path(command[command.index("-o") + 1]).write_bytes(b"study")

        with patch("subprocess.run", side_effect=download):
            restore(self.manifest, "https://example.org/phase-7.4")
        with patch("subprocess.run", side_effect=AssertionError("unexpected download")):
            restore(self.manifest, "https://example.org/phase-7.4")
            self.archive.write_bytes(b"changed")
            with self.assertRaisesRegex(SystemExit, "SHA-256"):
                restore(self.manifest, "https://example.org/phase-7.4")
            self.assertEqual(self.archive.read_bytes(), b"changed")

    def test_invalid_download_never_becomes_an_archive(self):
        def download(command, check):
            Path(command[command.index("-o") + 1]).write_bytes(b"wrong")

        with patch("subprocess.run", side_effect=download):
            with self.assertRaisesRegex(SystemExit, "SHA-256"):
                restore(self.manifest, "https://example.org/phase-7.4")
        self.assertFalse(self.archive.exists())

    def test_reject_parent_paths(self):
        self.manifest.write_text(f"{self.digest}  ../study.zip\n")
        with self.assertRaisesRegex(SystemExit, "Invalid archive"):
            restore(self.manifest, "https://example.org/phase-7.4")


if __name__ == "__main__":
    unittest.main()
