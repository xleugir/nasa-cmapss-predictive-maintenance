"""Verify FD001 fingerprints and audit only the training trajectories."""

import hashlib
import json
from pathlib import Path

from cmapss.data import read_trajectories, training_summary

ROOT = Path(__file__).resolve().parents[1]


def verify_files(raw: Path, digests: dict[str, str]) -> None:
    """Read the three original files as bytes only during verification."""
    for name in ("train_FD001.txt", "test_FD001.txt", "RUL_FD001.txt"):
        with (raw / name).open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual != digests[name]:
            raise ValueError(f"SHA-256 mismatch for {name}")


def main() -> None:
    raw = ROOT / "data" / "raw"
    manifest = json.loads((ROOT / "docs" / "fd001_manifest.json").read_text(encoding="utf-8"))
    verify_files(raw, manifest["files_sha256"])
    train = read_trajectories(raw / "train_FD001.txt", require_sorted=True)
    report = training_summary(train)
    report["training_sha256"] = manifest["files_sha256"]["train_FD001.txt"]
    output = ROOT / "reports" / "training_audit.json"
    output.parent.mkdir(exist_ok=True)
    content = json.dumps(report, indent=2, allow_nan=False)
    output.write_text(content + "\n", encoding="utf-8")
    print(content)


if __name__ == "__main__":
    main()
