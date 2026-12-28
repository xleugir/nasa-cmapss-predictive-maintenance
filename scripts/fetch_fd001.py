"""Fetch only the three FD001 files, or import an existing NASA ZIP. Standard library only."""

import argparse
import hashlib
import io
import zipfile
from pathlib import Path
from urllib.request import urlopen

SOURCE = "https://data-nasa-bucket-production.s3.us-east-1.amazonaws.com/legacy/CMAPSSData.zip"
FILES = ("train_FD001.txt", "test_FD001.txt", "RUL_FD001.txt")
ROOT = Path(__file__).resolve().parents[1]
LIMIT = 64 * 1024 * 1024


def unpack(payload: bytes, dest: Path) -> None:
    if len(payload) > LIMIT:
        raise ValueError("Archive too large")
    contents = {}
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        for name in FILES:
            matches = [m for m in archive.infolist() if m.filename.split("/")[-1] == name]
            if len(matches) != 1 or not 0 < matches[0].file_size <= LIMIT:
                raise ValueError(f"Missing, duplicate or invalid member: {name}")
            contents[name] = archive.read(matches[0])
    dest.mkdir(parents=True, exist_ok=True)
    for name, data in contents.items():
        path = dest / name
        if path.is_symlink() or (path.exists() and path.read_bytes() != data):
            raise FileExistsError(f"Refusing to overwrite {path}")
    for name, data in contents.items():
        path = dest / name
        if not path.exists():
            with path.open("xb") as stream:
                stream.write(data)
        print(name, "SHA256", hashlib.sha256(data).hexdigest())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zip", type=Path, help="Local copy of CMAPSSData.zip")
    args = parser.parse_args()
    if args.zip:
        payload = args.zip.read_bytes()
    else:
        with urlopen(SOURCE, timeout=60) as response:
            payload = response.read(LIMIT + 1)
    unpack(payload, ROOT / "data" / "raw")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, zipfile.BadZipFile) as error:
        raise SystemExit(f"{error}. Check NASA source or use --zip PATH.") from error
