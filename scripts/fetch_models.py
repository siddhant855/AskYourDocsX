"""Prepare an offline model directory without loading arbitrary model code."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

from core.config import BGE, CROSS, MINI, REVISIONS


def checksum(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fetch(root: Path, name: str):
    manifest = json.loads(Path(__file__).with_name("model-files.json").read_text())[name]
    rev = REVISIONS[name]
    if rev != manifest["revision"]:
        raise ValueError("Model revision differs from manifest.")
    print(f"Checking {name} at {rev}")
    for file, digest in manifest["files"].items():
        path = root / name / file
        if path.exists():
            if checksum(path) != digest:
                raise ValueError(f"Different local file at {path}. Use an empty model directory.")
            continue
        path.parent.mkdir(exist_ok=True, parents=True)
        with NamedTemporaryFile(dir=path.parent, delete=False) as target:
            temporary = Path(target.name)
        try:
            with (
                urlopen(
                    f"https://huggingface.co/{name}/resolve/{rev}/{file}", timeout=150
                ) as source,
                temporary.open("wb") as out,
            ):
                shutil.copyfileobj(source, out)
            if checksum(temporary) != digest:
                raise ValueError(f"Checksum mismatch for {file}")
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", type=Path, default=Path("models"))
    parser.add_argument("--model", choices=["bge", "mini", "cross", "all"], default="all")
    args = parser.parse_args()
    for key, name in (("bge", BGE), ("mini", MINI), ("cross", CROSS)):
        if args.model in (key, "all"):
            fetch(args.dir, name)
