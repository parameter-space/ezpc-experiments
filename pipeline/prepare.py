"""Copy local inputs or tables without changing the source files."""
import shutil
import sys
from pathlib import Path


def main(args):
    if not args or len(args) % 2:
        raise SystemExit("Expected pairs of source and destination files.")
    for src, dest in zip(args[::2], args[1::2]):
        target = Path(dest)
        target.parent.mkdir(parents=True, exist_ok=True)
        with open(src, "rb") as reader, target.open("xb") as writer:
            shutil.copyfileobj(reader, writer, 1024 * 1024)


if __name__ == "__main__":
    main(sys.argv[1:])
