"""Write your installed library versions into requirements.txt and .python-version,
so GitHub Actions and deployment can load models trained on your computer."""
import re
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    path = ROOT / "requirements.txt"
    lines = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        name = re.split(r"[=<>~!]", line.strip())[0]
        if name and not name.startswith("#"):
            try:
                line = f"{name}=={version(name)}"
            except PackageNotFoundError:
                print("Not installed, left as it is:", name)
        lines.append(line)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    python = f"{sys.version_info.major}.{sys.version_info.minor}"
    (ROOT / ".python-version").write_text(python + "\n", encoding="utf-8")
    print(f"Pinned {len(lines)} libraries. Python {python}.")


if __name__ == "__main__":
    main()