import argparse
import os
import subprocess
import sys
from pathlib import Path


def download_all(project_dir: Path, dest_dir: Path, extra: str = "test") -> None:
    dest_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = dest_dir / "_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["TMPDIR"] = str(tmp_dir)
    env["PIP_CACHE_DIR"] = str(tmp_dir / "cache")

    target = f"{project_dir}[{extra}]" if extra else str(project_dir)

    cmd = [
        sys.executable,
        "-m",
        "pip",
        "download",
        "--dest",
        str(dest_dir),
        target,
    ]

    print("Running:", " ".join(cmd))
    subprocess.run(cmd, env=env, check=True)
    print(f"\nAll files saved to: {dest_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Manually download all dependencies for layerdistill-kit into a folder."
    )
    parser.add_argument(
        "--project",
        type=Path,
        default=Path.home() / "Documents" / "layerdistill-kit",
        help="Path to layerdistill-kit directory",
    )
    parser.add_argument(
        "--dest",
        type=Path,
        default=Path.home() / "layerdistill-wheels",
        help="Folder where downloaded wheel/source files will be saved",
    )
    parser.add_argument(
        "--extra",
        default="test",
        help="Optional dependency extra (default: test; use '' for none)",
    )
    args = parser.parse_args()
    download_all(args.project, args.dest, args.extra)


if __name__ == "__main__":
    main()