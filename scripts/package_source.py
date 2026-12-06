"""Make a small Colab/Kaggle source bundle; excludes data, environments and weights."""
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]


def main():
    archive = ROOT / "roadlens-source.zip"
    files = []
    for folder in ("app", "scripts", "configs", "notebooks", "docs", "tests"):
        files.extend(path for path in (ROOT / folder).rglob("*")
                     if path.is_file() and "__pycache__" not in path.parts and path.suffix != ".pyc")
    files.extend(ROOT / name for name in ("README.md", "requirements.txt", "requirements-ml.txt", "requirements-dev.txt", ".gitignore", "start.bat"))
    with ZipFile(archive, "w", ZIP_DEFLATED) as zf:
        for path in sorted(files):
            if path.is_file():
                zf.write(path, path.relative_to(ROOT).as_posix())
        zf.writestr("weights/.gitkeep", "")
    print(f"{archive} ({archive.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
