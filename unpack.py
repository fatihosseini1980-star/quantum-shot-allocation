"""Restore the compressed CSVs for local analyses. Existing files are preserved."""
from pathlib import Path, PurePosixPath
import argparse
import zipfile

ROOT = Path(__file__).resolve().parent


def restore(dest=ROOT, historical=False):
    archives = ["data-results.zip"]
    if historical:
        archives.append("exploratory.zip")
    for archive in archives:
        count = 0
        with zipfile.ZipFile(ROOT / archive) as source:
            for info in source.infolist():
                name = PurePosixPath(info.filename)
                extensions = {".csv", ".py"} if archive == "exploratory.zip" else {".csv"}
                if name.suffix not in extensions or ".." in name.parts or name.is_absolute():
                    raise ValueError(f"Unexpected member {name}")
                target = (dest / name).resolve()
                if not target.is_relative_to(dest.resolve()):
                    raise ValueError(f"Path outside the project {name}")
                if target.exists():
                    continue
                target.parent.mkdir(exist_ok=True, parents=True)
                payload = source.read(info)
                with target.open("xb") as file:
                    file.write(payload)
                count += 1
        print(f"Restored {count} files from {archive}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all", action="store_true", help="Include historical experiments")
    restore(historical=parser.parse_args().all)
