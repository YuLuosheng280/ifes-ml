"""Export the R19 Windows CPU SDK from compatible installed release packages."""
import argparse
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

parser = argparse.ArgumentParser()
for arg in ("petsc", "p4est", "vcpkg", "output"):
    parser.add_argument("--" + arg, type=Path, required=True)
args = parser.parse_args()
items = [
    (args.petsc, ["include", "lib/libpetsc.lib", "lib/libpetsc.dll"]),
    (args.p4est, ["include", "lib/p4est.lib", "lib/sc.lib"]),
    (args.vcpkg, ["include/eigen3", "share/eigen3", "include/zlib.h",
                  "include/zconf.h", "lib/zlib.lib", "share/zlib"]),
]
with ZipFile(args.output, "x", ZIP_DEFLATED, compresslevel=4) as archive:
    for prefix, entries in items:
        for entry in entries:
            source = prefix / entry
            files = sorted(source.rglob("*")) if source.is_dir() else [source]
            for path in files:
                if path.is_file():
                    archive.write(path, path.relative_to(prefix))
                elif not path.exists():
                    raise FileNotFoundError(path)
    for prefix, package in [(args.petsc, "petsc"), (args.p4est, "p4est")]:
        for path in sorted((prefix / "share").rglob("*")):
            if path.is_file() and any(t in path.name.lower() for t in ("license","copying","copyright")):
                archive.write(path, "licenses/" + package + "/" + path.relative_to(prefix).as_posix())

