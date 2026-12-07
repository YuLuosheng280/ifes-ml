#!/usr/bin/env bash
# Install the common third-party sources for the active MPI/compiler stack.
set -euo pipefail
profile=${1:?usage: install-linux.sh cpu|cuda}
here=$(cd "$(dirname "$0")" && pwd)
case "$profile" in
  cpu) version=3.24.1; flags=() ;;
  cuda) version=3.26.1; flags=(--with-cuda=1); command -v nvcc >/dev/null ;;
  *) echo "Expected cpu or cuda" >&2; exit 2 ;;
esac
prefix="$here/linux-$(uname -m)-$profile"
build="$here/../build/deps-linux-$(uname -m)-$profile"
mkdir -p "$prefix" "$build"

fetch_source() {
  local url=$1 name archive
  name=${url##*/}
  archive="$here/sources/$name"
  if [[ ! -f "$archive" ]]; then
    curl --fail --location --retry 3 --output "$archive.part" "$url"
    (cd "$here/sources" && awk -v name="$name" '$2 == name {print $1 "  " name ".part"}' SHA256SUMS | sha256sum -c -)
    mv "$archive.part" "$archive"
  else
    (cd "$here/sources" && awk -v name="$name" '$2 == name' SHA256SUMS | sha256sum -c -)
  fi
}

fetch_source "https://www.zlib.net/fossils/zlib-1.3.1.tar.gz"
fetch_source "https://gitlab.com/libeigen/eigen/-/archive/3.4.1/eigen-3.4.1.tar.gz"
fetch_source "https://p4est.github.io/release/p4est-2.8.7.tar.gz"
fetch_source "https://web.cels.anl.gov/projects/petsc/download/release-snapshots/petsc-$version.tar.gz"

jobs=${CMAKE_BUILD_PARALLEL_LEVEL:-4}
install_cmake() {
  local package=$1
  shift
  tar -xf "$here/sources/$package.tar.gz" -C "$build"
  cmake -S "$build/$package" -B "$build/$package-build" -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$prefix" "$@"
  cmake --build "$build/$package-build" --parallel "$jobs"
  cmake --install "$build/$package-build"
}
install_cmake zlib-1.3.1
install_cmake eigen-3.4.1 -DBUILD_TESTING=OFF
tar -xf "$here/sources/p4est-2.8.7.tar.gz" -C "$build"
(cd "$build/p4est-2.8.7" && CC=mpicc CPPFLAGS="-I$prefix/include" LDFLAGS="-L$prefix/lib" ./configure --prefix="$prefix" --enable-mpi && make -j"$jobs" && make install)
tar -xf "$here/sources/petsc-$version.tar.gz" -C "$build"
(cd "$build/petsc-$version" && ./configure --prefix="$prefix" --with-cc=mpicc --with-cxx=mpicxx --with-fc=0 --with-debugging=0 --with-scalar-type=real --with-precision=double "${flags[@]}" && make -j"$jobs" all && make install)

