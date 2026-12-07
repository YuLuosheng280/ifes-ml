# Build and launch options

## Single NVIDIA GPU on Windows

Use the [native Windows CUDA guide](windows-cuda.md) for the Intel MPI build and direct solver invocation.

## Multiple NVIDIA GPUs on one node

Build R19 using the [CUDA instructions](../README.md#build-and-run-on-nvidia-gpus). In `tools/launch.py cuda N`, replace `N` with the number of GPUs assigned to the job. The launcher selects from the GPUs visible to CUDA and binds one MPI rank to each selected GPU. All selected GPUs must support peer access through CUDA IPC. Use the same CUDA-aware Open MPI and UCX libraries at build and run time. Set `R19_OUT` to keep the UCX logs if you need to diagnose device communication.

If you already have a compatible CUDA SDK with PETSc, p4est/libsc, Eigen, and zlib, point CMake to it with `-DSOFTWALL_SDK_PREFIX=/path/to/sdk` and add its `lib` directory to `LD_LIBRARY_PATH`. The CUDA mechanics backend uses an FP32/FP64 mixed-precision GAMG preconditioner by default. Pass `-r19_mechanical_fp64` to use its FP64 path.

## Multicore CPU

Set the number of MPI processes with `mpiexec -n N`. For a one-process-per-core run, keep `OMP_NUM_THREADS=1` and set `N` to the number of physical cores allocated to the job. Use your MPI launcher's core binding options when you need explicit affinity. `OMP_NUM_THREADS` controls the OpenMP threads per process used for local material updates.

### Linux

Install a C++17 compiler, CMake 3.20 or later, Python 3, curl, Open MPI, and BLAS/LAPACK. The CPU installer builds PETSc 3.24.1, p4est/libsc 2.8.7, Eigen 3.4.1, and zlib 1.3.1. Run from the repository root:

```bash
bash libs/install-linux.sh cpu
cmake -S . -B build/cpu -DCMAKE_BUILD_TYPE=Release
cmake --build build/cpu --parallel 4
export LD_LIBRARY_PATH="$PWD/libs/linux-$(uname -m)-cpu/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mpiexec -n 1 ./build/cpu/solvers/implicit/implicit_solver \
  -options_file examples/moving-load/petsc.options \
  -case examples/moving-load/parameters.prm -output runs/moving-load-cpu
```

### Native Windows

Use a Visual Studio 2022 x64 developer shell with the C++ workload, CMake 3.20 or later, Ninja, Intel MPI and the MKL runtime. Prepare a compatible x64 Release SDK containing the PETSc 3.24.1 headers, DLL and import library, MPI-enabled p4est/libsc 2.8.7, Eigen 3.4.1 with its CMake package files, and zlib 1.3.1. If you already have those libraries installed in separate prefixes, [package-windows-cpu.py](../libs/package-windows-cpu.py) can assemble the relevant files into one SDK.

For an Intel MPI installation with `mpiexec.exe` on PATH, run the following in PowerShell from the repository root. Change the SDK and MKL paths to match the installed directories.

```powershell
$sdk = 'C:/r19-sdk'
$mkl = 'C:/Program Files (x86)/Intel/oneAPI/mkl/latest'
$mpi = (Get-Command mpiexec.exe).Source
$mpiRoot = Split-Path (Split-Path $mpi)
$env:Path = "$sdk/lib;$mkl/redist/intel64;$mkl/bin;$env:Path"
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
cmake -S . -B build/cpu -G Ninja -DCMAKE_BUILD_TYPE=Release `
  "-DSOFTWALL_SDK_PREFIX=$sdk" "-DMPIEXEC_EXECUTABLE=$mpi" `
  "-DMPI_C_HEADER_DIR=$mpiRoot/include" -DMPI_C_LIB_NAMES=impi `
  "-DMPI_impi_LIBRARY=$mpiRoot/lib/release/impi.lib"
cmake --build build/cpu --parallel 4
& $mpi -n 1 ./build/cpu/solvers/implicit/implicit_solver.exe `
  -options_file examples/moving-load/petsc.options `
  -case examples/moving-load -output runs/moving-load-1
ctest --test-dir build/cpu --output-on-failure
```

