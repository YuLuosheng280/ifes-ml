# Single NVIDIA GPU on native Windows

This procedure builds the solver from a GitHub checkout. The tested toolchain on the RTX 5060 uses Visual Studio 2022 MSVC 14.44, CUDA Toolkit 12.8 (`sm_120`), Clang 22, Intel MPI 2021.7, and PETSc 3.26.1. Use a Visual Studio x64 developer PowerShell with CMake and Ninja available.

## Install the dependencies

- Install the NVIDIA driver, CUDA Toolkit 12.8, and NVTX 3 headers. Use the include directory that contains `nvtx3/nvToolsExt.h`.
- Install Intel MPI and the Intel MKL runtime. Use an x64 Release PETSc 3.26.1 build with CUDA enabled, real double scalars, and the same Intel MPI library. The PETSc prefix needs `include/petscksp.h`, `lib/libpetsc.lib`, and `lib/libpetsc.dll`.
- Prepare an x64 Release prefix with MPI-enabled p4est/libsc 2.8.7, Eigen 3.4.1 (including its CMake package files), and zlib 1.3.1. Keep its MPI ABI compatible with PETSc. The GPU PETSc prefix is supplied separately from these libraries.

## Configure and build

Clone the repository into a writable directory without spaces if you do not already have a checkout. Run the commands from the repository root. Replace the example dependency paths with your installed paths.

```powershell
git clone https://github.com/machining-fem/ifes-ml.git
Set-Location ifes-ml

$ErrorActionPreference = 'Stop'
$sdk   = 'C:/sdk/ifes-deps'
$petsc = 'C:/sdk/petsc-3.26.1-cuda'
$cuda  = 'C:/sdk/cuda-12.8'
$nvtx  = 'C:/sdk/nvtx/include'
$clang = 'C:/sdk/clang-22/bin/clang-22.exe'
$mpi   = 'C:/Program Files (x86)/Intel/oneAPI/mpi/2021.7.0'
$mkl   = 'C:/Program Files (x86)/Intel/oneAPI/mkl/latest'
$build = 'build/windows-cuda'

$env:CUDA_PATH = $cuda
$env:I_MPI_ROOT = $mpi
$env:Path = "$cuda/bin;$mpi/bin/release;$mpi/bin;$mkl/redist/intel64;$mkl/bin;$petsc/lib;$sdk/lib;$env:Path"
$env:INCLUDE = "$nvtx;$cuda/include;$cuda/include/targets/x64;$env:INCLUDE"
$env:LIB = "$cuda/lib/x64;$cuda/lib;$env:LIB"
$env:NVCC_PREPEND_FLAGS = '-Xcompiler=-Zc:preprocessor,-Zc:__cplusplus,-Zc:lambda'

New-Item -ItemType Directory -Path $build -Force | Out-Null
$compat = Join-Path (Resolve-Path $build).Path 'intel-mpi-compat'
New-Item -ItemType Directory -Path $compat -Force | Out-Null
@'
#pragma once
inline int MPIX_Query_cuda_support() noexcept { return 0; }
'@ | Set-Content -LiteralPath (Join-Path $compat 'mpi-ext.h') -Encoding ascii

cmake -S . -B $build -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF `
  -DSOFTWALL_IMPLICIT_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120 `
  "-DSOFTWALL_SDK_PREFIX=$sdk" "-DCUDAToolkit_ROOT=$cuda" `
  "-DCMAKE_CUDA_COMPILER=$cuda/bin/nvcc.exe" '-DCMAKE_CUDA_FLAGS=-DNOMINMAX' `
  "-DCMAKE_CXX_FLAGS=/Zc:__cplusplus /Zc:preprocessor /DNOMINMAX /source-charset:utf-8 /I$compat" `
  "-DPETSC_INCLUDE_DIR=$petsc/include" "-DPETSC_LIBRARY=$petsc/lib/libpetsc.lib" `
  -DMPI_C_LIB_NAMES=impi "-DMPI_impi_LIBRARY=$mpi/lib/release/impi.lib" `
  "-DMPI_C_HEADER_DIR=$mpi/include" "-DMPIEXEC_EXECUTABLE=$mpi/bin/mpiexec.exe"
if ($LASTEXITCODE) { throw 'CMake configure failed' }
cmake --build $build --target implicit_solver --parallel 6
if ($LASTEXITCODE) { throw 'Native CUDA build failed' }
```

The generated header supplies the Open MPI capability query that Intel MPI lacks. IFES-ML returns before that query in a one-process run, and the header reports that CUDA-aware MPI is unavailable if queried. This setup is for one GPU.

## Compile the element kernels with Clang

On the tested Windows toolchain, an all-nvcc build linked successfully but rejected the initial material or geometry evaluation on the larger JC03 case. Compiling the same `device_grid.cu` with Clang CUDA allowed the solver to advance. Use the following in the same PowerShell. It replaces the generated Ninja rule for this object and relinks the solver. The Git checkout stays clean.

```powershell
$src = 'solvers/implicit/src'
$obj = "$build/solvers/implicit/CMakeFiles/implicit_cuda.dir/src/execution/device_grid.cu.obj"
$clangObj = "$build/device_grid-clang.obj"
& $clang --target=x86_64-pc-windows-msvc "--cuda-path=$cuda" `
  --cuda-gpu-arch=sm_120 -ffp-contract=off -std=c++17 -fms-runtime-lib=dll `
  -fexceptions -fcxx-exceptions -O2 -DNDEBUG -DNOMINMAX `
  -Xarch_device -Wno-ignored-attributes "-I$src" "-I$src/linalg" `
  "-I$petsc/include" "-I$sdk/include" "-I$sdk/include/eigen3" `
  "-I$mpi/include" "-I$cuda/include" "-I$cuda/include/targets/x64" "-I$nvtx" `
  -c "$src/execution/device_grid.cu" -o $clangObj
if ($LASTEXITCODE) { throw 'Clang CUDA compilation failed' }

$graphPath = (Resolve-Path "$build/build.ninja").Path
$graph = [IO.File]::ReadAllText($graphPath)
$pattern = '(?m)^build (\S*device_grid\.cu\.obj): \S*CUDA\S*[^\r\n]*(?:\r?\n  [^\r\n]*)*'
if ([regex]::Matches($graph, $pattern).Count -ne 1) {
    throw 'Expected one generated Ninja rule for device_grid.cu'
}
$rewired = [regex]::Replace($graph, $pattern, 'build $1: phony device_grid-clang.obj')
[IO.File]::WriteAllText($graphPath, $rewired, [Text.UTF8Encoding]::new($false))
Copy-Item -LiteralPath $clangObj -Destination $obj -Force
foreach ($name in 'implicit_cuda.lib', 'implicit_solver.exe') {
    Move-Item -LiteralPath "$build/solvers/implicit/$name" `
        -Destination "$build/solvers/implicit/$name.nvcc-baseline"
}
cmake --build $build --target implicit_solver --parallel 6
if ($LASTEXITCODE) { throw 'Clang object relink failed' }
```

Use a fresh build directory when changing the source, toolchain, or SDK. CMake can regenerate the Ninja rules during reconfiguration.

## Run a case

In the same PowerShell, use Intel MPI with a single process. Choose the CUDA-visible device and a fresh output directory.

```powershell
$env:CUDA_VISIBLE_DEVICES = '0'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:I_MPI_FABRICS = 'shm'
& "$mpi/bin/mpiexec.exe" -n 1 "$build/solvers/implicit/implicit_solver.exe" `
  -r19_cuda -use_gpu_aware_mpi 0 -matptap_backend_cpu true -matptap_via rap `
  -matmatmult_backend_cpu true -mechanical_pc_gamg_agg_nsmooths 1 `
  -options_file examples/moving-load/petsc.options `
  -case examples/moving-load/parameters.prm -output runs/moving-load-windows-cuda
```

For your own case, change `-case` and use its PETSc options. `ACCEPT step=...` marks a completed increment. `END_CUT` reports the last physical time reached. Check that time against the requested endpoint to verify a full run.
