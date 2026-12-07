# IFES-ML

IFES-ML (Implicit Finite Element Solver for Machining Loads) simulates the three-dimensional response of a workpiece to equivalent thermomechanical loads in machining. This version is identified as R19. It runs on one or more NVIDIA GPUs on a single node and on multicore CPUs. The CPU backend partitions the mesh across MPI processes and uses OpenMP for material updates. The solver uses fully integrated eight-node hexahedra (Hex8), implicit heat conduction, and finite-deformation elastoplasticity on a fixed mesh. The cutting driver supports moving traction, heat flux, and prescribed temperature.

## Build and run

### Build and run on NVIDIA GPUs

For one NVIDIA GPU on native Windows, see the [Windows CUDA build and run guide](docs/windows-cuda.md). The commands below are for Linux.

On Linux, install a C++17 compiler, CMake 3.20 or later, Python 3, curl, BLAS/LAPACK, an NVIDIA driver, the CUDA 12 toolkit, and CUDA-aware Open MPI. For multiple GPUs on one node, also install UCX with CUDA support and use GPUs that support peer access. The installer below builds PETSc 3.26.1 with CUDA, p4est/libsc 2.8.7, Eigen 3.4.1, and zlib 1.3.1.

From the repository root, run the following. Set `CMAKE_CUDA_ARCHITECTURES` for your GPU. The example shows `75` for an NVIDIA T4.

```bash
bash libs/install-linux.sh cuda
cmake -S . -B build/cuda -DCMAKE_BUILD_TYPE=Release \
  -DSOFTWALL_IMPLICIT_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75 \
  -DBUILD_TESTING=OFF
cmake --build build/cuda --parallel 4
export LD_LIBRARY_PATH="$PWD/libs/linux-$(uname -m)-cuda/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python3 tools/launch.py cuda 1 ./build/cuda/solvers/implicit/implicit_solver \
  -options_file examples/moving-load/petsc.options \
  -case examples/moving-load/parameters.prm -output runs/moving-load-cuda
```

### Build and run on multicore CPUs

Use the [multicore CPU instructions](docs/build-options.md#multicore-cpu) to install dependencies, build R19 on Linux or Windows, and set the number of MPI processes and OpenMP threads for your job.

## Run a case

Pass `-case` the path to `parameters.prm` or its containing directory. The file specifies the mesh, material model, loads, and time controls. Keep relative input paths relative to the parameter file. Set `-output` to a new run directory for each launch. Pass a PETSc options file with `-options_file` to set the linear solver tolerances and other PETSc options for the case.

Use the [moving-load example](examples/moving-load/README.md) to see the input files, output fields, and restart command. See [build and launch options](docs/build-options.md) for multi-GPU setup and multicore CPU use on Linux and Windows.

## Find the implementation

| Location under `solvers/implicit/src/` | Responsibility |
| --- | --- |
| [main.cpp](solvers/implicit/src/main.cpp), [app/](solvers/implicit/src/app/) | Program entry, case parameters, time controls and surface loading |
| [driver/](solvers/implicit/src/driver/) | Coupled nonlinear iterations, increment acceptance and material-state updates |
| [mesh/](solvers/implicit/src/mesh/), [fem/](solvers/implicit/src/fem/) | p8est mesh and node ownership, Hex8 integration, heat and mechanical operators |
| [physics/](solvers/implicit/src/physics/) | Johnson–Cook (JC03), legacy Armstrong–Frederick model, and thermal properties |
| [linalg/](solvers/implicit/src/linalg/) | PETSc assembly and solves, constraints, and CUDA multigrid support |
| [execution/](solvers/implicit/src/execution/) | CPU/OpenMP material batches and CUDA kernels |
| [io/](solvers/implicit/src/io/) | Output fields, distributed mesh files, and restart checkpoints |

The [solver overview](docs/solver.md) follows a time increment through the code.

## License

IFES-ML is released under the [MIT License](LICENSE).
