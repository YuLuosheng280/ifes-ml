# Moving-load example

The example uses a 1 mm × 1 mm × 0.5 mm block with a uniform 16 × 16 × 8 grid of fully integrated Hex8 elements. The 289 nodes at the bottom are fixed in all three displacement components and held at 20 °C. An analytic traction and heat flux move in the positive y direction on the top face. The load travels 0.1 mm during the run, or 1.6 surface element widths. The run uses JC03 and starts at 20 °C with zero displacement. The nominal increment is 1 µs and the final time is 8 µs.

- [parameters.prm](parameters.prm) specifies the material model, moving load, increment controls and output times. The solver accepts either this file or its directory through `-case`.
- [block.mesh](block.mesh) contains the three coordinate axes. Each axis begins with the number of coordinates. The next entry is the number of octree parents to refine (zero here). The final section gives the number and coordinates of the constrained nodes.
- [petsc.options](petsc.options) sets the thermal linear solver tolerances for the example. Pass it with `-options_file` so that the thermal solution satisfies the increment driver's explicit residual check.

Run this case from the repository root using the [GPU command](../../README.md#build-and-run-on-nvidia-gpus) or the [CPU command](../../docs/build-options.md#multicore-cpu). To define a new case, copy the case directory and edit the mesh, boundary loads, and time controls in `parameters.prm`.

Look for `MESH cells=2048 independent=2601 fixed=289 top=256` and `END_CUT steps=8 attempts=8 time=8e-06`. The expected final peak temperature is about 20.86446 °C, and the mean top-surface temperature is about 20.13004 °C. The material response remains elastic (`PEEQ=0`). The solver writes a checkpoint at 4 µs and again at the end.

| File in the run directory | Content |
| --- | --- |
| `run-options.txt` | Case ID, material model, MPI rank count and PETSc options |
| `curve-4.csv`, `curve-8.csv` | Time in seconds and mean top-surface temperature in °C |
| `mesh/`, `mesh-reference.txt` | Binary mesh parts and mesh reference |
| `field-8/` | Final temperature and displacement at owned nodes, then Cauchy stress and equivalent plastic strain at integration points, in per-rank binary files |
| `step-4/`, `step-8/` | Accepted-state checkpoints |

To restart at 4 µs, keep the original run directory and use the same case and parallel configuration. Add `-restart` with the path to the saved `step-4` directory, and choose a new output directory. For a run saved by the GPU command in the main README:

```bash
python3 tools/launch.py cuda 1 ./build/cuda/solvers/implicit/implicit_solver \
  -options_file examples/moving-load/petsc.options \
  -case examples/moving-load/parameters.prm \
  -restart runs/moving-load-cuda/step-4 -output runs/moving-load-cuda-restart
```
