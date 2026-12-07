"""Single-node R19 launcher. Usage: python launch.py {cpu,cuda} RANKS program [arguments]."""
import ctypes as ct
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def devices(ranks):
    rt = ct.CDLL("libcudart.so.12")
    rt.cudaGetErrorString.restype = ct.c_char_p

    def call(name, *args):
        code = getattr(rt, name)(*args)
        if code:
            raise SystemExit(f"{name}: {rt.cudaGetErrorString(code).decode()}")

    count = ct.c_int()
    call("cudaGetDeviceCount", ct.byref(count))
    if ranks > count.value:
        raise SystemExit(f"R19 requested {ranks} GPUs, CUDA allocation exposes {count.value}")
    ids = []
    for i in range(ranks):
        bus = ct.create_string_buffer(32)
        call("cudaDeviceGetPCIBusId", bus, len(bus), i)
        gpu = subprocess.check_output(["nvidia-smi", "-i", bus.value.decode(),
                                       "--query-gpu=uuid", "--format=csv,noheader"], text=True)
        ids.append(gpu.strip())
        for j in range(ranks):
            if i == j:
                continue
            peer = ct.c_int()
            call("cudaDeviceCanAccessPeer", ct.byref(peer), i, j)
            if not peer.value:
                raise SystemExit(f"R19 CUDA P2P unavailable in direction {i}->{j}")
    return ids


def run():
    mode, *args = sys.argv[1:]
    if mode == "--bind":
        rank = int(os.environ["OMPI_COMM_WORLD_LOCAL_RANK"])
        os.environ["CUDA_VISIBLE_DEVICES"] = os.environ["R19_GPU_UUIDS"].split(",")[rank]
        if int(os.environ["OMPI_COMM_WORLD_SIZE"]) > 1:
            os.environ["UCX_LOG_FILE"] = str(Path(os.environ["R19_UCX_DIR"]) / f"ucx-{rank}.log")
        os.execvp(args[0], args)
    ranks = int(args.pop(0))
    if mode not in ("cpu", "cuda") or ranks < 1 or not args:
        raise SystemExit(__doc__)
    mpi = ["mpiexec", "--host", f"localhost:{ranks}", "--bind-to", "none", "-np", str(ranks)]
    if mode == "cpu":
        os.execvp("mpiexec", ["mpiexec", "-n", str(ranks)] + args)
    # PETSc reads environment options before the application's command line.
    ptap_options = ["-matptap_backend_cpu true"]
    ptap_options.append("-matptap_via rap" if ranks == 1 else "-matptap_via nonscalable")
    if ranks > 1:
        # MPIAIJ creates two separate sequential AB products for its local and off-rank coarse rows.
        ptap_options.extend(["-inner_C_loc_mat_product_algorithm_backend_cpu true",
                             "-inner_C_oth_mat_product_algorithm_backend_cpu true"])
    os.environ["PETSC_OPTIONS"] = " ".join([*ptap_options, os.environ.get("PETSC_OPTIONS", "")]).rstrip()
    os.environ["R19_GPU_UUIDS"] = ",".join(devices(ranks))
    command = mpi + [sys.executable, str(Path(__file__).resolve()), "--bind"] + args + ["-r19_cuda"]
    if ranks == 1:
        os.execvp(mpi[0], command + ["-use_gpu_aware_mpi", "0"])
    os.environ.update(OMPI_MCA_pml="ucx", OMPI_MCA_opal_cuda_support="true",
                      UCX_PROTO_ENABLE="y", UCX_PROTO_INFO="y", UCX_LOG_LEVEL="info")
    with tempfile.TemporaryDirectory(prefix="r19-ucx-") as tmp:
        path = Path(os.environ.get("R19_OUT", tmp)).resolve()
        path.mkdir(parents=True, exist_ok=True)
        os.environ["R19_UCX_DIR"] = str(path)
        for rank in range(ranks):
            (path / f"ucx-{rank}.log").write_text("")
        rc = subprocess.run(command + ["-use_gpu_aware_mpi", "1"]).returncode
        if rc and str(path) == tmp:
            for log in path.glob("ucx-*.log"):
                print(log.read_text()[-2500:], file=sys.stderr)
        return rc


if __name__ == "__main__":
    sys.exit(run())
