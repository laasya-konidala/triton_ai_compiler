import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import revolta

KERNELS = Path(__file__).resolve().parent / "compiler_results" / "gfx950"


def verify(kernel):
    folder = KERNELS / kernel
    config = json.loads((folder / "kernel.launch.json").read_bytes())
    spec = folder / config.pop("spec")
    dims = config.pop("dims")

    with TemporaryDirectory() as directory:
        # Revolta selects the AMD frontend by the .s suffix.
        assembly = Path(directory) / "kernel.s"
        copyfile(folder / "kernel.amdgcn.isa", assembly)
        return revolta.verify_kernel(
            assembly, spec=str(spec), config=config, dims=dims, log_level="warn"
        )


if __name__ == "__main__":
    print(verify("ReLUFloat16Kernel"))
