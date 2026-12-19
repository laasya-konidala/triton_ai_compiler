import argparse
import logging
from contextlib import contextmanager
from pathlib import Path

from ptx_gym.helpers.environment import (
    get_assembly_kind,
    get_assembly_name,
    is_gpu_available,
)
from ptx_gym.helpers.triton import dump_kernel_assembly
from ptx_gym.kernels import kernel_list
from ptx_gym.kernels.base import TritonPTXKernel
from triton.runtime.errors import OutOfResources

from utils.clean_ptx import clean_amdgcn, clean_ptx

LOGGER = logging.getLogger(__name__)

ASSEMBLY_STAGE_EXTENSIONS = {
    "ttir": ".ttir",
    "ttgir": ".ttgir",
    "llir": ".ll",
    "ptx": ".ptx",
    "amdgcn": ".amdgcn",
}


@contextmanager
def disable_kernel_autotuning():
    original_init_compiled_kernels = TritonPTXKernel.init_compiled_kernels

    def init_compiled_kernels_without_autotuning(self, *, ptx, autotune=True):
        return original_init_compiled_kernels(self, ptx=ptx, autotune=False)

    TritonPTXKernel.init_compiled_kernels = init_compiled_kernels_without_autotuning
    try:
        yield
    finally:
        TritonPTXKernel.init_compiled_kernels = original_init_compiled_kernels


def dump_and_save_ptx_kernel(
    kernel,
    output_dir,
    clean=False,
    kernel_subdir=None,
    stages=ASSEMBLY_STAGE_EXTENSIONS,
):
    kernel_name = kernel.__class__.__name__
    assembly = dump_kernel_assembly(kernel)
    assembly_stage = get_assembly_kind()
    ptx = assembly.get(assembly_stage)

    if not ptx:
        raise RuntimeError(
            f"Triton did not produce {get_assembly_name()} for {kernel_name}"
        )

    if clean:
        ptx = (clean_amdgcn if assembly_stage == "amdgcn" else clean_ptx)(ptx)

    output_paths = {}
    for stage, extension in stages.items():
        source = ptx if stage == assembly_stage else assembly.get(stage)
        if source is None:
            continue

        stage_dir = output_dir / stage
        if kernel_subdir is not None:
            stage_dir /= kernel_subdir
        stage_dir.mkdir(parents=True, exist_ok=True)
        output_path = stage_dir / f"{kernel_name}{extension}"
        output_path.write_text(source)
        output_paths[stage] = output_path

    return output_paths


def main(output_dir, clean=False, ptx_only=False):
    if not is_gpu_available():
        raise RuntimeError("A CUDA or HIP GPU is required to dump Triton assembly.")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    failed_kernels = []
    assembly_stage = get_assembly_kind()
    assembly_name = get_assembly_name()
    stages = (
        {assembly_stage: ASSEMBLY_STAGE_EXTENSIONS[assembly_stage]}
        if ptx_only
        else ASSEMBLY_STAGE_EXTENSIONS
    )

    with disable_kernel_autotuning():
        for op in kernel_list:
            kernel = op()
            kernel_name = kernel.__class__.__name__

            print(f"Compiling {kernel_name}")

            try:
                output_paths = dump_and_save_ptx_kernel(
                    kernel,
                    output_dir,
                    clean,
                    stages=stages,
                )
                print(f"Dumped {assembly_name} to {output_paths[assembly_stage]}")
            except (OutOfResources, RuntimeError, ValueError) as exc:
                LOGGER.error(
                    "Failed to dump %s for %s: %s", assembly_name, kernel_name, exc
                )
                failed_kernels.append(kernel_name)

    if failed_kernels:
        LOGGER.error("Failed kernels: %s", ", ".join(failed_kernels))
    else:
        print(f"\nAll {assembly_name} files generated successfully")


if __name__ == "__main__":
    assembly_name = get_assembly_name()
    parser = argparse.ArgumentParser(
        description=(
            f"Compile Triton operators and dump their generated {assembly_name}."
        )
    )
    parser.add_argument(
        "-o",
        "--output-dir",
        default="triton_generated_ptx",
        help=f"Directory where generated {assembly_name} files will be saved.",
    )
    parser.add_argument(
        "--clean",
        action="store_true",
        help=(f"Remove comments and debug information from {assembly_name}."),
    )
    parser.add_argument(
        "--ptx-only",
        action="store_true",
        help=f"Write {assembly_name} only, without intermediate representations.",
    )

    args = parser.parse_args()
    main(args.output_dir, args.clean, args.ptx_only)
