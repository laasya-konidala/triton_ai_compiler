import re

from ptx_gym.helpers.amdgcn import parse_amdgcn_kernel_names

from .clean_ptx import clean_amdgcn
from .response_format import PtxKernel

BODY_MARKER = "; <AMDGCN_BODY>"
_RODATA = re.compile(r'^[ \t]*\.section\s+"?\.rodata\b', re.MULTILINE)
_PRELOAD_ENTRY = re.compile(
    r"^[ \t]*\.p2align[ \t]+8\b[^\n]*\n[ \t]*[\w.$]+:[ \t]*$", re.MULTILINE
)
_REGISTER = re.compile(r"\b([sva])(?:\[\d+:(\d+)\]|(\d+)\b)")


def descriptor_value(assembly, directive):
    match = re.search(rf"^\s*\.amdhsa_{directive}\s+(\d+)", assembly, re.MULTILINE)
    return int(match.group(1)) if match else 0


def amdgcn_template(assembly, kernel_name, num_threads):
    source = clean_amdgcn(assembly)
    if parse_amdgcn_kernel_names(source) != (kernel_name,):
        raise ValueError(f"Expected a single AMDGCN descriptor for {kernel_name}.")
    entry = re.search(rf"^{re.escape(kernel_name)}:[ \t]*$", source, re.MULTILINE)
    end = _RODATA.search(source, entry.end()) if entry else None
    if end is None or end.start() > source.index(".amdhsa_kernel"):
        raise ValueError(f"Cannot locate the AMDGCN body for {kernel_name}.")
    start = entry.end()
    if descriptor_value(source, "user_sgpr_kernarg_preload_length"):
        # Keep the compatibility path and its branch destination on preload GPUs.
        preload = _PRELOAD_ENTRY.search(source, start, end.start())
        if not preload:
            raise ValueError(f"Missing kernarg preload entry for {kernel_name}.")
        start = preload.end()
    return PtxKernel(
        ptx=f"{source[:start]}\n{BODY_MARKER}\n{source[end.start() :]}",
        num_threads_x=num_threads,
    )


def fill_amdgcn_template(template, candidate):
    if template.ptx.count(BODY_MARKER) != 1:
        raise ValueError("Expected exactly one AMDGCN body marker.")
    if (candidate.num_threads_x, candidate.num_threads_y, candidate.num_threads_z) != (
        template.num_threads_x,
        1,
        1,
    ):
        raise ValueError(f"Use launch dimensions ({template.num_threads_x}, 1, 1).")

    body = candidate.ptx.strip()
    instructions = re.sub(r";[^\n]*", "", body)
    if BODY_MARKER in body or re.search(
        r"^[ \t]*(?:[\w.$]+:[ \t]*)*\.(?![\w.$]+:)|`|/\*", instructions, re.MULTILINE
    ):
        raise ValueError("Supply AMDGCN instructions and labels only, no directives.")
    if not re.search(r"^\s*s_endpgm\b", instructions, re.MULTILINE):
        raise ValueError("Missing s_endpgm in the AMDGCN body.")
    limits = {
        "s": descriptor_value(template.ptx, "next_free_sgpr"),
        "v": descriptor_value(template.ptx, "next_free_vgpr"),
    }
    agprs = re.search(r"\.agpr_count:\s*(\d+)", template.ptx)
    limits["a"] = int(agprs.group(1)) if agprs else 0
    for register in _REGISTER.finditer(instructions):
        kind, last, single = register.groups()
        if int(single or last) >= limits[kind]:
            raise ValueError(f"The template allocates {limits[kind]} {kind} registers.")
    return candidate.model_copy(update={"ptx": template.ptx.replace(BODY_MARKER, body)})
