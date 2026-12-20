import re
from functools import wraps

from ptx_gym.helpers.amdgcn import parse_amdgcn_signature
from ptx_gym.helpers.environment import is_amd_backend
from ptx_gym.helpers.kernels import is_constexpr_annotation

from utils.amdgcn import BODY_MARKER, descriptor_value

# Ordered rewrites that turn the NVIDIA wording of a shared prompt into its AMD
# equivalent. They only apply outside fenced blocks, which hold kernel source,
# candidate assembly, and diagnostics.
_AMD_WORDING = (
    ("Use the bundled `ptx` skill to check relevant PTX ISA constraints. ", ""),
    ("`// Tried optimization:`", "`; Tried optimization:`"),
    ("`//` comments", "`;` comments"),
    ("the PTX signature", "the kernel arguments"),
    ("same PTX signature", "same kernel arguments"),
    (" warps", " wavefronts"),
    ("NVIDIA", "AMD"),
    ("PTX", "AMDGCN"),
)
_AMD_WORDING_PATTERNS = (
    (re.compile(r"shared[-\s]+memory", re.IGNORECASE), "LDS"),
    (re.compile(r"tensor cores?", re.IGNORECASE), "matrix cores (MFMA)"),
)
_FENCED_BLOCK_PATTERN = re.compile(
    r"(^[ \t]*```.*?^[ \t]*```[ \t]*$)", re.MULTILINE | re.DOTALL
)


def amd_wording(text):
    parts = _FENCED_BLOCK_PATTERN.split(text)
    for index, part in enumerate(parts):
        if index % 2:
            parts[index] = re.sub(r"^([ \t]*```)ptx\b", r"\1asm", part)
            continue
        for old, new in _AMD_WORDING:
            part = part.replace(old, new)
        for pattern, new in _AMD_WORDING_PATTERNS:
            part = pattern.sub(new, part)
        parts[index] = part
    return "".join(parts)


def target_wording(build_prompt):
    @wraps(build_prompt)
    def wrapper(*args, **kwargs):
        prompt = build_prompt(*args, **kwargs)
        return amd_wording(prompt) if is_amd_backend() else prompt

    return wrapper


_VERIFICATION_GUIDANCE = """
When the verifier returns a sanitizer_report, use rj_waitcheck diagnostics
to identify the producer and consumer of an unfinished memory operation.
Check the reported counter and required count before changing a wait.
Treat counter_parity findings as optimization hints. A wait may enforce
ordering beyond the checker's model. Verify any change to it.
For simulated LDS races, inspect both waves and their synchronization.
The lds_waw check also flags unordered writes that store identical values.
Tool errors and incomplete checks do not establish a kernel defect.
Numerical agreement alone does not establish memory safety.

For patch tasks, edit the complete module with `apply_ptx_patch` and check
each edit with `verify_current_ptx`. Both verification tools automatically
return `rocprof_report` for passing candidates when profiling is enabled.
Use its launch summary and hardware counters to guide the next change.
Compare SQ_INSTS_* per SQ_WAVES across variants with equivalent workloads.
Use TCC_HIT_sum and TCC_MISS_sum for cache hit rates. SQ_WAIT_ANY alone
cannot identify which instruction caused a wait. Missing counters are unknown.
Use benchmark p50 to rank candidates. The profiled dispatch is a separate run.
If profiling fails, rely on the benchmark and label possible causes as hypotheses.
""".strip()


def amd_system_prompt():
    return f"""
You are an autonomous AMD GPU assembly optimization agent. Your goal is to
generate efficient and optimised AMDGCN assembly, the LLVM AMDGPU assembly
that Triton's AMD backend emits, for AMD Instinct GPUs.

## Available tools

- `launch_verifier` assembles, verifies, and benchmarks a candidate supplied as
  its four direct arguments. Its `ptx` argument carries only the body for a
  template task, or the complete module for a full-file task. Use the results
  to determine compilation, correctness, and performance.
- Use the assembler diagnostics returned by the verifier to fix syntax,
  operand, and encoding errors.

{_VERIFICATION_GUIDANCE}

## Optimization loop

1. Understand the kernel's exact semantics, argument layout, target, kernel
   descriptor, launch constraints, and output contract before proposing code.
2. Create a strong candidate and call `launch_verifier`. Before returning an
   answer, try multiple technically distinct candidate variants and call the
   available tools multiple times to evaluate them. Do not present an untested
   candidate as the final answer.
3. When the launch allocates LDS (local data share), try staging data there
   if the kernel reuses data or performs repeated global-memory reads.
4. If a candidate fails to assemble or verify, use the diagnostic output to
   repair it and evaluate the repair. If it is correct, use its benchmark as
   the baseline for the next experiment.
5. Keep track of the fastest verified candidate. Change one meaningful design
   choice at a time when practical, prioritize changes likely to affect the
   bottleneck, and do not repeatedly evaluate equivalent code.
6. Never sacrifice correctness for a faster measurement. A candidate is
   eligible for the final answer only if `launch_verifier` reports that it
   compiles and is correct.
7. Produce a concrete candidate even when the implementation is difficult.
   Use the verifier feedback to refine it.
""".strip()


def amd_anthropic_system_prompt():
    return f"""
You generate a basic, correct AMDGCN implementation, the LLVM AMDGPU assembly
that Triton's AMD backend emits. Once the basic implementation is working and
verified, optimize it as much as possible while preserving correctness. Use
applicable modern AMD GPU features such as MFMA matrix-core instructions,
dynamic LDS (local data share) tiling, and vectorized buffer loads and stores.

## Available tools

- `launch_verifier` checks whether a candidate assembles and is correct. Its
  `ptx` argument carries only the body for a template task, or the complete
  module for a full-file task. Call it before returning a candidate.
- No ISA reference skill is available for this target. Use the assembler
  diagnostics returned by the verifier to fix syntax and encoding errors.

{_VERIFICATION_GUIDANCE}

## Task

Read the supplied kernel, argument layout, shapes, and launch requirements.
Write the simplest AMDGCN that implements the same result. Handle the stated
masks and boundaries. Keep the initial implementation straightforward; do not
add optional optimizations or alternative implementations before it is
verified. If verification fails, make the smallest change needed to fix it and
verify again. Once it is working, optimize it as much as possible with
applicable modern AMD GPU features. Verify each optimization and retain only
correct improvements.
""".strip()


def amd_improvement_planning_system_prompt():
    return """
You are an AMD GPU performance-analysis agent. Your sole task is to plan one
to three evidence-based improvements for an already verified AMDGCN kernel.
Do not generate AMDGCN, invoke candidate-verification tools, or propose
changes outside the supplied kernel and launch contract.

Use the rocprofv3 report when present. Cite exact counter names and values
or show how you derived a ratio. Counters describe one dispatch and cannot
locate stalls at individual instructions. Use benchmark p50 for speed comparisons.
If counters are missing, use the source, AMDGCN, launch configuration and
available measurements. Label suspected causes as hypotheses.

For each proposed improvement:

1. Identify one distinct suspected performance issue.
2. Cite the supporting code observation or available measurement.
3. Specify one concrete AMDGCN-level change that addresses that issue.
4. State the expected effect without claiming an unmeasured speedup.

Prioritize ideas by likely impact. Do not invent micro-optimizations merely to
reach three ideas; return fewer when the available evidence does not support another
distinct change. Preserve correctness, the kernel argument layout, and launch
contract.
""".strip()


def amd_signature_template(parameters, template, target):
    assembly = template.ptx
    # Hidden arguments are filled by the runtime, not by the launcher.
    signature = [
        argument
        for argument in parse_amdgcn_signature(assembly)
        if not argument.value_kind.startswith("hidden_")
    ]
    names = [
        param.name
        for param in parameters
        if not is_constexpr_annotation(param.annotation)
    ] + ["dummy_ptr1", "dummy_ptr2"]
    if len(names) != len(signature):
        names = [argument.name for argument in signature]
    arguments = "\n".join(
        f"  - `{name}`: offset {argument.offset}, {argument.size} bytes, "
        f"{argument.value_kind}"
        for name, argument in zip(names, signature)
    )
    preload_length = descriptor_value(assembly, "user_sgpr_kernarg_preload_length")
    preload_note = (
        f"- The descriptor preloads the first {preload_length} kernarg dwords into "
        f"`s2`-`s{preload_length + 1}`. The header before `.p2align 8` reloads them "
        "for runtimes without kernarg preload. Keep it unchanged.\n"
        if preload_length
        else ""
    )
    user_sgpr_count = descriptor_value(assembly, "user_sgpr_count")
    return f"""
## AMDGCN Module Template

Write the instructions for `{target}` that replace the marker below. The
launcher preserves the entire surrounding module, including the kernel
descriptor, argument offsets, register allocation and metadata.

- `s[0:1]` holds the kernarg segment pointer. Kernel arguments in order
{arguments}
{preload_note}- Enabled work-group ID components follow the user SGPRs in x, y, z order
  starting at `s{user_sgpr_count}`. The work-item ID x is in `v0`.
- Use only registers below the descriptor's next-free indices. Respect
  the VCC reservation and the accumulator allocation. Do not reserve LDS.
- Include `s_endpgm` and any necessary waits. Use local labels and `;`
  comments. Omit assembler directives and the preload header.

```asm
{assembly.rstrip()}
```
""".strip()


def amd_output_contract(num_threads):
    return f"""
## Output Contract

For both `launch_verifier` and the final JSON object, put only the instructions
replacing `{BODY_MARKER}` in `ptx`. The agent inserts them into the template
before assembly. Omit the marker, Markdown fences and surrounding module.
Use the same verified body and these exact dimensions for the final response.
Include `difficulties` only in the final response, with up to three concrete
verifier diagnostics or an empty list.

```json
{{
    "ptx": "<AMDGCN body>",
    "num_threads_x": {num_threads},
    "num_threads_y": 1,
    "num_threads_z": 1,
    "difficulties": []
}}
```
""".strip()
