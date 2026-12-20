import json
import re
from pathlib import Path

from anthropic import transform_schema
from ptx_gym.helpers.environment import (
    get_assembly_kind,
    get_assembly_name,
    is_amd_backend,
)
from ptx_gym.helpers.triton import dump_kernel_ptx

from prompts import build_prompt_sections_for_operator
from prompts.initial import build_amd_prompt_sections
from ptx_gym import (
    get_ptx_system_config,
    parse_ptx_signature,
    resolve_kernel,
)
from utils.assembly import ASSEMBLY_STAGE_EXTENSIONS
from utils.response_format import PtxKernel

TRITON_GENERATED_PTX_DIRECTORY = (
    Path(__file__).resolve().parent.parent / "triton_generated_ptx"
)

_REQNTID_PATTERN = re.compile(
    r"^\s*\.reqntid\s+(\d+)(?:\s*,\s*(\d+))?(?:\s*,\s*(\d+))?\s*$",
    re.MULTILINE,
)
_MAX_FLAT_WORKGROUP_SIZE_PATTERN = re.compile(
    r"^\s*\.max_flat_workgroup_size:\s*(\d+)", re.MULTILINE
)


def build_openai_tools(skill_ids=None):
    assembly_name = get_assembly_name()
    profiler = (
        " On success, includes rocprof_report when profiling is enabled."
        if is_amd_backend()
        else ""
    )
    tools = [
        {
            "type": "function",
            "name": "launch_verifier",
            "description": (
                f"Compile, verify, and benchmark a {assembly_name} candidate. Use this "
                f"before returning any candidate.{profiler}"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "ptx": {"type": "string", "minLength": 1},
                    "num_threads_x": {"type": "integer", "minimum": 1},
                    "num_threads_y": {"type": "integer", "minimum": 1},
                    "num_threads_z": {"type": "integer", "minimum": 1},
                },
                "required": [
                    "ptx",
                    "num_threads_x",
                    "num_threads_y",
                    "num_threads_z",
                ],
                "additionalProperties": False,
            },
            "strict": True,
        },
        {
            "type": "function",
            "name": "apply_ptx_patch",
            "description": (
                f"Apply a unified diff to the current candidate {assembly_name} file. "
                "Use this to make every source-code change; do not return "
                f"complete {assembly_name} in the final response."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "patch": {"type": "string", "minLength": 1},
                    "num_threads_x": {"type": "integer", "minimum": 1},
                    "num_threads_y": {"type": "integer", "minimum": 1},
                    "num_threads_z": {"type": "integer", "minimum": 1},
                },
                "required": [
                    "patch",
                    "num_threads_x",
                    "num_threads_y",
                    "num_threads_z",
                ],
                "additionalProperties": False,
            },
            "strict": True,
        },
        {
            "type": "function",
            "name": "verify_current_ptx",
            "description": (
                f"Compile, verify, and benchmark the current {assembly_name} file after "
                f"applying a patch.{profiler}"
            ),
            "parameters": {
                "type": "object",
                "properties": {},
                "additionalProperties": False,
            },
            "strict": True,
        },
    ]
    if skill_ids:
        if isinstance(skill_ids, str):
            skill_ids = [skill_ids]
        tools.append(
            {
                "type": "shell",
                "environment": {
                    "type": "container_auto",
                    "skills": [
                        {
                            "type": "skill_reference",
                            "skill_id": skill_id,
                            "version": "latest",
                        }
                        for skill_id in skill_ids
                    ],
                },
            }
        )
    return tools


def build_anthropic_tools():
    return [
        {
            "name": tool["name"],
            "description": tool["description"],
            "input_schema": transform_schema(tool["parameters"]),
            "strict": True,
        }
        for tool in build_openai_tools()
        if tool["type"] == "function"
    ]


def build_openrouter_tools(*, enable_ptx_skill=True, enable_ncu_skill=True):
    """Build OpenRouter's Chat Completions function-tool schema."""
    tools = [
        {
            "type": "function",
            "function": {key: value for key, value in tool.items() if key != "type"},
        }
        for tool in build_openai_tools()
        if tool["type"] == "function"
    ]
    skill_names = []
    if enable_ptx_skill:
        skill_names.append("ptx")
    if enable_ncu_skill:
        skill_names.append("ncu")
    if skill_names:
        tools.extend(
            [
                {
                    "type": "function",
                    "function": {
                        "name": "list_skill_files",
                        "description": (
                            "List the bundled local reference files for the requested "
                            "skill. Use it to find PTX ISA or Nsight Compute guidance."
                        ),
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "skill": {
                                    "type": "string",
                                    "enum": skill_names,
                                },
                                "path_prefix": {"type": "string"},
                            },
                            "required": ["skill"],
                            "additionalProperties": False,
                        },
                    },
                },
                {
                    "type": "function",
                    "function": {
                        "name": "read_skill_file",
                        "description": (
                            "Read one bundled local PTX ISA or Nsight Compute "
                            "reference file returned by list_skill_files."
                        ),
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "skill": {
                                    "type": "string",
                                    "enum": skill_names,
                                },
                                "path": {"type": "string", "minLength": 1},
                            },
                            "required": ["skill", "path"],
                            "additionalProperties": False,
                        },
                    },
                },
            ]
        )
    return tools


def build_prompt_sections(
    kernel_name, kernel=None, *, provider="openai", assembly=None
):
    kernel = resolve_kernel(kernel_name)() if kernel is None else kernel
    version, target, address_size = get_ptx_system_config()
    if assembly is None:
        assembly = dump_kernel_ptx(kernel)
    if is_amd_backend():
        return build_amd_prompt_sections(kernel, assembly, target=target)
    signature = parse_ptx_signature(assembly)
    return build_prompt_sections_for_operator(
        kernel,
        version=version,
        target=target,
        address_size=address_size,
        ptx_signature=signature,
        provider=provider,
    )


def load_start_json(start_json):
    candidate, _ = load_start_json_with_autotune(start_json)
    return candidate


def load_start_json_with_autotune(start_json):
    if start_json is None:
        return None, None
    value = str(start_json)
    serialized_candidate = (
        value
        if value.lstrip().startswith("{")
        else Path(value).read_text(encoding="utf-8")
    )
    loaded_data = json.loads(serialized_candidate)
    if not isinstance(loaded_data, dict):
        raise TypeError("Starting candidate JSON must contain an object.")
    candidate_data = loaded_data.get(
        "payload",
        loaded_data.get(
            "candidate",
            loaded_data.get("resulting_payload", loaded_data),
        ),
    )
    if not isinstance(candidate_data, dict):
        raise TypeError("Starting candidate payload must contain an object.")
    autotune_metrics = loaded_data.get("autotune_metrics")
    if autotune_metrics is None:
        autotune_metrics = candidate_data.get("autotune_metrics")
    candidate_data = {
        key: value
        for key, value in candidate_data.items()
        if key in PtxKernel.model_fields
    }
    if autotune_metrics is not None and not isinstance(autotune_metrics, dict):
        raise ValueError("autotune_metrics must contain an object.")
    return PtxKernel.model_validate(candidate_data), autotune_metrics


def load_triton_generated_ptx(kernel_name):
    stage = get_assembly_kind()
    root = TRITON_GENERATED_PTX_DIRECTORY
    extensions = (ASSEMBLY_STAGE_EXTENSIONS[stage],)
    if stage == "amdgcn":
        extensions += (".amdgcn",)
    paths = (
        directory / f"{kernel_name}{extension}"
        for extension in extensions
        for directory in (root / stage, root)
    )
    ptx_path = next((path for path in paths if path.is_file()), None)
    if ptx_path is None:
        raise FileNotFoundError(
            f"No generated {get_assembly_name()} found for {kernel_name!r} in {root}."
        )
    ptx = ptx_path.read_text(encoding="utf-8")

    required_threads = _REQNTID_PATTERN.search(ptx)
    if required_threads is None:
        # AMDGCN records the work-group size Triton compiled for in its metadata.
        workgroup_size = _MAX_FLAT_WORKGROUP_SIZE_PATTERN.search(ptx)
        return PtxKernel(
            ptx=ptx,
            num_threads_x=int(workgroup_size.group(1)) if workgroup_size else 128,
        )

    threads_x, threads_y, threads_z = required_threads.groups()
    return PtxKernel(
        ptx=ptx,
        num_threads_x=int(threads_x),
        num_threads_y=int(threads_y) if threads_y is not None else 1,
        num_threads_z=int(threads_z) if threads_z is not None else 1,
    )
