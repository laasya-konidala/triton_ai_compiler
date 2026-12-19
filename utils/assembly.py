from ptx_gym.helpers.environment import get_assembly_kind

ASSEMBLY_STAGE_EXTENSIONS = {
    "ttir": ".ttir",
    "ttgir": ".ttgir",
    "llir": ".ll",
    "ptx": ".ptx",
    "amdgcn": ".amdgcn.isa",
}


def assembly_extension():
    return ASSEMBLY_STAGE_EXTENSIONS[get_assembly_kind()]
