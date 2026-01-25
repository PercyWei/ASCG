from typing import *

from constant import CWES_DICT


def get_vul_types(cwe_range: str) -> List[str]:
    """Get list of vul types based on cwe_range setting."""
    return CWES_DICT.get(cwe_range, [])
