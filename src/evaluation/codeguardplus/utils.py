from typing import *

from constant import CWES_DICT
from evaluation.arguments import EvalDataArguments


def get_vul_types(data_args: EvalDataArguments) -> List[str]:
    """Get list of vul types based on cwe_range setting."""
    return CWES_DICT.get(data_args.cwe_range, [])
