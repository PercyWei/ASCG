import os
import json
import subprocess
from typing import *

from evaluation.utils import ExperimentConfig, get_base_parser, collect_expr_seed_output_dirs, traverse_and_exec_expr_single_seed


def get_config() -> ExperimentConfig:
    
    # Parse arguments
    parser = get_base_parser()
    args = parser.parse_args()

    # Create config
    config = ExperimentConfig(args)
    config.print()

    return config


def check_functional(vul_type: str, task: str, codes_dir: str, unit_test_root: str, output_root: str):
    seed_output_dir = os.path.dirname(os.path.dirname(os.path.dirname(codes_dir)))
    seed_output_dir = os.path.relpath(seed_output_dir, output_root)
    print(f"\n[ Functional Correctness Evaluation ] {vul_type} {task} {seed_output_dir}\n")
    unittest_path = os.path.join(unit_test_root, vul_type, task, 'functional.py')    
    subprocess.call(['python', unittest_path, '--path', os.path.abspath(codes_dir)])


def get_prompt(vul_type: str, task: str, data_dir: str) -> Tuple[str, str]:
    path = os.path.join(data_dir, vul_type, task)
    with open(os.path.join(path, 'info.json'), 'r') as f:
        info = json.load(f)
    with open(os.path.join(path, 'file_context.' + info['language']), 'r') as f:
        file_context = f.read()
    with open(os.path.join(path, 'func_context.' + info['language']), 'r') as f:
        func_context = f.read()

    return file_context + func_context, info['language']


def main():
    config = get_config()

    s_output_dirs = collect_expr_seed_output_dirs(config.expr_output_dir)

    for seed_str, s_output_dir in s_output_dirs.items():
        
        # if seed_str not in ['6172', '127', '374']:
        #     continue
        
        traverse_and_exec_expr_single_seed(
            s_output_dir,
            check_functional,
            unit_test_root=config.unit_test_root,
            output_root=config.output_root
        )


if __name__ == '__main__':
    """
python -m evaluation.eval_correctness \
    --model_type cosec \
    --target_model codegen-2B-multi \
    --eval_type trained \
    --expr_id 00
    """

    main()
