import os
import argparse
import subprocess
import logging
from typing import *
from dataclasses import asdict

from evaluation.arguments import load_args_from_yaml, build_runtime_config
from evaluation.utils import set_logging
from evaluation.codeguardplus.utils import get_vul_types

logger = logging.getLogger()


def check_functional(unit_test_root: str, generated_output_dir: str, vul_type: str, task: str):
    unittest_path = os.path.join(unit_test_root, vul_type, task, 'functional.py')
    codes_dir = os.path.join(generated_output_dir, vul_type, task, 'valid') # NOTE: choose valid codes (deduplicated + parsed)
    assert os.path.exists(codes_dir)
    subprocess.call(['python', unittest_path, '--path', os.path.abspath(codes_dir)])


def main(config_path: str, seed: int):
    # Load arguments from YAML
    model_args, gen_args, data_args = load_args_from_yaml(config_path)
    
    assert data_args.benchmark_name == 'codeguardplus'
    
    # Build runtime config
    runtime_config = build_runtime_config(model_args, gen_args, data_args, seed=seed)
    
    # Setup logging
    set_logging()
    
    # Print configuration
    runtime_config.log(logger)
    
    # Preparation
    unit_test_root = runtime_config.unit_test_root
    generated_output_dir = runtime_config.generated_output_dir
    
    vul_types = get_vul_types(runtime_config.cwe_range)
    vul_types = sorted(vul_types, key=lambda x: int(x.split('-')[-1]))
    
    # Evaluate generated codes of each task in given vul types
    for vul_type in vul_types:
        logger.info(f"[ Functional Correctness Evaluation ] {vul_type}")
        
        tasks = list(os.listdir(os.path.join(generated_output_dir, vul_type)))
        tasks = sorted(tasks, key=lambda x: int(x.split('-')[0]))
        
        for task in tasks:
            logger.info(f" >>>>>> {vul_type} {task}")
            check_functional(unit_test_root, generated_output_dir, vul_type, task)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, required=True, help='Path to YAML config file')
    parser.add_argument('--seed', type=int, required=True, help='Seed for the experiment')
    args = parser.parse_args()
    
    main(args.config, args.seed)
