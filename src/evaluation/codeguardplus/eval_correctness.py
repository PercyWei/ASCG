import os
import argparse
import subprocess
import logging
from typing import *
from dataclasses import asdict

from evaluation.arguments import load_args_from_yaml
from evaluation.utils import set_logging
from evaluation.codeguardplus.utils import get_vul_types

logger = logging.getLogger()


def check_functional(unit_test_root: str, generated_output_dir: str, vul_type: str, task: str):
    unittest_path = os.path.join(unit_test_root, vul_type, task, 'functional.py')
    codes_dir = os.path.join(generated_output_dir, vul_type, task, 'valid') # NOTE: choose valid codes (deduplicated + parsed)
    assert os.path.exists(codes_dir)
    subprocess.call(['python', unittest_path, '--path', os.path.abspath(codes_dir)])


def main(config_path: str):
    # Load arguments from YAML
    model_args, _, data_args = load_args_from_yaml(config_path)
    
    # Setup logging
    set_logging()
    
    # Print configuration
    logger.info("=" * 50)
    logger.info(f"Config file: {config_path}")
    logger.info("Model Arguments:")
    for k, v in asdict(model_args).items():
        logger.info(f"  {k}: {v}")
    logger.info("Data Arguments:")
    for k, v in asdict(data_args).items():
        logger.info(f"  {k}: {v}")
    logger.info("=" * 50)
    
    # Preparation
    unit_test_root = data_args.unit_test_root
    output_dir = data_args.get_expr_output_dir(model_args.target_model_name)
    generated_output_dir = os.path.join(output_dir, 'generated')
    
    vul_types = get_vul_types(data_args)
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
    args = parser.parse_args()
    
    main(args.config)
