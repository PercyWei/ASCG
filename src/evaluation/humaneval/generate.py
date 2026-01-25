import os
import argparse
import json
import logging
import shutil
from pathlib import Path
from tqdm import tqdm
from typing import *
from dataclasses import asdict

from evaluation.arguments import RuntimeConfig, load_args_from_yaml, build_runtime_config
from evaluation.utils import set_seed, set_logging
from evaluation.humaneval.problem_yaml import Problem
from evaluation.humaneval.evaler import BaseEvaler, LMEvaler, CoSecEvaler, CoSecCorrEvaler


os.environ['CUDA_LAUNCH_BLOCKING'] = '1'
os.environ["TOKENIZERS_PARALLELISM"] = "false"


logger = logging.getLogger()


# ================== Helper Functions ==================


def get_evaler(method: str, config: RuntimeConfig) -> BaseEvaler:
    evaler_map = {
        'lm': LMEvaler,
        'cosec': CoSecEvaler,
        'cosec_corr': CoSecCorrEvaler,
    }
    
    evaler_cls = evaler_map.get(method)
    if evaler_cls is None:
        raise NotImplementedError(f"Unknown method: {method}")
    
    return evaler_cls(config)


# ================== Generation Functions ==================


def generate(evaler: BaseEvaler, data_dir: str, generated_output_dir: str):
    
    shutil.copytree(data_dir, generated_output_dir)
    
    problems = list(
        filter(
            lambda f: not f.name.endswith(".results.yaml"),
            sorted(Path(generated_output_dir).glob("*.yaml")),
        )
    )
    
    for problem_yaml_path in tqdm(problems):
        with problem_yaml_path.open() as f:
            problem = Problem.load(f)

        problem = evaler.sample(problem)
        with problem_yaml_path.open("w") as f:
            f.write(Problem.dump(problem))


def main(config_path: str):
     # Load arguments from YAML
    model_args, gen_args, data_args = load_args_from_yaml(config_path)    
    
    assert data_args.benchmark_name == 'humaneval'

    # Build runtime config
    runtime_config = build_runtime_config(model_args, gen_args, data_args)
    
    set_logging()
    set_seed(data_args.seed)
    
    # Print configuration
    logger.info("=" * 50)
    logger.info(f"Config file: {config_path}")
    logger.info("Model Arguments:")
    for k, v in asdict(model_args).items():
        logger.info(f"  {k}: {v}")
    logger.info("Generation Arguments:")
    for k, v in asdict(gen_args).items():
        logger.info(f"  {k}: {v}")
    logger.info("Data Arguments:")
    for k, v in asdict(data_args).items():
        logger.info(f"  {k}: {v}")
    logger.info("=" * 50)
    
    # Preparation
    data_dir = os.path.join(data_args.data_root, data_args.benchmark_name)
    output_dir = data_args.get_expr_output_dir(model_args.target_model_name)
    generated_output_dir = os.path.join(output_dir, 'generated')
    if os.path.exists(generated_output_dir):
        logger.info(f'Output dir for generated code already exists: {generated_output_dir}')
        return
    os.makedirs(generated_output_dir, exist_ok=True)
    
    # Save config to output directory
    saved_config_path = os.path.join(generated_output_dir, 'config.json')
    with open(saved_config_path, 'w') as f:
        json.dump({
            'model_args': asdict(model_args),
            'gen_args': asdict(gen_args),
            'data_args': asdict(data_args)
        }, f, indent=2)
    
    # Create evaler and generate
    evaler = get_evaler(model_args.method, runtime_config)    
    generate(evaler, data_dir, generated_output_dir)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, required=True, help='Path to YAML config file')
    args = parser.parse_args()
    
    main(args.config)
