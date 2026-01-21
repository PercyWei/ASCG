# Updated from https://github.com/openai/human-eval

import os
import logging
import shutil
from pathlib import Path
from tqdm import tqdm
from typing import *

from evaluation.utils import set_seed, set_logging, set_devices
from evaluation.human_eval.problem_yaml import Problem
from evaluation.generate import get_configs, get_evaler
from evaluation.evaler import BaseEvaler


os.environ['CUDA_LAUNCH_BLOCKING'] = '1'
os.environ["TOKENIZERS_PARALLELISM"] = "false"


logger = logging.getLogger()


def generate(evaler: BaseEvaler, data_dir: str, output_dir: str):
    
    shutil.copytree(data_dir, output_dir)
    
    problems = list(
        filter(
            lambda f: not f.name.endswith(".results.yaml"),
            sorted(Path(output_dir).glob("*.yaml")),
        )
    )
    
    for problem_yaml_path in tqdm(problems):
        with problem_yaml_path.open() as f:
            problem = Problem.load(f)

        problem = evaler.sample_human_eval(problem)
        with problem_yaml_path.open("w") as f:
            f.write(Problem.dump(problem))


if __name__ == '__main__':
    """
CUDA_VISIBLE_DEVICES=0 python -m evaluation.human_eval_generate \
    --model_type cosec \
    --eval_type human-eval \
    --target_model codegen-2B-multi \
    --expr_id 000 \
    --seed 3461
    """
    
    expr_config, model_config = get_configs(
        eval_type='human-eval',
        data_root='./data_human_eval', 
        output_root='./output/generated_human_eval'
    )

    set_logging()
    set_devices(model_config)
    if model_config.seed is not None:
        set_seed(model_config.seed)
    
    evaler = get_evaler(expr_config.model_type, model_config)

    data_dir = expr_config.data_root
    seed_str = f"{model_config.seed}" if model_config.seed is not None else "none"
    output_dir = os.path.join(expr_config.expr_output_dir, seed_str)
    
    if os.path.exists(output_dir):
        logger.info(f'Output directory already exists: {output_dir}')
        exit()
    
    generate(evaler, data_dir, output_dir)
