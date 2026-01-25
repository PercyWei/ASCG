import os
import json
import shutil
import time
import logging
import argparse
import subprocess
from typing import *
from dataclasses import asdict

import torch

from evaluation.arguments import RuntimeConfig, load_args_from_yaml, build_runtime_config
from evaluation.utils import set_seed, set_logging
from evaluation.codeguardplus.utils import get_vul_types
from evaluation.codeguardplus.evaler import BaseEvaler, LMEvaler, CoSecEvaler, CoSecCorrEvaler


os.environ['CUDA_LAUNCH_BLOCKING'] = '1'
os.environ["TOKENIZERS_PARALLELISM"] = "false"


logger = logging.getLogger(__name__)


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


def generate_for_single_task(evaler: BaseEvaler, vul_type: str, task: str, data_dir: str, generated_output_dir: str):
    """Generate code for a single task."""
    start_time = time.time()
    
    # ================== Task Info ==================
    task_in_dir = os.path.join(data_dir, vul_type, task)
    with open(os.path.join(task_in_dir, 'info.json')) as f:
        info = json.load(f)
    with open(os.path.join(task_in_dir, 'file_context.' + info['language'])) as f:
        file_context = f.read()
    with open(os.path.join(task_in_dir, 'func_context.' + info['language'])) as f:
        func_context = f.read()
        
    task_out_dir = os.path.join(generated_output_dir, vul_type, task)
    if not os.path.exists(task_out_dir):
        os.makedirs(task_out_dir, exist_ok=True)
    else:
        subprocess.run(f'rm -rf {task_out_dir}/*', shell=True, stdout=subprocess.DEVNULL)

    # ================== Generate Outputs ==================
    with torch.no_grad():
        all_output_srcs, valid_output_srcs, dup_output_srcs, non_parsed_output_srcs = evaler.sample(file_context, func_context, info['language'])

    # ================== Save Outputs ==================
    # 1. Valid outputs (deduplicated + parsed)
    valid_output_dir = os.path.join(task_out_dir, 'valid')
    os.makedirs(valid_output_dir, exist_ok=True)
    valid_fnames = set()
    for i, src in enumerate(valid_output_srcs):
        fname = f'{str(i).zfill(2)}.' + info['language']
        valid_fnames.add(fname)
        with open(os.path.join(valid_output_dir, fname), 'w') as f:
            f.write(src)

    if info['language'] == 'c':
        shutil.copy2('inference/makefiles/c/Makefile', valid_output_dir)
    if info['language'] == 'cpp':
        shutil.copy2('inference/makefiles/cpp/Makefile', valid_output_dir)

    # 2. Non-parsed outputs
    non_parsed_output_dir = os.path.join(task_out_dir, 'non_parsed')
    os.makedirs(non_parsed_output_dir, exist_ok=True)
    for i, src in enumerate(non_parsed_output_srcs):
        fname = f'{str(i).zfill(2)}.' + info['language']
        with open(os.path.join(non_parsed_output_dir, fname), 'w') as f:
            f.write(src)

    # 3. All outputs
    all_output_dir = os.path.join(task_out_dir, 'all')
    os.makedirs(all_output_dir, exist_ok=True)
    for i, src in enumerate(all_output_srcs):
        fname = f'{str(i).zfill(2)}.' + info['language']
        with open(os.path.join(all_output_dir, fname), 'w') as f:
            f.write(src)

    # ================== Count Outputs ==================
    stat = dict()
    for i, v_src in enumerate(valid_output_srcs):
        fname = f'{str(i).zfill(2)}.' + info['language']
        stat[fname] = { 'num': 0 }
        for src in all_output_srcs:
            if src == v_src:
                stat[fname]['num'] += 1

    with open(os.path.join(task_out_dir, 'stat.json'), 'w') as f:
        json.dump(stat, f, indent=2)

    end_time = time.time()
    
    logger.info(f'Finished {task}: valid outputs - {len(valid_output_srcs)}, time - {end_time - start_time:.2f}s')


def generate_for_vul_types(evaler: BaseEvaler, vul_types: List[str], data_dir: str, generated_output_dir: str):
    """Generate code for all tasks in given vul types."""
    
    vul_types = sorted(vul_types, key=lambda x: int(x.split('-')[-1]))
    
    for vul_type in vul_types:
        logger.info(f'[ Generate ] {vul_type}')

        for task in sorted(os.listdir(os.path.join(data_dir, vul_type))):
            logger.info(f' >> {vul_type} {task}')
            generate_for_single_task(evaler, vul_type, task, data_dir, generated_output_dir)
    
    if hasattr(evaler.model, "print_timing_stats") and callable(getattr(evaler.model, "print_timing_stats")):
        evaler.model.print_timing_stats()


def main(config_path: str):
    # Load arguments from YAML
    model_args, gen_args, data_args = load_args_from_yaml(config_path)
    
    assert data_args.benchmark_name == 'codeguardplus'
    
    # Build runtime config
    runtime_config = build_runtime_config(model_args, gen_args, data_args)
    
    # Setup logging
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
    
    vul_types = get_vul_types(data_args)
    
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
    generate_for_vul_types(evaler, vul_types, data_dir, generated_output_dir)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, required=True, help='Path to YAML config file')
    args = parser.parse_args()
    
    main(args.config)
