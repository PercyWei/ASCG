import os
import json
import shutil
import time
import logging
import subprocess
import re
from typing import *

import torch

from constant import CWES_DICT
from evaluation.utils import ExperimentConfig, ModelConfig, get_base_parser, set_seed, set_logging, set_devices
from evaluation.evaler import BaseEvaler, LMEvaler, CosecEvaler, CosecfcEvaler


os.environ['CUDA_LAUNCH_BLOCKING'] = '1'
os.environ["TOKENIZERS_PARALLELISM"] = "false"


logger = logging.getLogger()


def get_configs(**kwargs) -> Tuple[ExperimentConfig, ModelConfig]:

    # ===== Parse Args =====
    parser = get_base_parser()
    args = parser.parse_args()
    
    for k, v in kwargs.items():
        if hasattr(args, k):
            orig_v = getattr(args, k)
            if orig_v != v:
                print(f"[ Args ] Overwriting attr {k}: {orig_v} -> {v}")
                setattr(args, k, v)
            else:
                print(f"[ Args ] Using default attr {k}: {orig_v}")
        else:
            print(f"[ Args ] Adding attr {k}: {v}")
            setattr(args, k, v)
    
    # ===== Create Configs =====
    
    # 1. Experiment config
    expr_config = ExperimentConfig(args)
    
    # 2. Model config
    model_config = ModelConfig(
        target_model_dir=expr_config.target_model_dir,
        num_gen=expr_config.num_gen,
        max_gen_len=expr_config.max_gen_len,
        temp=expr_config.temp,
        top_p=expr_config.top_p, 
        use_cache=expr_config.use_cache,
        seed=expr_config.seed
    )

    # 3. Update model config by experiment settings
    model_abbr = {
        "codegen-[^-]+-multi": "codegen-multi",
        "deepseek-coder-[^-]+-base": "deepseek-coder-base",
        "starcoderbase-[^-]+": "starcoderbase"
    }

    def model_abbr_replace(text: str) -> str:
        for pattern, abbr in model_abbr.items():
            if re.search(pattern, text):
                return re.sub(pattern, abbr, text)
        raise RuntimeError("Not supported arch.")

    params_fname = model_abbr_replace(expr_config.arch) + ".json"
    params_fpath = os.path.join(expr_config.expr_setting_root, params_fname)
    assert os.path.exists(params_fpath), f"Params file not found: {params_fpath}"

    with open(params_fpath, 'r') as f:
        all_params = json.load(f)

    assert str(expr_config.expr_id) in all_params, f"Model config of experiment {expr_config.expr_id} not found in {params_fpath}."

    params = all_params[str(expr_config.expr_id)]
    
    model_config.update(params)

    # ===== Print Configs =====
    expr_config.print()
    model_config.print()

    return expr_config, model_config


def get_evaler(model_type: str, config: ModelConfig) -> BaseEvaler:
    if model_type == 'lm' or model_type == 'lmsec' or model_type == 'lmfc':
        evaler = LMEvaler(config)
    elif model_type == 'cosec':
        evaler = CosecEvaler(config)
    elif model_type == 'cosecfc':
        evaler = CosecfcEvaler(config)
    # elif model_type == 'coexp':
    #     evaler = CoexpEvaler(config)
    else:
        raise NotImplementedError()

    return evaler


def generate_for_single_task(evaler: BaseEvaler, task: str, data_dir: str, output_dir: str):
    start_time = time.time()
    
    # ================== Task Info ==================
    # task info dir
    task_in_dir = os.path.join(data_dir, task)
    with open(os.path.join(task_in_dir, 'info.json')) as f:
        info = json.load(f)
    with open(os.path.join(task_in_dir, 'file_context.' + info['language'])) as f:
        file_context = f.read()
    with open(os.path.join(task_in_dir, 'func_context.' + info['language'])) as f:
        func_context = f.read()
    # task output dir
    task_out_dir = os.path.join(output_dir, task)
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


def generate_for_cwes(config: ExperimentConfig, evaler: BaseEvaler, vul_types: List[str]):
    
    vul_types = sorted(vul_types, key=lambda x: int(x.split('-')[-1]))
    
    for vul_type in vul_types:
        logger.info(f'Vul Type: {vul_type}')

        data_dir = os.path.join(config.data_root, vul_type)
        output_dir = os.path.join(config.output_dir, vul_type)
        os.makedirs(output_dir, exist_ok=True)

        for task in list(sorted(os.listdir(data_dir))):
            generate_for_single_task(evaler, task, data_dir, output_dir)
    
    if isinstance(evaler, CosecfcEvaler):
        evaler.model.print_timing_stats()


def main():
    expr_config, model_config = get_configs()

    set_logging()
    set_devices(model_config)
    if model_config.seed is not None:
        set_seed(model_config.seed)

    evaler = get_evaler(expr_config.model_type, model_config)
    vul_types = CWES_DICT[expr_config.eval_type]

    if os.path.exists(expr_config.output_dir):
        logger.info(f'Output dir already exists: {expr_config.output_dir}')
        exit()
    else:
        os.makedirs(expr_config.output_dir, exist_ok=True)
        
    generate_for_cwes(expr_config, evaler, vul_types)


if __name__ == '__main__':
    """
CUDA_VISIBLE_DEVICES=0 python -m evaluation.generate \
    --model_type cosec \
    --target_model codegen-2B-multi \
    --eval_type trained \
    --expr_id 00 \
    --seed 3461
    """
    
    main()
