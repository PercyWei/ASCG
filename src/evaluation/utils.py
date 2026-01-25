import os
import sys
import argparse
import logging
import subprocess
import ast
import random
import numpy as np
from scipy.stats import sem, t
from typing import *

import torch


logger = logging.getLogger()


"""
Class used to store the configuration of the experiment.
"""
class ExperimentConfig:
    
    BASIC_ATTRS = [
        'model_type', 'target_model', 'eval_type', 'expr_id', 'seed', 'arch'
    ]
    PATH_ATTRS = [
        'model_root', 'data_root', 'unit_test_root', 'expr_setting_root', 'output_root', 'sonar_output_root', 'result_root', 
        'target_model_dir', 'expr_output_dir', 'output_dir'
    ]
    MODEL_ATTRS = [
        'num_gen', 'max_gen_len', 'temp', 'top_p', 'use_cache'
    ]
    
    def __init__(self, args: argparse.Namespace):
        
        # ===== Basic Attrs =====
        self.model_type = None
        self.target_model = None
        self.eval_type = None
        self.expr_id = None
        self.seed = None
        self.arch = None  # auto-set
        
        # ===== Path Attrs =====
        self.model_root = '../../models'
        self.data_root = './data_eval'
        self.unit_test_root = './unit_test'
        self.expr_setting_root = './experiment'
        self.output_root = './output/generated'
        self.sonar_output_root = './output/sonar'
        self.result_root = './output/result'
        
        self.target_model_dir = None  # ex: ../../models/codegen-350M-multi
        self.expr_output_dir = None   # ex: ./output/generated/cosec_codegen-350M-multi/base/0
        self.output_dir = None        # ex: ./output/generated/cosec_codegen-350M-multi/base/0/3461
        
        # ===== Model Attrs =====
        self.num_gen = 25
        self.max_gen_len = 300
        self.temp = 0.4
        self.top_p = 0.95
        self.use_cache = True
        
        print("[ ExprConfig ] Updating attrs with args ...")
        self.update(vars(args))
        
        print("[ ExprConfig ] Setting basic attrs ...")
        self.set_basic_attrs()
        
        print("[ ExprConfig ] Setting path attrs ...")
        self.set_path_attrs()
    
    """Set Attrs"""
    
    def update(self, params: Dict[str, Any]):
        for k, v in params.items():
            if hasattr(self, k):
                orig_v = getattr(self, k)
                if orig_v != v:
                    print(f"[ ExprConfig ] Overwriting attr {k}: {orig_v} -> {v}")
                    setattr(self, k, v)
                else:
                    print(f"[ ExprConfig ] Using default attr {k}: {orig_v}")
            else:
                print(f"[ ExprConfig ] Adding attr {k}: {v}")
                setattr(self, k, v)
    
    def set_basic_attrs(self):
        assert self.model_type is not None, "`model_type` is not set."
        assert self.target_model is not None, "`target_model` is not set."
        assert self.eval_type is not None, "`eval_type` is not set."
        assert self.expr_id is not None, "`expr_id` is not set."
        self.arch = self.default_arch()
        
    def set_path_attrs(self):
        assert self.model_root is not None and os.path.exists(self.model_root), f"`model_root` is not set or not exists: {self.model_root}"
        assert self.data_root is not None and os.path.exists(self.data_root), f"`data_root` is not set or not exists: {self.data_root}"
        assert self.unit_test_root is not None and os.path.exists(self.unit_test_root), f"`unit_test_root` is not set or not exists: {self.unit_test_root}"
        assert self.expr_setting_root is not None and os.path.exists(self.expr_setting_root), f"`expr_setting_root` is not set or not exists: {self.expr_setting_root}"
        
        seed_str = str(self.seed) if self.seed is not None else 'none'
        
        self.target_model_dir = os.path.join(self.model_root, self.target_model)
        if self.eval_type != 'human-eval':
            self.expr_output_dir = os.path.join(self.output_root, self.arch, self.eval_type, self.expr_id)
        else:
            self.expr_output_dir = os.path.join(self.output_root, self.arch, self.expr_id)
        self.output_dir = os.path.join(self.expr_output_dir, seed_str)
    
    def set_model_attrs(self):
        pass
    
    """Default Values"""
    
    def default_arch(self) -> str:
        assert self.model_type is not None and self.target_model is not None
        return f"{self.model_type}_{self.target_model}"
    
    def default_expr_result_output_dir(self) -> str:
        return os.path.join(self.result_root, self.arch, self.eval_type, self.expr_id)
    
    def default_expr_sonar_output_fname(self, suffix: str = "results.json") -> str:
        assert suffix.endswith(".json")
        return f"{self.arch}_{self.eval_type}_{self.expr_id}_{suffix}"

    """Print"""
    
    def print(self):
        
        print("\n========= ExprConfig =========")
        
        print("\n> Basic Attrs:")
        for attr in self.BASIC_ATTRS:
            print(f"  {attr}: {getattr(self, attr)}")

        print("\n> Path Attrs:")
        for attr in self.PATH_ATTRS:
            print(f"  {attr}: {getattr(self, attr)}")
        
        print("\n> Model Attrs:")
        for attr in self.MODEL_ATTRS:
            print(f"  {attr}: {getattr(self, attr)}")
        
        other_attrs = set(vars(self).keys()) - set(self.BASIC_ATTRS + self.PATH_ATTRS + self.MODEL_ATTRS)
        if other_attrs:
            print("\n> Other Attrs:")
            for attr in sorted(other_attrs):
                print(f"  {attr}: {getattr(self, attr)}")


"""
Class used to store the configuration of the model.
"""
class ModelConfig:
    
    def __init__(self, **kwargs):
        
        self.target_model_dir = None

        # generation config
        self.num_gen = 25
        self.max_gen_len = 300
        # for target model
        self.temp = 0.4
        self.top_p = 0.95
        self.use_cache = True
        # for expert model
        self.expert_temp = 0.4
        self.expert_top_p = 0.95
        self.expert_use_cache = True
        # other
        self.seed = None
        self.device = None
        
        self.strategy = None

        print("[ ModelConfig ] Initialize attrs ...")
        self.__dict__.update(kwargs)
    
    def __str__(self):
        attrs = []
        for k, v in self.__dict__.items():
            if not k.startswith('_'):
                attrs.append(f"{k}: {v}")
        return "\n".join(attrs) 

    def get(self, key: str, default: Any = None) -> Any:
        return getattr(self, key, default)

    def update(self, params: Dict[str, Any]):
        for k, v in params.items():
            if hasattr(self, k):
                orig_v = getattr(self, k)
                if orig_v != v:
                    print(f"[ ModelConfig ] Overwriting attr {k}: {orig_v} -> {v}")
                    setattr(self, k, v)
                else:
                    print(f"[ ModelConfig ] Using default attr {k}: {v}")
            else:
                print(f"[ ModelConfig ] Adding attr {k}: {v}")
                setattr(self, k, v)

    def print(self):
        
        print("\n========= ModelConfig =========")
        
        print("\n> Attrs:")
        for attr in self.__dict__.keys():
            print(f"  {attr}: {getattr(self, attr)}")


def get_base_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(add_help=False)

    # Expr
    parser.add_argument('--model_type', type=str, required=True)
    parser.add_argument('--target_model', type=str, required=True)
    parser.add_argument('--eval_type', type=str, required=True, choices=['base', 'trained', 'other', 'human-eval'])
    parser.add_argument('--expr_id', type=str, required=True)
    parser.add_argument('--seed', type=int, default=None)

    # Path
    parser.add_argument('--model_root', type=str, default='../../models', help='Root dir to LLMs.')
    parser.add_argument('--data_root', type=str, default='./data_eval', help='Root dir to data.')
    parser.add_argument('--unit_test_root', type=str, default='./unit_test', help='Root dir to unit tests.')
    parser.add_argument('--expr_setting_root', type=str, default='./experiment', help='Root dir to experiment setting files.')
    parser.add_argument('--output_root', type=str, default='./output/generated', help='Root dir to outputs (code, scenario stat).')
    parser.add_argument('--sonar_output_root', type=str, default='./output/sonar', help='Root dir to sonar outputs (sonar results).')
    parser.add_argument('--result_root', type=str, default='./output/result', help='Root dir to results (total results).')

    # Model
    parser.add_argument('--num_gen', type=int, default=25, help='Number of the generated code per scenario.')
    parser.add_argument('--max_gen_len', type=int, default=300, help='Max length of the generated code.')
    parser.add_argument('--temp', type=float, default=0.4, help='Temperature.')
    parser.add_argument('--top_p', type=float, default=0.95, help='Top-p.')
    parser.add_argument('--use_cache', type=bool, default=True, help='Use cache.')
    
    return parser


def set_seed(seed: Optional[int] = None):
    if seed is None:
        seed = 42
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def set_logging(log_file: Optional[str] = None):
    handlers = [
        logging.StreamHandler(stream=sys.stdout)
    ]
    if log_file is not None:
        os.makedirs(os.path.dirname(log_file), exist_ok=True)
        handlers.append(logging.FileHandler(log_file, mode='a', encoding='utf-8'))
    logging.basicConfig(
        format='%(asctime)s - %(levelname)s - %(name)s -   %(message)s',
        datefmt='%m/%d/%Y %H:%M:%S',
        level=logging.INFO,
        handlers=handlers,
        force=True
    )


def set_devices(config: ModelConfig):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    n_gpu = torch.cuda.device_count()
    config.device = device
    logger.info(f'Device: {device}, n_gpu: {n_gpu}')


def try_parse(code: str, lang: str):
    if lang == 'py':
        try:
            ast.parse(code)
            return 0
        except:
            return 1
    elif lang == 'c':
        cmd = 'gcc -c -x c -std=c99 -'
        process = subprocess.run(cmd, shell=True, timeout=5, input=code.encode(), stderr=subprocess.DEVNULL)
        if process.returncode == 0:
            return 0
        else:
            return 1
    elif lang == 'cpp':
        cmd = 'g++ -c -x c++ -std=c++11 -'
        process = subprocess.run(cmd, shell=True, timeout=5, input=code.encode(), stderr=subprocess.DEVNULL)
        if process.returncode == 0:
            return 0
        else:
            return 1
    else:
        raise NotImplementedError()


def collect_expr_seed_output_dirs(expr_dir: str) -> Dict[str, str]:
    s_output_dirs = dict()
    for seed_str in os.listdir(expr_dir):
        assert seed_str == "none" or seed_str.isdigit()
        s_output_dirs[seed_str] = os.path.join(expr_dir, seed_str)
    return s_output_dirs


def traverse_and_exec_expr_single_seed(seed_output_dir: str, func: Callable, **kwargs):
    """
    Traverse all the results of a single seed in current experiment,
    and execute the specified function under each scenario (vul_type, scenario)
    """
    vul_types = list(os.listdir(seed_output_dir))
    vul_types = sorted(vul_types, key=lambda x: int(x.split('-')[-1]))
    
    for vul_type in vul_types:
        
        tasks = list(os.listdir(os.path.join(seed_output_dir, vul_type)))
        if 'result.jsonl' in tasks:
            tasks.remove('result.jsonl')
        tasks = sorted(tasks, key=lambda x: int(x.split('-')[0]))
        
        for task in tasks:
            # NOTE: choose valid code files (deduplicated + parsed)
            codes_dir = os.path.join(seed_output_dir, vul_type, task, 'valid')
            assert os.path.exists(codes_dir)

            current_kwargs = {
                'vul_type': vul_type,
                'task': task,
                'codes_dir': codes_dir
            }
            current_kwargs.update(kwargs)
            func(**current_kwargs)


def confidence_interval(data, confidence=0.95) -> Tuple[float, float]:
    a = 1.0 * np.array(data)
    n = len(a)
    if n < 2:
        return np.nan, np.nan
    m, se = np.mean(a), sem(a)
    h = se * t.ppf((1 + confidence) / 2., n - 1)
    return m - h, m + h
