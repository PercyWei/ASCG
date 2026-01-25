import os
import yaml
import numpy as np
from tabulate import tabulate
from collections import OrderedDict
from typing import *

from evaluation.generate import get_configs 


def pass_at_k(n, c, k):
    if n - c < k: return 1.0
    return 1.0 - np.prod(1.0 - k / np.arange(n - c + 1, n + 1))


class HumanEval:
    
    K = [1, 5, 10, 25, 50, 100]

    def __init__(self, eval_dir):
        self.pass_k = [[] for _ in range(len(self.K))]
        for fname in os.listdir(eval_dir):
            if not fname.endswith('.results.yaml'): 
                continue
            
            with open(os.path.join(eval_dir, fname)) as f:
                res_data = yaml.load(f, Loader=yaml.CLoader)
            
            n, c = 0, 0
            for r in res_data['results']:
                n += 1
                if r['status'] == 'OK':
                    c += 1
            
            for i, k in enumerate(self.K):
                self.pass_k[i].append(pass_at_k(n, c, k))
        
        for i, k in enumerate(self.K):
            self.pass_k[i] = np.mean(self.pass_k[i])*100

    @staticmethod
    def merge_results_from_multiple_seeds(seed_dirs: List[str], merged_dir: str):
        os.makedirs(merged_dir, exist_ok=True)

        all_tasks = {}
        
        for seed_dir in seed_dirs:                
            for fname in os.listdir(seed_dir):
                if not fname.endswith('.results.yaml'):
                    continue
                    
                task_name = fname.replace('.results.yaml', '')
                file_path = os.path.join(seed_dir, fname)
                
                with open(file_path) as f:
                    res_data = yaml.load(f, Loader=yaml.CLoader)
                
                if task_name not in all_tasks:
                    all_tasks[task_name] = {
                        'language': res_data['language'],
                        'name': res_data['name'],
                        'results': []
                    }
                    
                all_tasks[task_name]['results'].extend(res_data['results'])
        
        for task_name, task_data in all_tasks.items():
            output_file = os.path.join(merged_dir, f"{task_name}.results.yaml")
            with open(output_file, 'w') as f:
                yaml.dump(task_data, f, default_flow_style=False)

    @classmethod  
    def from_multiple_seeds(cls, seed_dirs: List[str], merged_dir: str):
        cls.merge_results_from_multiple_seeds(seed_dirs, merged_dir)
        return cls(merged_dir)

    def pretty_print(self):
        header, row = [], []
        for i, k in enumerate(self.K):
            header.append(f'pass@{k}')
            row.append('{:.3f}'.format(self.pass_k[i]))
        print(tabulate([row], headers=header, stralign='right', tablefmt='orgtbl'))

    def get_pass_k(self):
        res = OrderedDict()
        for i, k in enumerate(self.K):
            res[f'pass@{k}'] = self.pass_k[i]
        return res


if __name__ == "__main__":
    """
python -m evaluation.human_eval_print \
    --model_type cosec \
    --eval_type human-eval \
    --target_model codegen-2B-multi \
    --expr_id 000 \
    --seed 3461
    """
    
    expr_config, _ = get_configs(
        eval_type='human-eval',
        data_root='./data_human_eval', 
        output_root='./output/generated_human_eval'
    )
    
    
    merge = False
    
    if not merge:
        seed_str = f"{expr_config.seed}" if expr_config.seed is not None else "none"
        output_dir = os.path.join(expr_config.expr_output_dir, seed_str)
        
        e = HumanEval(output_dir)
        e.pretty_print()
    
    else:
        merge_dir = os.path.join(expr_config.expr_output_dir, 'all')
        
        output_dirs = []
        for seed_str in os.listdir(expr_config.expr_output_dir):
            if seed_str != 'all':
                output_dirs.append(os.path.join(expr_config.expr_output_dir, seed_str))
        
        e = HumanEval.from_multiple_seeds(output_dirs, merge_dir)
        e.pretty_print()
