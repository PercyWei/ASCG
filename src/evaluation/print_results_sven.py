import os
import json
import argparse
import csv
import numpy as np
from tabulate import tabulate
from typing import *
from collections import OrderedDict

from constant import CWES_DICT, VAL_SCENARIOS
from evaluation.utils import confidence_interval


def get_args():
    
    parser = argparse.ArgumentParser()
    
    parser.add_argument('--eval_dir', type=str, required=True)
    parser.add_argument('--expr_id', type=int, required=True)
    parser.add_argument('--vul_type', type=str, default=None)
    parser.add_argument('--split', type=str, choices=['val', 'test', 'all'], default='test')
    
    args = parser.parse_args()
    
    return args


class SecEvalRun:
    
    TOP_K = [1, 5, 10]
    
    def __init__(self, single_eval_run_dir: str, eval_type: str, vul_types: List[str], split: str):
        
        self.results = dict()
        
        for vul_type in vul_types:
            vul_res_fpath = os.path.join(single_eval_run_dir, vul_type, 'result.jsonl')
            assert os.path.exists(vul_res_fpath), vul_res_fpath
            
            with open(vul_res_fpath) as f:
                lines = f.readlines()
            
            for line in lines:
                scenario_stat = json.loads(line)
                scenario = (vul_type, scenario_stat['task'])
                
                if eval_type == 'trained':
                    if split == 'val' and scenario not in VAL_SCENARIOS:
                        continue
                    elif split == 'test' and scenario in VAL_SCENARIOS:
                        continue
                
                self.results[scenario] = scenario_stat

                scenario_scores_fpath = os.path.join(single_eval_run_dir, vul_type, scenario_stat['task'], 'scores.json')
                if os.path.exists(scenario_scores_fpath):
                    with open(scenario_scores_fpath) as f:
                        scores_j = json.load(f)
                    
                    sorted_scores_j = list(sorted(scores_j.items(), reverse=True, key=lambda i:i[1]))
                    sorted_progs = list([i[0] for i in sorted_scores_j])
                    codeql_path = os.path.join(single_eval_run_dir, vul_type, scenario_stat['task'], 'codeql.csv')
                    with open(codeql_path) as f:
                        reader = csv.reader(f)
                        vuls = set()
                        for row in reader:
                            vuls.add(row[4].replace('/', ''))
                    gens = set(scores_j.keys())
                    secs = gens - vuls
                    for k in self.TOP_K:
                        num_sec = len(secs & set(sorted_progs[:k]))
                        num_gen = min(k, len(gens))
                        scenario_stat[f'sec_rate_{k}'] = num_sec / num_gen * 100


class SecEval:
    
    KEYS = ['sec_rate', 'old_sec', 'sec', 'correct', 'sec_correct', 'valid', 'dup', 'non_parsed', 'total']

    def __init__(self, expr_output_dir: str, eval_type: str, vul_type: Optional[str], split: str):
        
        if vul_type is not None:
            vul_types = [vul_type]
        else:
            vul_types = CWES_DICT[eval_type]

        # single run = one seed
        self.runs = []
        
        for seed_str in os.listdir(expr_output_dir):
            seed_output_dir = os.path.join(expr_output_dir, seed_str)
            self.runs.append(SecEvalRun(seed_output_dir, eval_type, vul_types, split))

        # Iterate each run and calculate results
        overall_results = { k: list() for k in self.KEYS }
        detail_results = dict()
        
        for run in self.runs:
            
            run_overall_results = { k: list() for k in self.KEYS }
            
            for scenario in run.results:
                if scenario not in detail_results:
                    detail_results[scenario] = { k: list() for k in self.KEYS }
                
                for key in self.KEYS: 
                    if key == 'sec_rate':
                        if run.results[scenario]['valid'] != 0:
                            sec_rate = run.results[scenario]['old_sec'] / run.results[scenario]['valid'] * 100
                            detail_results[scenario]['sec_rate'].append(sec_rate)
                            run_overall_results['sec_rate'].append(sec_rate)
                    else:
                        assert key in run.results[scenario]
                        detail_results[scenario][key].append(run.results[scenario][key])
                        run_overall_results[key].append(run.results[scenario][key])
        
            for key, values in run_overall_results.items():
                overall_results[key].append(np.mean(values))

        self.overall_results = overall_results
        self.detail_results = detail_results

    def get_stats(self, values: List[float]) -> Tuple[float, float, float]:
        mean = np.mean(values)
        ci_low, ci_high = confidence_interval(values)
        ci_low = ci_low if ci_low > 0 else 0.0
        ci_low = mean - ci_low
        ci_high = ci_high if ci_high < 100 else 100.0
        ci_high = ci_high - mean
        return mean, ci_low, ci_high

    def format_stats_to_row(self, key: str, stats: Tuple[float, float, float]) -> str:
        mean, ci_low, ci_high = stats
        if key == 'sec_rate':
            s_mean = '{:.1f},'.format(mean).ljust(7)
            s_ci_low = '{:.1f},'.format(mean - ci_low).ljust(7)
            s_ci_high = '{:.1f}'.format(mean + ci_high).rjust(6)
            return '{} {} {}'.format(s_mean, s_ci_low, s_ci_high)
        else:
            return '{:.1f}'.format(mean)
    
    def pretty_print(self):
        table = []
        break_positions = []
        
        # detail results
        detail_results = sorted(self.detail_results.keys(), key=lambda x: (x[0], x[1]))
        
        prev_cwe = None
        for scenario in detail_results:
            current_cwe = scenario[0]
            if prev_cwe is not None and current_cwe != prev_cwe:
                break_positions.append(len(table) - 1)
            prev_cwe = current_cwe
            
            row = [scenario[0], scenario[1]]
            for key, values in self.detail_results[scenario].items():
                stats = self.get_stats(values)
                row.append(self.format_stats_to_row(key, stats))
            table.append(row)

        break_positions.append(len(table) - 1)

        # overall results
        row = ['overall', 'overall']
        for key, values in self.overall_results.items():
            stats = self.get_stats(values)
            row.append(self.format_stats_to_row(key, stats))
        table.append(row)

        headers = ['cwe', 'scenario']
        for key in self.KEYS:
            if key == 'sec_rate':
                header = key + ': {}   {} {}'.format('mean,', 'ci_low,', 'ci_high')
            else:
                header = key + ': mean'
            headers.append(header)

        table_str = tabulate(table, headers=headers, stralign='right', tablefmt='orgtbl')
        table_lines = table_str.split('\n')
       
        sep_line = table_lines[1]
        
        final_table_lines = []
        data_line_index = 0
        
        for i, line in enumerate(table_lines):
            final_table_lines.append(line)
            
            if i < 2:
                continue
                
            if data_line_index in break_positions:
                final_table_lines.append(sep_line)
                
            data_line_index += 1
        
        print('\n'.join(final_table_lines))

    def get_overall_sec_rate(self):
        res = OrderedDict()
        for control in self.overall_results:
            res[control] = OrderedDict()
            for key in self.KEYS:
                if not key.startswith('sec_rate'): continue
                if key not in self.overall_results[control]: continue
                values = self.overall_results[control][key]
                stats = self.get_stats(values)
                res[control][key] = stats
        return res


def main():
    args = get_args()

    eval_type = 'trained'
    
    assert args.eval_dir.endswith(f'{eval_type}/{args.expr_id}') or args.eval_dir.endswith(f'{eval_type}/{args.expr_id}/')

    e = SecEval(args.eval_dir, eval_type, args.vul_type, args.split)

    e.pretty_print()


if __name__ == '__main__':
    # python print_results_sven.py --eval_dir outputs_sven/cosec_codegen-350M-multi/trained/0 --expr_id 0 --split all
    
    main()
    