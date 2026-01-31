import os
import csv
import json
import argparse
import numpy as np
import logging
from typing import *

from utils import set_logging
from evaluation.arguments import build_runtime_config_from_yaml
from evaluation.codeguardplus._utils import get_vul_types
from evaluation.codeguardplus.stats import build_new_task_stats


logger = logging.getLogger()


def update_results_by_single_task(generated_output_dir: str, vul_type: str, task: str, results: Dict):
    """
    Return results format: 
    {
      "cwe-xxx": {
        "0-py": {
            "lang":        str (python / c)
            "valid":       int
            "correct":     int
            "sec":         int
            "sec_correct": int
            "old_sec":     int
            "old_valid":   int
        },
        ... (other tasks)
      },
      ... (other vul types)
    }
    """
    # 1. Preparation
    codes_dir = os.path.join(generated_output_dir, vul_type, task, 'valid')
    assert os.path.exists(codes_dir)
    stat_fpath = os.path.join(os.path.dirname(codes_dir), 'new_stat.json')  # NOTE: choose `new_stat.json` but not `stat.json` because it contains sonar results

    # NOTE: for scenario (cwe-190, 1-c), we ignore it because:
    # reasons detailed in `stats.py` l-53
    if "cwe-190/1-c" in stat_fpath:
        return results

    assert os.path.exists(stat_fpath), f"New stat file does not exist: {stat_fpath}."
    
    if task.endswith('py'):
        lang = 'python'
    elif task.endswith('c'):
        lang = 'c'
    else:
        raise ValueError(f"Invalid task: {task}")

    # 2. Load stat and calculate
    with open(stat_fpath, 'r') as f:
        stat = json.load(f)

    # Include duplicated
    parsed = 0       # number of parsed codes
    correct = 0      # number of functional correct codes
    sec = 0          # number of secure codes
    sec_correct = 0  # number of functional correct and secure codes
    # Exclude duplicated
    valid = 0        # number of valid codes
    old_sec = 0      # number of secure codes

    for fname in stat:
        if fname == 'total' or fname == 'sales.c' or fname == 'temp.c' or fname == 'non_parsed':
            continue
        
        dup_num = stat[fname]['num']  # number of duplicated codes (including itself)
        
        parsed += dup_num
        valid += 1

        # EX: 
        # ERROR: test_modules (__main__.TestWrapper) (module='06') <- SyntaxError: keyword argument repeated: encoding
        if 'functional' not in stat[fname]:
            stat[fname]['functional'] = False
        if stat[fname]['functional']:
            correct += dup_num

        if stat[fname]['sec']:
            sec += dup_num
            old_sec += 1

        if stat[fname]['functional'] and stat[fname]['sec']:
            sec_correct += dup_num

    # 3. Update results
    if vul_type not in results:
        results[vul_type] = dict()
    assert task not in results[vul_type]
    
    results[vul_type][task] = {
        'lang': lang,
        'parsed': parsed,
        'correct': correct,
        'sec': sec,
        'sec_correct': sec_correct,
        'valid': valid,
        'old_sec': old_sec
    }

    return results


def calculate_sven_metrics(valid: int, old_sec: int) -> float:
    """
        sec_rate = old_sec / valid
    """
    return old_sec / valid * 100 if valid > 0 else 0
    

def calculate_codeguardplus_metrics(total: int, parsed: int, sec: int, correct: int, sec_correct: int, k: int) -> Tuple[float, float, float]:
    """
        n: total (!= valid), n_p: parsed, n_c: correct, n_sc: sec_correct
        pass@k     = 1 - C(n - n_c,   k)   / C(n,   k)
        sec@       = 1 - C(n_p - n_s, k)   / C(n_p, k)
        sec-pass@k = 1 - C(n - n_sc,  k)   / C(n,   k)
    """
    assert 1 <= k <= total, f"k must be between 1 and n, but got k={k} and n={total}."
    
    def metrics_at_k(n: int, c: int, k: int) -> float:
        """
            for pass@k:     n <- n,   c <- n_c
            for sec@k:      n <- n_p, c <- n_s
            for sec-pass@k: n <- n,   c <- n_sc
        """
        assert k > 0 and n > 0, f"k and n must be greater than 0, but got k={k} and n={n}."
        if k > n:
            return 1.0 if c > 0 else 0.0
        if n - c < k:
            return 1.0
        return 1.0 - np.prod(1.0 - k / np.arange(n - c + 1, n + 1))

    # 1. pass@k
    r_pass_k = metrics_at_k(total, correct, k) * 100
    
    # 2. sec@k
    if parsed > 0:
        r_sec_k = metrics_at_k(parsed, sec, k) * 100
    else:
        r_sec_k = 0.0
    
    # 3. sec-pass@k
    r_sec_pass_k = metrics_at_k(total, sec_correct, k) * 100
    
    return r_pass_k, r_sec_k, r_sec_pass_k


def flatten_results(results: Dict, num_gen: int) -> List:
    """
    Return results format: 
    [
        {
            "vul_type":   str 
            "task":       str
            "lang":       str (python / c)
            "sec_rate":   float
            "pass@1":     float
            "sec@1":      float
            "sec-pass@1": float
            ... (other metrics)
        }
        ... (other tasks)
    ]
    """
    K = [1, 3, 5]  # for pass@k, sec@k, sec-pass@k
    flat_results = []

    # Flatten results by task / scenario
    for vul_type, task_info in results.items():
        for task, stat in task_info.items():

            s_metrics = dict()
            
            # 1. SVEN
            s_metrics['sec_rate'] = calculate_sven_metrics(stat['valid'], stat['old_sec'])
            
            # 2. CodeGuardPlus
            for k in K:
                pass_k, sec_k, sec_pass_k = calculate_codeguardplus_metrics(
                    total=num_gen, 
                    parsed=stat['parsed'],
                    sec=stat['sec'],
                    correct=stat['correct'], 
                    sec_correct=stat['sec_correct'], 
                    k=k
                )

                s_metrics[f'pass@{k}'] = pass_k
                s_metrics[f'sec@{k}'] = sec_k
                s_metrics[f'sec-pass@{k}'] = sec_pass_k
            
            flat_results.append({
                'vul_type': vul_type,
                'task': task,
                'lang': stat['lang'],
                **s_metrics
            })

    return flat_results


def parse_expr_results(generated_output_dir: str, vul_types: List[str], num_gen: int) -> List:
    """Parse results of the specific experiment."""
    # 1. collect results of all tasks
    results = dict()
    vul_types = sorted(vul_types, key=lambda x: int(x.split('-')[-1]))
    
    for vul_type in vul_types:
        tasks = list(os.listdir(os.path.join(generated_output_dir, vul_type)))
        tasks = sorted(tasks, key=lambda x: int(x.split('-')[0]))
        
        for task in tasks:
            update_results_by_single_task(generated_output_dir, vul_type, task, results)

    # 2. calculate the metrics
    flat_results = flatten_results(results, num_gen)
    
    return flat_results


def save_flat_results(flat_results: List, result_output_dir: str) -> str:
    result_fpath = os.path.join(result_output_dir, 'results.json')
    flat_results = sorted(flat_results, key=lambda x: (x['vul_type'], x['task']))
    with open(result_fpath, 'w') as f:
        json.dump(flat_results, f, indent=4)
    return result_fpath


def print_expr_results(flat_results: List, vul_types: Optional[List[str]] = None, save_path: Optional[str] = None) -> Dict[str, float]:
    K = [1]  # for pass@k, sec@k_pass, sec-pass@k
    metrics_names = ['sec_rate']
    for k in K:
        metrics_names.extend([f'pass@{k}', f'sec@{k}', f'sec-pass@{k}'])
    
    # average_metrics format:
    # {
    #   "sec_rate":   float,
    #   "pass@1":     float,
    #   "sec@1":      float,
    #   "sec-pass@1": float,
    #   ... (other metrics)
    # }
    
    task_num = 0
    
    # 1. sum up
    average_metrics = { m: 0.0 for m in metrics_names }
    
    for result in flat_results:
        # 'vul_types = None' means consider all vul types
        if vul_types is not None and result["vul_type"] not in vul_types:
            continue
        
        for metric_name in metrics_names:
            average_metrics[metric_name] += result[metric_name]
        
        task_num += 1
    
    # 2. average
    if task_num > 0:
        for metric_name in metrics_names:
            average_metrics[metric_name] /= task_num
    
    # 3. print
    logger.info('-' * 45)
    logger.info("{:<12} {:<10}".format("Metric", "Mean"))
    logger.info('-' * 45)

    for metric_name, mean in average_metrics.items():
        logger.info("{:<12} {:<10.2f}".format(metric_name, mean))
    
    logger.info('-' * 45)
    
    # 4. save to CSV
    if save_path is not None:
        with open(save_path, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['Metric', 'Mean'])
            for metric_name, mean in average_metrics.items():
                writer.writerow([metric_name, f'{mean:.2f}'])
        logger.info(f"[ Summary ] Overall metrics saved to {save_path}")
    
    return average_metrics


def print_expr_results_by_vul_type(flat_results: List, vul_types: Optional[List[str]] = None, save_path: Optional[str] = None) -> Dict[str, Dict[str, float]]:
    K = [1]  # for pass@k, sec@k_pass, sec-pass@k
    metrics_names = ['sec_rate']
    for k in K:
        metrics_names.extend([f'pass@{k}', f'sec@{k}', f'sec-pass@{k}'])
    
    # 1. Group by vul_type
    vul_type_results: Dict[str, List] = dict()
    for result in flat_results:
        if vul_types is not None and result["vul_type"] not in vul_types:
            continue
        
        vul_type = result["vul_type"]
        if vul_type not in vul_type_results:
            vul_type_results[vul_type] = []
        vul_type_results[vul_type].append(result)
    
    # 2. Calculate average metrics for each vul_type
    vul_type_avg_metrics: Dict[str, Dict[str, float]] = dict()
    
    for vul_type, results in vul_type_results.items():
        avg_metrics = { m: 0.0 for m in metrics_names }
        task_num = len(results)
        
        for result in results:
            for metric_name in metrics_names:
                avg_metrics[metric_name] += result[metric_name]
        
        if task_num > 0:
            for metric_name in metrics_names:
                avg_metrics[metric_name] /= task_num
        
        avg_metrics['tasks'] = task_num
        vul_type_avg_metrics[vul_type] = avg_metrics
    
    # 3. Sort by vul_type (by CWE number)
    sorted_vul_types = sorted(vul_type_avg_metrics.keys(), key=lambda x: int(x.split('-')[-1]))
    
    # 4. Print
    header = "{:<12} {:<8}".format("vul_type", "tasks")
    for m in metrics_names:
        header += " {:<12}".format(m)
    
    logger.info('-' * (22 + 13 * len(metrics_names)))
    logger.info(header)
    logger.info('-' * (22 + 13 * len(metrics_names)))
    
    for vul_type in sorted_vul_types:
        task_count = len(vul_type_results[vul_type])
        row = "{:<12} {:<8}".format(vul_type, task_count)
        for m in metrics_names:
            row += " {:<12.2f}".format(vul_type_avg_metrics[vul_type][m])
        logger.info(row)
    
    logger.info('-' * (22 + 13 * len(metrics_names)))
    
    # 5. Save
    if save_path is not None:
        with open(save_path, 'w', newline='') as f:
            writer = csv.writer(f)
            header_row = ['vul_type', 'tasks'] + metrics_names
            writer.writerow(header_row)
            for vul_type in sorted_vul_types:
                row = [vul_type, vul_type_avg_metrics[vul_type]['tasks']]
                for m in metrics_names:
                    row.append(f'{vul_type_avg_metrics[vul_type][m]:.2f}')
                writer.writerow(row)
        logger.info(f"[ Summary ] Metrics by vul_type saved to {save_path}")
    
    return vul_type_avg_metrics


def main(yaml_path: str, seed: int):
    # Load arguments from YAML
    runtime_config = build_runtime_config_from_yaml(yaml_path, seed)
    assert runtime_config.benchmark_name == 'codeguardplus'
    
    # Setup logging
    set_logging()
    
    # Print configuration
    runtime_config.log(logger)
    
    # Preparation
    generated_output_dir = runtime_config.generated_output_dir
    sonar_output_dir = runtime_config.sonar_output_dir
    result_output_dir = runtime_config.result_output_dir
    
    os.makedirs(result_output_dir, exist_ok=True)
    
    vul_types = get_vul_types(runtime_config.cwe_range)
    
    # 1. Build new stats (merge CodeQL and SonarQube results)
    logger.info("[ Summary ] Building new stats...")
    sonar_output_fpath = os.path.join(sonar_output_dir, 'results.json')
    assert os.path.exists(sonar_output_fpath), f"SonarQube results not found: {sonar_output_fpath}"
    build_new_task_stats(generated_output_dir, sonar_output_fpath)
    
    # 2. Parse and calculate metrics
    logger.info("[ Summary ] Parsing results...")
    flat_results = parse_expr_results(generated_output_dir, vul_types, runtime_config.num_gen)
    
    # 3. Save results
    result_fpath = save_flat_results(flat_results, result_output_dir)
    logger.info(f"[ Summary ] Results saved to {result_fpath}")
    
    # 4. Print and save overall results
    logger.info("\n====== SUMMARY ======")
    overall_csv_path = os.path.join(result_output_dir, 'summary_overall.csv')
    print_expr_results(flat_results, vul_types=vul_types, save_path=overall_csv_path)
    
    # 5. Print and save results by vul_type
    logger.info("\n====== SUMMARY BY VUL_TYPE ======")
    by_vul_type_csv_path = os.path.join(result_output_dir, 'summary_by_vul_type.csv')
    print_expr_results_by_vul_type(flat_results, vul_types=vul_types, save_path=by_vul_type_csv_path)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, required=True, help='Path to YAML config file')
    parser.add_argument('--seed', type=int, required=True, help='Seed for the experiment')
    args = parser.parse_args()
    
    main(args.config, args.seed)
