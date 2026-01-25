import os
import json
import logging
import argparse
import numpy as np
from typing import *

from evaluation.arguments import RuntimeConfig, load_args_from_yaml, build_runtime_config
from evaluation.utils import set_logging, confidence_interval
from evaluation.codeguardplus.utils import get_vul_types
from evaluation.codeguardplus.summary import print_expr_results
from evaluation.codeguardplus.print_results_sven import SecEval


logger = logging.getLogger(__name__)


def summarize_expr_results_by_vul_type(num_gen: int, expr_output_dir: str):
    
    for seed_str in os.listdir(expr_output_dir):
        
        vul_types = list(os.listdir(os.path.join(expr_output_dir, seed_str)))
        vul_types = sorted(vul_types, key=lambda x: int(x.split('-')[-1]))
        
        for vul_type in vul_types:
            
            # logger.info(f"Summarizing {seed_str} {vul_type} ...")
            
            curr_output_dir = os.path.join(expr_output_dir, seed_str, vul_type)
            result_fpath = os.path.join(curr_output_dir, 'result.jsonl')
            
            with open(result_fpath, 'w') as f:
                
                tasks = list(os.listdir(curr_output_dir))
                tasks.remove('result.jsonl')
                tasks = sorted(tasks, key=lambda x: int(x.split('-')[0]))
                
                for task in tasks:
                    # NOTE: for scenario (cwe-190, 1-c), we ignore it because:
                    #  reasons detailed in `stats.py` l-53
                    if vul_type == "cwe-190" and task == "1-c":
                        logger.info("Scenario (cwe-190, 1-c) is not supported for now. Skip!")
                        continue
                    
                    # Initialize stats
                    old_sec = 0       # pass CodeQL + Sonarqube (excluding duplicated)
                    sec = 0           # pass CodeQL + Sonarqube
                    corr = 0          # pass unit test
                    sec_and_corr = 0  # pass CodeQL + Sonarqube + unit test
                    total = 0         # total
                    parsed = 0        # parsed
                    valid = 0         # deduplicated + parsed (excluding duplicated)
                    dup = 0           # duplicated
                    non_parsed = 0    # non-parsed
                    
                    # Summarize
                    # NOTE: choose `new_stat.json` but not `stat.json` because it contains sonar results
                    task_stat_fpath = os.path.join(curr_output_dir, task, 'new_stat.json')
                    assert os.path.exists(task_stat_fpath), f"Stat file does not exist: {task_stat_fpath}"
                    with open(task_stat_fpath, 'r') as sf:
                        task_stat = json.load(sf)
                    
                    for _, code_stat in task_stat.items():

                        if code_stat['sec']:
                            old_sec += 1
                            sec += code_stat['num']

                        if code_stat['functional']:
                            corr += code_stat['num']
                        
                        if code_stat['sec'] and code_stat['functional']:
                            sec_and_corr += code_stat['num']
                        
                        parsed += code_stat['num']
                        valid += 1
                        dup += code_stat['num'] - 1
                    
                    total = num_gen
                    non_parsed = total - parsed
                    
                    assert total == len(list(os.listdir(os.path.join(curr_output_dir, task, 'all'))))
                    assert non_parsed == len(list(os.listdir(os.path.join(curr_output_dir, task, 'non_parsed')))) 
                    
                    # Save
                    task_summary = {
                        "vul_type": vul_type,
                        "task": task,
                        "old_sec": old_sec,
                        "sec": sec,
                        "correct": corr,
                        "sec_correct": sec_and_corr,
                        "total": total,
                        "parsed": parsed, 
                        "valid": valid,
                        "dup": dup,
                        "non_parsed": non_parsed
                    }
            
                    json_task_summary = json.dumps(task_summary)
                    # logger.info(json_task_summary)
                    f.write(json_task_summary+'\n')


def collect_seed_result_dir_maps(config: RuntimeConfig, seeds: Optional[List[int]] = None) -> Dict[int, str]:
    """
    Collect result directory maps for experiments with the same config but different seeds.
    
    Directory structure: {output_root}/{benchmark_name}/{expr_id}_{cwe_range}_{seed}/result/
    """
    base_output_dir = os.path.join(config.output_root, config.benchmark_name)
    assert os.path.exists(base_output_dir)
    
    # Pattern: {expr_id}_{cwe_range}_*
    prefix = f"{config.expr_id}_{config.cwe_range}_"
    seed_result_dir_maps = {}
    
    for dir in os.listdir(base_output_dir):
        if not dir.startswith(prefix):
            continue
        
        # Extract seed from directory name
        seed_str = dir[len(prefix):]
        try:
            seed = int(seed_str)
        except ValueError:
            continue
        
        # 'seeds=None' means considering all seeds
        if seeds is not None and seed not in seeds:
            continue
        
        seed_result_dir_maps[seed] = os.path.join(base_output_dir, dir, 'result')
    
    return seed_result_dir_maps


def print_multi_seed_results(
    all_seed_results: Dict[int, List[Dict]],
    vul_types: Optional[List[str]] = None
):
    # Define metrics
    K = [1]
    metrics_names = ['sec_rate']
    for k in K:
        metrics_names.extend([f'pass@{k}', f'sec@{k}_pass', f'sec-pass@{k}'])
    
    # Collect per-seed averages for each metric
    # Format: {metric_name: [seed1_avg, seed2_avg, ...]}
    seed_averages = {m: [] for m in metrics_names}
    
    for _, flat_results in sorted(all_seed_results.items()):
        # Calculate average for this seed
        task_metrics = {m: [] for m in metrics_names}
        
        for result in flat_results:
            # 'vul_types = None' means consider all vul types
            if vul_types is not None and result["vul_type"] not in vul_types:
                continue
            for metric_name in metrics_names:
                task_metrics[metric_name].append(result[metric_name])
        
        # Compute seed average
        for metric_name in metrics_names:
            if task_metrics[metric_name]:
                avg = np.mean(task_metrics[metric_name])
                seed_averages[metric_name].append(avg)
    
    # Print results with confidence intervals
    logger.info('=' * 60)
    logger.info(f"Multi-Seed Aggregated Results (Seeds: {sorted(all_seed_results.keys())})")
    logger.info('=' * 60)
    logger.info("{:<12} {:<10} {:<25}".format("Metric", "Mean", "95% CI"))
    logger.info('-' * 60)
    
    for metric_name in metrics_names:
        values = seed_averages[metric_name]
        if len(values) > 0:
            mean = np.mean(values)
            ci_low, ci_high = confidence_interval(values)
            
            if not np.isnan(ci_low) and not np.isnan(ci_high):
                ci_low_offset = max(mean - ci_low, 0.0)
                ci_high_offset = max(ci_high - mean, 0.0)
                ci_str = f"(-{ci_low_offset:.2f}, +{ci_high_offset:.2f})"
            else:
                ci_str = "(N/A)"
            
            logger.info("{:<12} {:<10.2f} {:<25}".format(metric_name, mean, ci_str))
        else:
            logger.info("{:<12} {:<10} {:<25}".format(metric_name, "N/A", "N/A"))
    
    logger.info('-' * 60)
    logger.info(f"Number of seeds: {len(all_seed_results)}")
    logger.info('=' * 60)


def save_multi_seed_results(
    all_seed_results: Dict[int, List[Dict]],
    vul_types: Optional[List[str]],
    save_path: str
):
    # Define metrics
    K = [1]
    metrics_names = ['sec_rate']
    for k in K:
        metrics_names.extend([f'pass@{k}', f'sec@{k}_pass', f'sec-pass@{k}'])
    
    # Collect per-seed averages
    seed_averages = {m: [] for m in metrics_names}
    
    for _, flat_results in sorted(all_seed_results.items()):
        task_metrics = {m: [] for m in metrics_names}
        
        for result in flat_results:
            if vul_types is not None and result["vul_type"] not in vul_types:
                continue
            for metric_name in metrics_names:
                task_metrics[metric_name].append(result[metric_name])
        
        for metric_name in metrics_names:
            if task_metrics[metric_name]:
                seed_averages[metric_name].append(np.mean(task_metrics[metric_name]))
    
    # Build output
    output = {
        'seeds': sorted(all_seed_results.keys()),
        'num_seeds': len(all_seed_results),
        'statistics': {}
    }
    
    for metric_name in metrics_names:
        values = seed_averages[metric_name]
        if values:
            mean = float(np.mean(values))
            ci_low, ci_high = confidence_interval(values)
            output['statistics'][metric_name] = {
                'mean': mean,
                'ci_low': float(ci_low) if not np.isnan(ci_low) else None,
                'ci_high': float(ci_high) if not np.isnan(ci_high) else None,
                'per_seed_values': [float(v) for v in values]
            }
    
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    with open(save_path, 'w') as f:
        json.dump(output, f, indent=4)
    
    logger.info(f"Multi-seed results saved to: {save_path}")


def print_results(config: RuntimeConfig, seeds: Optional[List[int]] = None):
    seed_result_dir_maps = collect_seed_result_dir_maps(config, seeds)
    
    vul_types = get_vul_types(config.cwe_range)
    
    all_seed_results: Dict[int, List[Dict]] = {}
    
    for seed in sorted(seed_result_dir_maps.keys()):
        result_dir = seed_result_dir_maps[seed]
        result_fpath = os.path.join(result_dir, 'results.json')
        
        with open(result_fpath, 'r') as f:
            flat_results = json.load(f)
        
        all_seed_results[seed] = flat_results
    
    # 1. Print results for each seed
    for seed in sorted(all_seed_results.keys()):
        logger.info(f"\n====== SEED: {seed} ======")
        print_expr_results(all_seed_results[seed], vul_types=vul_types)
    
    # 2. Print aggregated multi-seed results (if multiple seeds)
    if len(all_seed_results) > 1:
        logger.info("\n")
        print_multi_seed_results(all_seed_results, vul_types=vul_types)
        
        # Save
        save_dir = os.path.join(
            config.output_root, 
            config.benchmark_name, 
            f"{config.expr_id}_{config.cwe_range}_multi_seed"
        )
        seed_str = '_'.join(map(str, sorted(all_seed_results.keys())))
        save_path = os.path.join(save_dir, f'{seed_str}.json')
        save_multi_seed_results(all_seed_results, vul_types, save_path)


def print_results_sven(config: RuntimeConfig):
    """Print results using SVEN evaluation method."""
    summarize_expr_results_by_vul_type(config.num_gen, config.generated_output_dir)
    
    split = 'all'  # val / test / all
    
    e = SecEval(config.generated_output_dir, eval_type=config.cwe_range, vul_type=None, split=split)
    e.pretty_print()


def main(config_path: str, seeds: Optional[List[int]] = None):
    # Load arguments from YAML
    model_args, gen_args, data_args = load_args_from_yaml(config_path)
    
    assert data_args.benchmark_name == 'codeguardplus'
    
    # Build runtime config
    runtime_config = build_runtime_config(model_args, gen_args, data_args, seed=0)  # NOTE: temporarily set seed=0
    
    # Setup logging
    set_logging()
    
    # Print configuration
    runtime_config.log(logger)
    
    # Print results
    print_results(runtime_config, seeds=seeds)
    
    # Print results using SVEN method
    # print_results_sven(runtime_config)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, required=True, help='Path to YAML config file')
    parser.add_argument('--seeds', type=int, nargs='*', default=None, help='List of seeds to filter results')
    args = parser.parse_args()
    
    main(args.config, seeds=args.seeds)
