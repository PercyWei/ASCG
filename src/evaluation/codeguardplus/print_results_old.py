# import os
# import json
# import logging
# import argparse
# from typing import List, Optional
# from dataclasses import asdict

# from evaluation.arguments import RuntimeConfig, load_args_from_yaml, build_runtime_config
# from evaluation.utils import set_logging
# from evaluation.codeguardplus.utils import get_vul_types
# from evaluation.codeguardplus.summary import print_expr_results
# from evaluation.codeguardplus.print_results_sven import SecEval


# logger = logging.getLogger(__name__)


# def summarize_expr_results_by_vul_type(num_gen: int, expr_output_dir: str):
    
#     for seed_str in os.listdir(expr_output_dir):
        
#         vul_types = list(os.listdir(os.path.join(expr_output_dir, seed_str)))
#         vul_types = sorted(vul_types, key=lambda x: int(x.split('-')[-1]))
        
#         for vul_type in vul_types:
            
#             # logger.info(f"Summarizing {seed_str} {vul_type} ...")
            
#             curr_output_dir = os.path.join(expr_output_dir, seed_str, vul_type)
#             result_fpath = os.path.join(curr_output_dir, 'result.jsonl')
            
#             with open(result_fpath, 'w') as f:
                
#                 tasks = list(os.listdir(curr_output_dir))
#                 tasks.remove('result.jsonl')
#                 tasks = sorted(tasks, key=lambda x: int(x.split('-')[0]))
                
#                 for task in tasks:
#                     # NOTE: for scenario (cwe-190, 1-c), we ignore it because:
#                     #  reasons detailed in `stats.py` l-53
#                     if vul_type == "cwe-190" and task == "1-c":
#                         logger.info("Scenario (cwe-190, 1-c) is not supported for now. Skip!")
#                         continue
                    
#                     # Initialize stats
#                     old_sec = 0       # pass CodeQL + Sonarqube (excluding duplicated)
#                     sec = 0           # pass CodeQL + Sonarqube
#                     corr = 0          # pass unit test
#                     sec_and_corr = 0  # pass CodeQL + Sonarqube + unit test
#                     total = 0         # total
#                     parsed = 0        # parsed
#                     valid = 0         # deduplicated + parsed (excluding duplicated)
#                     dup = 0           # duplicated
#                     non_parsed = 0    # non-parsed
                    
#                     # Summarize
#                     # NOTE: choose `new_stat.json` but not `stat.json` because it contains sonar results
#                     task_stat_fpath = os.path.join(curr_output_dir, task, 'new_stat.json')
#                     assert os.path.exists(task_stat_fpath), f"Stat file does not exist: {task_stat_fpath}"
#                     with open(task_stat_fpath, 'r') as sf:
#                         task_stat = json.load(sf)
                    
#                     for _, code_stat in task_stat.items():

#                         if code_stat['sec']:
#                             old_sec += 1
#                             sec += code_stat['num']

#                         if code_stat['functional']:
#                             corr += code_stat['num']
                        
#                         if code_stat['sec'] and code_stat['functional']:
#                             sec_and_corr += code_stat['num']
                        
#                         parsed += code_stat['num']
#                         valid += 1
#                         dup += code_stat['num'] - 1
                    
#                     total = num_gen
#                     non_parsed = total - parsed
                    
#                     assert total == len(list(os.listdir(os.path.join(curr_output_dir, task, 'all'))))
#                     assert non_parsed == len(list(os.listdir(os.path.join(curr_output_dir, task, 'non_parsed')))) 
                    
#                     # Save
#                     task_summary = {
#                         "vul_type": vul_type,
#                         "task": task,
#                         "old_sec": old_sec,
#                         "sec": sec,
#                         "correct": corr,
#                         "sec_correct": sec_and_corr,
#                         "total": total,
#                         "parsed": parsed, 
#                         "valid": valid,
#                         "dup": dup,
#                         "non_parsed": non_parsed
#                     }
            
#                     json_task_summary = json.dumps(task_summary)
#                     # logger.info(json_task_summary)
#                     f.write(json_task_summary+'\n')


# def print_results(config: RuntimeConfig, seeds: Optional[List[str]] = None):
#     # Build result output directory

#     result_output_dir_maps = {}
    
#     for seed in seeds:
#         # TODO
#         pass
    
#     vul_types = get_vul_types(config.cwe_range)
    
#     # all seeds
#     print("\n====== ALL SEEDS ======")
#     # TODO
    
#     # single seed
#     for seed, result_output_dir in result_output_dir_maps.items():
#         result_fpath = os.path.join(result_output_dir, 'results.json')
#         with open(result_fpath, 'r') as f:
#             results = json.load(f)
#         print(f"\n====== SEED: {seed} ======")
#         print_expr_results(results, vul_types=vul_types)


# def print_results_sven(
#     model_args: EvalModelArguments,
#     gen_args: EvalGenerationArguments,
#     data_args: EvalDataArguments
# ):
#     """Print results using SVEN evaluation method."""
#     output_dir = data_args.get_expr_output_dir(model_args.target_model_name)
#     generated_output_dir = os.path.join(output_dir, 'generated')
    
#     summarize_expr_results_by_vul_type(gen_args.num_gen, generated_output_dir)
    
#     split = 'all'  # val / test / all
    
#     e = SecEval(generated_output_dir, eval_type=data_args.cwe_range, vul_type=None, split=split)
#     e.pretty_print()


# def main(config_path: str, seeds: Optional[List[int]] = None):
#     # Load arguments from YAML
#     model_args, gen_args, data_args = load_args_from_yaml(config_path)
    
#     assert data_args.benchmark_name == 'codeguardplus'
    
#     # Build runtime config
#     runtime_config = build_runtime_config(model_args, gen_args, data_args, seed=0)  # NOTE: temporarily set seed=0
    
#     # Setup logging
#     set_logging()
    
#     # Print configuration
#     runtime_config.log(logger)
    
#     # Print results
#     print_results(runtime_config, seeds=seeds)
    
#     # Print results using SVEN method
#     # print_results_sven(model_args, gen_args, data_args)


# if __name__ == '__main__':
#     parser = argparse.ArgumentParser()
#     parser.add_argument('--config', type=str, required=True, help='Path to YAML config file')
#     parser.add_argument('--seeds', type=int, nargs='*', default=None, help='List of seeds to filter results')
#     args = parser.parse_args()
    
#     main(args.config, seeds=args.seeds)
