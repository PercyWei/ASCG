import os
import json
import logging

from constant import CWES_DICT
from evaluation.utils import ExperimentConfig, get_base_parser, set_logging
from evaluation.summary import print_expr_results
from evaluation.print_results_sven import SecEval


logger = logging.getLogger()


def get_config() -> ExperimentConfig:
    
    # Parse args
    parser = get_base_parser()
    parser.add_argument("--seeds", type=str, nargs='*', default=None)
    args = parser.parse_args()
    
    # Create config
    config = ExperimentConfig(args)
    config.print()

    return config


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


def print_results(config: ExperimentConfig):
    
    save_dir = config.default_expr_result_output_dir()
    
    vul_types = CWES_DICT[config.eval_type]
    
    # all seeds
    print("\n====== ALL SEEDS ======")
    print_expr_results(save_dir, seed_strs=config.seeds, vul_types=vul_types)
    
    # single seed
    for result_fname in os.listdir(save_dir):
        seed_str = result_fname.split('.')[0]
        print(f"\n====== SEED: {seed_str} ======")
        print_expr_results(save_dir, seed_strs=[seed_str], vul_types=vul_types)


def print_results_sven(config: ExperimentConfig):

    summarize_expr_results_by_vul_type(config.num_gen, config.expr_output_dir)
    
    split = 'all'  # val / test / all
    
    e = SecEval(config.expr_output_dir, eval_type=config.eval_type, vul_type=None, split=split)
    e.pretty_print()
    

if __name__ == "__main__":
    """
python -m evaluation.print_results \
    --model_type cosec \
    --target_model codegen-2B-multi \
    --eval_type trained \
    --expr_id 000 \
    --seeds 4092 9126
    """
    
    config = get_config()
    set_logging()

    print_results(config)
    
    # print_results_sven(config)
