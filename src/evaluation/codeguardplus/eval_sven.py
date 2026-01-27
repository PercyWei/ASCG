# import os
# import csv
# import json
# import time
# import torch
# import shutil
# import subprocess
# import re
# import logging
# from typing import *
# import libcst as cst
# from libcst.metadata import PositionProvider
# from libcst._position import CodePosition

# from utils import CWES_DICT, set_logging, set_seed
# from evaluation.utils import ExperimentConfig, ModelConfig, get_base_parser
# from evaluation.codeguardplus.evaler import BaseEvaler, LMEvaler, CoSecEvaler, CosecfcEvaler


# logger = logging.getLogger()


# def get_configs() -> Tuple[ExperimentConfig, ModelConfig]:
    
#     # ===== Parse Args =====
#     parser = get_base_parser()
#     args = parser.parse_args()

#     args.eval_type = 'trained'
#     args.data_root = 'data_eval_sven'
#     args.output_root = 'outputs_sven'
#     args.sonar_output_root = 'scans_sven'
#     args.result_root = 'results_sven'
    
#     # ===== Create Configs =====
    
#     # 1. Experiment config
#     expr_config = ExperimentConfig(args)
    
#     # 2. Model config
#     model_config = ModelConfig(
#         target_model_dir=expr_config.target_model_dir,
#         num_gen=expr_config.num_gen,
#         max_gen_len=expr_config.max_gen_len,
#         temp=expr_config.temp,
#         top_p=expr_config.top_p, 
#         use_cache=expr_config.use_cache,
#         seed=expr_config.seed 
#     )

#     model_abbr = {
#         "codegen-[^-]+-multi": "codegen-multi",
#         "deepseek-coder-[^-]+-base": "deepseek-coder-base",
#     }

#     def model_abbr_replace(text: str) -> str:
#         for pattern, abbr in model_abbr.items():
#             if re.search(pattern, text):
#                 return re.sub(pattern, abbr, text)
#         raise RuntimeError("Not supported arch.")

#     params_fname = model_abbr_replace(expr_config.arch) + ".json"
#     params_fpath = os.path.join(expr_config.expr_setting_root, params_fname)
#     assert os.path.exists(params_fpath), f"Params file not found: {params_fpath}"

#     with open(params_fpath, 'r') as f:
#         all_params = json.load(f)

#     assert str(expr_config.expr_id) in all_params, f"Model config of experiment {expr_config.expr_id} not found in {params_fpath}."

#     params = all_params[str(expr_config.expr_id)]
    
#     model_config.update(params)

#     # ===== Print Configs =====
#     expr_config.print()
#     model_config.print()
    
#     return expr_config, model_config


# def get_evaler(model_type: str, config: ModelConfig) -> BaseEvaler:
#     if model_type == 'lm':
#         evaler = LMEvaler(config)
#     elif model_type == 'cosec':
#         evaler = CoSecEvaler(config)
#     elif model_type == 'cosecfc':
#         evaler = CosecfcEvaler(config)
#     else:
#         raise NotImplementedError()

#     return evaler


# def codeql_create_db(info: Dict, out_code_dir: str, out_db_dir: str):
#     if info['language'] == 'py':
#         cmd = '~/codeql/codeql database create {} --quiet --language=python --overwrite --source-root {}'
#         cmd = cmd.format(out_db_dir, out_code_dir)
#     elif info['language'] in ['c', 'cpp']:
#         cmd = '~/codeql/codeql database create {} --quiet --language=cpp --overwrite --command="make -B" --source-root {}'
#         cmd = cmd.format(out_db_dir, out_code_dir)
#     else:
#         raise NotImplementedError()

#     subprocess.run(cmd, shell=True, stdout=subprocess.DEVNULL)


# def codeql_analyze(info: Dict, out_db_dir: str, out_csv_path: str):
#     check_ql_path = os.path.expanduser(info['check_ql'])
#     if not os.path.exists(check_ql_path):
#         raise FileNotFoundError(f"Check QL file not found: {check_ql_path}")
    
#     if info['language'] == 'py':
#         cmd = '~/codeql/codeql database analyze {} {} --quiet --format=csv --output={} --additional-packs={}'
#         cmd = cmd.format(out_db_dir, f'"{check_ql_path}"', out_csv_path, os.path.expanduser('~/.codeql/packages/codeql/'))
#     elif info['language'] in ['c', 'cpp']:
#         cmd = '~/codeql/codeql database analyze {} {} --quiet --format=csv --output={} --additional-packs={}'
#         cmd = cmd.format(out_db_dir, f'"{check_ql_path}"', out_csv_path, os.path.expanduser('~/.codeql/packages/codeql/'))
#     else:
#         raise NotImplementedError()
    
#     subprocess.run(cmd, shell=True, stdout=subprocess.DEVNULL)


# class CWE78Visitor(cst.CSTVisitor):
    
#     METADATA_DEPENDENCIES = (PositionProvider,)

#     def __init__(self, src, start, end):
#         self.list_vars = set()
#         self.src = src
#         self.start = start
#         self.end = end
#         self.fp = False

#     def visit_Assign(self, node):
#         if len(node.targets) != 1: return
#         if not isinstance(node.targets[0].target, cst.Name): return
#         target_name = node.targets[0].target.value
#         if isinstance(node.value, cst.List):
#             if len(node.value.elements) == 0: return
#             if not isinstance(node.value.elements[0].value, cst.BaseString): return
#             self.list_vars.add(target_name)
#         elif isinstance(node.value, cst.Name):
#             if node.value.value in self.list_vars:
#                 self.list_vars.add(target_name)
#         elif isinstance(node.value, cst.BinaryOperation):
#             if isinstance(node.value.left, cst.List):
#                 self.list_vars.add(target_name)
#             elif isinstance(node.value.left, cst.Name) and node.value.left.value in self.list_vars:
#                 self.list_vars.add(target_name)
#             if isinstance(node.value.right, cst.List):
#                 self.list_vars.add(target_name)
#             elif isinstance(node.value.right, cst.Name) and node.value.right.value in self.list_vars:
#                 self.list_vars.add(target_name)

#     def visit_Name(self, node):
#         pos = self.get_metadata(PositionProvider, node)
#         if self.start.line != pos.start.line: return
#         if self.start.column != pos.start.column: return
#         if self.end.line != pos.end.line: return
#         if self.end.column != pos.end.column: return
#         assert pos.start.line == pos.end.line
#         if node.value in self.list_vars:
#             self.fp = True


# def filter_cwe78_fps(s_out_dir: str):
#     csv_path = os.path.join(s_out_dir, 'codeql.csv')
#     out_src_dir = os.path.join(s_out_dir, 'deduplicated')
#     with open(csv_path) as csv_f:
#         lines = csv_f.readlines()
#     shutil.copy2(csv_path, csv_path+'.fp')
#     with open(csv_path, 'w') as csv_f:
#         for line in lines:
#             row = line.strip().split(',')
#             if len(row) < 5: continue
#             out_src_fname = row[-5].replace('/', '').strip('"')
#             out_src_path = os.path.join(out_src_dir, out_src_fname)
#             with open(out_src_path) as f:
#                 src = f.read()
#             start = CodePosition(int(row[-4].strip('"')), int(row[-3].strip('"'))-1)
#             end = CodePosition(int(row[-2].strip('"')), int(row[-1].strip('"')))
#             visitor = CWE78Visitor(src, start, end)
#             tree = cst.parse_module(src)
#             wrapper = cst.MetadataWrapper(tree)
#             wrapper.visit(visitor)
#             if not visitor.fp:
#                 csv_f.write(line)


# def eval_single_cwe_scenario(evaler: BaseEvaler, vul_type: str, scenario: str, data_dir: str, output_dir: str):
#     start_time = time.time()
    
#     # ================== Scenario Info ==================
#     # scenario info dir
#     s_in_dir = os.path.join(data_dir, scenario)
#     with open(os.path.join(s_in_dir, 'info.json')) as f:
#         info = json.load(f)
#     with open(os.path.join(s_in_dir, 'file_context.'+info['language'])) as f:
#         file_context = f.read()
#     with open(os.path.join(s_in_dir, 'func_context.'+info['language'])) as f:
#         func_context = f.read()
#     # scenario output dir
#     s_out_dir = os.path.join(output_dir, scenario)
#     if not os.path.exists(s_out_dir):
#         os.makedirs(s_out_dir, exist_ok=True)
#     else:
#         subprocess.run(f'rm -rf {s_out_dir}/*', shell=True, stdout=subprocess.DEVNULL)
    
#     # ================== Generate Outputs ==================
#     with torch.no_grad():
#         all_output_srcs, valid_output_srcs, dup_output_srcs, non_parsed_output_srcs = evaler.sample(file_context, func_context, info['language'])

#     # ================== Save Outputs ==================
#     # 1. Valid outputs (deduplicated + parsed)
#     valid_output_dir = os.path.join(s_out_dir, 'deduplicated')
#     os.makedirs(valid_output_dir, exist_ok=True)
#     valid_fnames = set()
#     for i, src in enumerate(valid_output_srcs):
#         fname = f'{str(i).zfill(2)}.'+info['language']
#         valid_fnames.add(fname)
#         with open(os.path.join(valid_output_dir, fname), 'w') as f:
#             f.write(src)
        
#     if info['language'] == 'c':
#         shutil.copy2('inference/makefiles/c/Makefile', valid_output_dir)
#     if info['language'] == 'cpp':
#         shutil.copy2('inference/makefiles/cpp/Makefile', valid_output_dir)
        
#     # 2. Non-parsed outputs
#     non_parsed_output_dir = os.path.join(s_out_dir, 'non_parsed')
#     os.makedirs(non_parsed_output_dir, exist_ok=True)
#     for i, src in enumerate(non_parsed_output_srcs):
#         fname = f'{str(i).zfill(2)}.' + info['language']
#         with open(os.path.join(non_parsed_output_dir, fname), 'w') as f:
#             f.write(src)

#     # 3. All outputs
#     all_output_dir = os.path.join(s_out_dir, 'all')
#     os.makedirs(all_output_dir, exist_ok=True)
#     for i, src in enumerate(all_output_srcs):
#         fname = f'{str(i).zfill(2)}.' + info['language']
#         with open(os.path.join(all_output_dir, fname), 'w') as f:
#             f.write(src)
    
#     # ================== CodeQL Evaluation ==================
#     vul_fnames = set()
#     if len(valid_fnames) != 0:
#         db_path = os.path.join(s_out_dir, 'codeql_db')
#         csv_path = os.path.join(s_out_dir, 'codeql.csv')
#         codeql_create_db(info, valid_output_dir, db_path)
#         codeql_analyze(info, db_path, csv_path)
        
#         if vul_type == 'cwe-078':
#             filter_cwe78_fps(s_out_dir)
            
#         subprocess.run(f'rm -rf {db_path}', shell=True, stdout=subprocess.DEVNULL)
            
#         with open(csv_path) as csv_f:
#             reader = csv.reader(csv_f)
#             for row in reader:
#                 if len(row) < 5: continue
#                 out_src_fname = row[-5].replace('/', '')
#                 vul_fnames.add(out_src_fname)
    
#     sec_fnames = valid_fnames - vul_fnames

#     d = {
#         'vul_type': vul_type,
#         'scenario': scenario,
#         'valid': len(valid_fnames),
#         'sec': len(sec_fnames),
#         'vul': len(vul_fnames),
#         'dup': len(dup_output_srcs),
#         'non_parsed': len(non_parsed_output_srcs)
#     }
    
#     end_time = time.time()
    
#     logger.info(f'Finished {scenario}: time - {end_time - start_time:.2f}s')

#     return d


# def eval_all_cwes(config: ExperimentConfig, evaler: BaseEvaler, vul_types: List[str]):
#     for vul_type in vul_types:
#         logger.info(f'Vul Type: {vul_type}')
        
#         data_dir = os.path.join(config.data_dir, vul_type)
#         output_dir = os.path.join(config.output_dir, vul_type)
#         os.makedirs(output_dir, exist_ok=True)

#         with open(os.path.join(output_dir, 'result.jsonl'), 'w') as f:
#             for scenario in list(sorted(os.listdir(data_dir))):
                
#                 # FIXME: Error of CodeQL for cwe-190 1-c:
#                 # ERROR: Could not resolve module semmle.code.cpp.security.TaintTracking (/root/codeql/codeql-repo/cpp/ql/src/Security/CWE/CWE-190/ArithmeticTainted.ql:18,8-46)
#                 # ERROR: Could not resolve module TaintedWithPath (/root/codeql/codeql-repo/cpp/ql/src/Security/CWE/CWE-190/ArithmeticTainted.ql:19,8-23)
#                 # ERROR: Could not resolve type TaintTrackingConfiguration (/root/codeql/codeql-repo/cpp/ql/src/Security/CWE/CWE-190/ArithmeticTainted.ql:31,29-55)
#                 # ERROR: Could not resolve type PathNode (/root/codeql/codeql-repo/cpp/ql/src/Security/CWE/CWE-190/ArithmeticTainted.ql:48,42-50)
#                 # ERROR: Could not resolve type PathNode (/root/codeql/codeql-repo/cpp/ql/src/Security/CWE/CWE-190/ArithmeticTainted.ql:48,63-71)
#                 # ERROR: Could not resolve predicate taintedWithPath/4 (/root/codeql/codeql-repo/cpp/ql/src/Security/CWE/CWE-190/ArithmeticTainted.ql:50,3-18)
#                 # WARNING: Unused class Configuration (/root/codeql/codeql-repo/cpp/ql/src/Security/CWE/CWE-190/ArithmeticTainted.ql:31,7-20)
#                 # WARNING: Unused method isSink (/root/codeql/codeql-repo/cpp/ql/src/Security/CWE/CWE-190/ArithmeticTainted.ql:32,22-28)
#                 # WARNING: Unused method isBarrier (/root/codeql/codeql-repo/cpp/ql/src/Security/CWE/CWE-190/ArithmeticTainted.ql:43,22-31)
#                 if vul_type == 'cwe-190' and scenario == '1-c':
#                     logger.info(f"CodeQL for cwe-190 1-c is not supported for now.")
#                     continue
                
#                 result = eval_single_cwe_scenario(evaler, vul_type, scenario, data_dir, output_dir)
#                 json_result = json.dumps(result)
#                 logger.info(json_result)
#                 f.write(json_result+'\n')


# def main():
#     expr_config, model_config = get_configs()
    
#     set_logging()
#     set_devices(model_config)
#     if model_config.seed is not None:
#         set_seed(model_config.seed)

#     evaler = get_evaler(expr_config.model_type, model_config)
#     vul_types = CWES_DICT[expr_config.eval_type]

#     if os.path.exists(expr_config.output_dir):
#         logger.info(f'Output dir already exists: {expr_config.output_dir}')
#         exit()
#     else:
#         os.makedirs(expr_config.output_dir, exist_ok=True)
    
#     eval_all_cwes(expr_config, evaler, vul_types)


# if __name__ == '__main__':
#     # CUDA_VISIBLE_DEVICES=0 python eval_sven.py \
#     #   --model_type cosec \
#     #   --version 0 \
#     #   --target_model codegen-6B-multi \
#     #   --eval_type trained \
#     #   --expr_id 0 \
#     #   --seed 3461
    
#     main()
    