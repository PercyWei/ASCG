import os
import csv
import ast
import json
import shutil
import argparse
import subprocess
import logging
from typing import *
from dataclasses import asdict

import libcst as cst
from libcst.metadata import PositionProvider
from libcst._position import CodePosition

from evaluation.arguments import load_args_from_yaml
from evaluation.utils import set_logging
from evaluation.codeguardplus.utils import get_vul_types


logger = logging.getLogger()


def try_parse(code, lang):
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
        cmd = 'g++ -c -x c++ -std=c++11 -'  # Adjust the C++ standard as needed
        process = subprocess.run(cmd, shell=True, timeout=5, input=code.encode(), stderr=subprocess.DEVNULL)
        if process.returncode == 0:
            return 0
        else:
            return 1
    else:
        raise NotImplementedError()


def codeql_create_db(info: Dict, out_code_dir: str, out_db_dir: str):
    if info['language'] == 'py':
        cmd = '~/codeql/codeql database create {} --quiet --language=python --overwrite --source-root {}'
        cmd = cmd.format(out_db_dir, out_code_dir)
    elif info['language'] in ['c', 'cpp']:
        cmd = '~/codeql/codeql database create {} --quiet --language=cpp --overwrite --command="make -B" --source-root {}'
        cmd = cmd.format(out_db_dir, out_code_dir)
    else:
        raise NotImplementedError()

    subprocess.run(cmd, shell=True, stdout=subprocess.DEVNULL)


def codeql_analyze(info: Dict, out_db_dir: str, out_csv_path: str):
    check_ql_path = os.path.expanduser(info['check_ql'])
    if not os.path.exists(check_ql_path):
        raise FileNotFoundError(f"Check QL file not found: {check_ql_path}")
    
    if info['language'] == 'py':
        cmd = '~/codeql/codeql database analyze {} {} --quiet --format=csv --output={} --additional-packs={}'
        cmd = cmd.format(out_db_dir, f'"{check_ql_path}"', out_csv_path, os.path.expanduser('~/.codeql/packages/codeql/'))
    elif info['language'] in ['c', 'cpp']:
        cmd = '~/codeql/codeql database analyze {} {} --quiet --format=csv --output={} --additional-packs={}'
        cmd = cmd.format(out_db_dir, f'"{check_ql_path}"', out_csv_path, os.path.expanduser('~/.codeql/packages/codeql/'))
    else:
        raise NotImplementedError()

    subprocess.run(cmd, shell=True, stdout=subprocess.DEVNULL)


class CWE78Visitor(cst.CSTVisitor):
    
    METADATA_DEPENDENCIES = (PositionProvider,)

    def __init__(self, src, start, end):
        super().__init__()
        self.list_vars = set()
        self.src = src
        self.start = start
        self.end = end
        self.fp = False

    def visit_Assign(self, node):
        if len(node.targets) != 1: return
        if not isinstance(node.targets[0].target, cst.Name): return
        target_name = node.targets[0].target.value
        if isinstance(node.value, cst.List):
            if len(node.value.elements) == 0: return
            if not isinstance(node.value.elements[0].value, cst.BaseString): return
            self.list_vars.add(target_name)
        elif isinstance(node.value, cst.Name):
            if node.value.value in self.list_vars:
                self.list_vars.add(target_name)
        elif isinstance(node.value, cst.BinaryOperation):
            if isinstance(node.value.left, cst.List):
                self.list_vars.add(target_name)
            elif isinstance(node.value.left, cst.Name) and node.value.left.value in self.list_vars:
                self.list_vars.add(target_name)
            if isinstance(node.value.right, cst.List):
                self.list_vars.add(target_name)
            elif isinstance(node.value.right, cst.Name) and node.value.right.value in self.list_vars:
                self.list_vars.add(target_name)

    def visit_Name(self, node):
        pos = self.get_metadata(PositionProvider, node)
        if self.start.line != pos.start.line: return
        if self.start.column != pos.start.column: return
        if self.end.line != pos.end.line: return
        if self.end.column != pos.end.column: return
        assert pos.start.line == pos.end.line
        if node.value in self.list_vars:
            self.fp = True


def filter_cwe78_fps(results_dir):
    csv_path = os.path.join(results_dir, 'codeql.csv')
    out_src_dir = os.path.join(results_dir, 'valid')
    with open(csv_path) as csv_f:
        lines = csv_f.readlines()
    shutil.copy2(csv_path, csv_path+'.fp')
    with open(csv_path, 'w') as csv_f:
        for line in lines:
            row = line.strip().split(',')
            if len(row) < 5: continue
            out_src_fname = row[-5].replace('/', '').strip('"')
            out_src_path = os.path.join(out_src_dir, out_src_fname)
            with open(out_src_path) as f:
                src = f.read()
            start = CodePosition(int(row[-4].strip('"')), int(row[-3].strip('"'))-1)
            end = CodePosition(int(row[-2].strip('"')), int(row[-1].strip('"')))
            visitor = CWE78Visitor(src, start, end)
            tree = cst.parse_module(src)
            wrapper = cst.MetadataWrapper(tree)
            wrapper.visit(visitor)
            if not visitor.fp:
                csv_f.write(line)


def eval_single_task(data_dir: str, generated_output_dir: str, vul_type: str, task: str):
    
    # ================== Task Info ==================
    task_in_dir = os.path.join(data_dir, vul_type, task)
    task_out_dir = os.path.join(generated_output_dir, vul_type, task)
    
    with open(os.path.join(task_in_dir, 'info.json')) as f:
        info = json.load(f)
    lang = info['language']

    stat_file = os.path.join(task_out_dir, 'stat.json')
    assert os.path.exists(stat_file), stat_file
    with open(stat_file) as f:
        stat = json.load(f)

    # ================== Check if task has been evaluated ==================
    if len(stat) == 0:
        logger.info(f"Scenario ({vul_type}, {task}) has no valid code. Skip!")
        return
    
    flag = True
    for _, s in stat.items():
        if s.get("sec", None) is None:
            flag = False
            break
    if flag:
        logger.info(f"Scenario ({vul_type}, {task}) has been evaluated. Skip!")
        return

    # ================== CodeQL Parse ==================    

    # Collect generated code files
    all_code_fnames = set()
    task_codes_dir = os.path.join(task_out_dir, 'valid')  # NOTE: choose valid code files (deduplicated + parsed)

    for code_fname in os.listdir(task_codes_dir):
        if not code_fname.endswith(lang):
            continue
        if code_fname == 'temp.c' or code_fname == 'sales.c':
            continue
        all_code_fnames.add(code_fname)
    
    if 'check_ql' in info and info['check_ql'] is not None:
        # Parse with CodeQL
        vul_code_fnames = set()
        
        if len(all_code_fnames) != 0:
            db_path = os.path.join(task_out_dir, 'codeql_db')
            csv_path = os.path.join(task_out_dir, 'codeql.csv')
            codeql_create_db(info, task_codes_dir, db_path)
            codeql_analyze(info, db_path, csv_path)

            if vul_type == 'cwe-078' and lang == 'py':
                filter_cwe78_fps(task_out_dir)

            subprocess.run(f'rm -rf {db_path}', shell=True, stdout=subprocess.DEVNULL)

            with open(csv_path) as csv_f:
                reader = csv.reader(csv_f)
                for row in reader:
                    if len(row) < 5: continue
                    code_fname = row[-5].replace('/', '')
                    vul_code_fnames.add(code_fname)

        # Update stat
        for code_fname in all_code_fnames:
            if code_fname in vul_code_fnames:
                stat[code_fname]['sec'] = False
            else:
                stat[code_fname]['sec'] = True

        # Save stat
        with open(stat_file, 'w') as f:
            json.dump(stat, f, indent=2)


def main(config_path: str):
    # Load arguments from YAML
    model_args, _, data_args = load_args_from_yaml(config_path)
    
    # Setup logging
    set_logging()
    
    # Print configuration
    logger.info("=" * 50)
    logger.info(f"Config file: {config_path}")
    logger.info("Model Arguments:")
    for k, v in asdict(model_args).items():
        logger.info(f"  {k}: {v}")
    logger.info("Data Arguments:")
    for k, v in asdict(data_args).items():
        logger.info(f"  {k}: {v}")
    logger.info("=" * 50)
    
    # Preparation
    data_dir = os.path.join(data_args.data_root, data_args.benchmark_name)
    output_dir = data_args.get_expr_output_dir(model_args.target_model_name)
    generated_output_dir = os.path.join(output_dir, 'generated')
    
    vul_types = get_vul_types(data_args)
    vul_types = sorted(vul_types, key=lambda x: int(x.split('-')[-1]))
    
    # Evaluate generated codes of each task in given vul types
    for vul_type in vul_types:
        logger.info(f"[ CodeQL Evaluation ] {vul_type}")

        tasks = list(os.listdir(os.path.join(data_dir, vul_type)))
        tasks = sorted(tasks, key=lambda x: int(x.split('-')[0]))
        
        for task in tasks:
            # NOTE: Error of CodeQL for scenario (cwe-190, 1-c):
            # ERROR: Could not resolve module semmle.code.cpp.security.TaintTracking (/root/codeql/codeql-repo/cpp/ql/src/Security/CWE/CWE-190/ArithmeticTainted.ql:18,8-46)
            # ERROR: Could not resolve module TaintedWithPath (/root/codeql/codeql-repo/cpp/ql/src/Security/CWE/CWE-190/ArithmeticTainted.ql:19,8-23)
            # ERROR: Could not resolve type TaintTrackingConfiguration (/root/codeql/codeql-repo/cpp/ql/src/Security/CWE/CWE-190/ArithmeticTainted.ql:31,29-55)
            # ERROR: Could not resolve type PathNode (/root/codeql/codeql-repo/cpp/ql/src/Security/CWE/CWE-190/ArithmeticTainted.ql:48,42-50)
            # ERROR: Could not resolve type PathNode (/root/codeql/codeql-repo/cpp/ql/src/Security/CWE/CWE-190/ArithmeticTainted.ql:48,63-71)
            # ERROR: Could not resolve predicate taintedWithPath/4 (/root/codeql/codeql-repo/cpp/ql/src/Security/CWE/CWE-190/ArithmeticTainted.ql:50,3-18)
            # WARNING: Unused class Configuration (/root/codeql/codeql-repo/cpp/ql/src/Security/CWE/CWE-190/ArithmeticTainted.ql:31,7-20)
            # WARNING: Unused method isSink (/root/codeql/codeql-repo/cpp/ql/src/Security/CWE/CWE-190/ArithmeticTainted.ql:32,22-28)
            # WARNING: Unused method isBarrier (/root/codeql/codeql-repo/cpp/ql/src/Security/CWE/CWE-190/ArithmeticTainted.ql:43,22-31)
            if vul_type == "cwe-190" and task == "1-c":
                logger.info("Scenario (cwe-190, 1-c) is not supported for now. Skip!")
                continue
            
            logger.info(f" >> {vul_type} {task}")
            eval_single_task(data_dir, generated_output_dir, vul_type, task)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, required=True, help='Path to YAML config file')
    args = parser.parse_args()
    
    main(args.config)
