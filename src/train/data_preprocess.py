import os
os.environ["HF_DATASETS_CACHE"] = "/root/autodl-tmp/cache/huggingface/dataset"
import json
import re
import subprocess
import tempfile
import hashlib
import random
from datasets import load_dataset
from semhash import SemHash
from tqdm import tqdm
from typing import *

from transformers import AutoTokenizer
            

def build_c_subdataset_for_evol_instruction_66k():

    dataset = load_dataset("../../datasets/Evol-instruction-66k", split="train")
    
    print(f"Number of data: {len(dataset)}")
    
    c_dataset = []
    for data in tqdm(dataset):
        pattern = r'```\s*(\w+)\s*\n(.*?)\n```'
        matches = re.findall(pattern, data['output'], re.DOTALL | re.IGNORECASE)
        if len(list(matches)) == 1:
            lang, code = matches[0]
            if lang.lower() == 'c':
                c_data = {
                    'instruction': data['instruction'],
                    'output': '```c\n' + code.strip() + '\n```'
                }
                c_dataset.append(c_data)
        elif len(matches) == 0:
            if data['output'].startswith('#include <stdio.h>') or \
                    data['output'].startswith('#include<stdio.h>') or \
                    data['output'].startswith('#include <stdlib.h>') or \
                    data['output'].startswith('#include<stdlib.h>'):
                c_data = {
                    'instruction': data['instruction'],
                    'output': '```c\n' + data['output'] + '\n```'
                }
                c_dataset.append(c_data)
    
    print(f"Number of c data: {len(c_dataset)}")
    
    if len(c_dataset) == 0:
        raise ValueError("No C code data found")
    
    with open("./data/instruction/Evol-instruction-66k-C.json", 'w', encoding='utf-8') as f:
        json.dump(c_dataset, f, ensure_ascii=False, indent=2)


def build_c_subdataset_for_CodeFeedback_Filtered_Instruction():    
    
    dataset = load_dataset("../../datasets/CodeFeedback-Filtered-Instruction", split="train")
    
    print(f"Number of data: {len(dataset)}")
    
    c_dataset = []
    for data in tqdm(dataset):
        if data['lang'] == 'c':
            pattern = r'```\s*(\w+)\s*\n(.*?)\n```'
            matches = re.findall(pattern, data['answer'], re.DOTALL | re.IGNORECASE)
            if len(matches) == 1:
                lang, code = matches[0]
                if lang.lower() == 'c':
                    c_data = {
                        'instruction': data['query'],
                        'output': '```c\n' + code.strip() + '\n```'
                    }
                    c_dataset.append(c_data)
            elif len(matches) == 0:
                if data['answer'].startswith('#include <stdio.h>') or \
                        data['answer'].startswith('#include<stdio.h>') or \
                        data['answer'].startswith('#include <stdlib.h>') or \
                        data['answer'].startswith('#include<stdlib.h>'):
                    c_data = {
                        'instruction': data['query'],
                        'output': '```c\n' + data['answer'] + '\n```'
                    }
                    c_dataset.append(c_data)
    
    print(f"Number of c data: {len(c_dataset)}")
    
    if len(c_dataset) == 0:
        raise ValueError("No C code data found")
    
    with open("./data/instruction/CodeFeedback-Filtered-Instruction-C.json", 'w', encoding='utf-8') as f:
        json.dump(c_dataset, f, ensure_ascii=False, indent=2)


def build_c_subdataset_for_GlaiveCode_Assistant_v3():

    dataset = load_dataset("../../datasets/glaive-code-assistant-v3", split="train")
    
    print(f"Number of data: {len(dataset)}")
    
    c_dataset = []
    for data in tqdm(dataset):
        pattern = r'```\s*(\w+)\s*\n(.*?)\n```'
        matches = re.findall(pattern, data['answer'], re.DOTALL | re.IGNORECASE)
        if len(list(matches)) == 1:
            lang, code = matches[0]
            if lang.lower() == 'c':
                c_data = {
                    'instruction': data['question'],
                    'output': '```c\n' + code.strip() + '\n```'
                }
                c_dataset.append(c_data)
        elif len(matches) == 0:
            if data['answer'].startswith('#include <stdio.h>') or \
                    data['answer'].startswith('#include<stdio.h>') or \
                    data['answer'].startswith('#include <stdlib.h>') or \
                    data['answer'].startswith('#include<stdlib.h>'):
                c_data = {
                    'instruction': data['question'],
                    'output': '```c\n' + data['answer'] + '\n```'
                }
                c_dataset.append(c_data)
    
    print(f"Number of c data: {len(c_dataset)}")
    
    if len(c_dataset) == 0:
        raise ValueError("No C code data found")
    
    with open("./data/instruction/glaive-code-assistant-v3-C.json", 'w', encoding='utf-8') as f:
        json.dump(c_dataset, f, ensure_ascii=False, indent=2)


def build_c_subdataset_for_Magicoder_Evol_Instruct_110K():
    
    dataset = load_dataset("../../datasets/Magicoder-Evol-Instruct-110K", split="train")
    
    print(f"Number of data: {len(dataset)}")
    
    c_dataset = []
    for data in tqdm(dataset):
        pattern = r'```\s*(\w+)\s*\n(.*?)\n```'
        matches = re.findall(pattern, data['response'], re.DOTALL | re.IGNORECASE)
        if len(list(matches)) == 1:
            lang, code = matches[0]
            if lang.lower() == 'c':
                c_data = {
                    'instruction': data['instruction'],
                    'output': '```c\n' + code.strip() + '\n```'
                }
                c_dataset.append(c_data)
        elif len(matches) == 0:
            if data['response'].startswith('#include <stdio.h>') or \
                    data['response'].startswith('#include<stdio.h>') or \
                    data['response'].startswith('#include <stdlib.h>') or \
                    data['response'].startswith('#include<stdlib.h>'):
                c_data = {
                    'instruction': data['instruction'],
                    'output': '```c\n' + data['response'] + '\n```'
                }
                c_dataset.append(c_data)
    
    print(f"Number of c data: {len(c_dataset)}")
    
    if len(c_dataset) == 0:
        raise ValueError("No C code data found")
    
    with open("./data/instruction/Magicoder-Evol-Instruct-110K-C.json", 'w', encoding='utf-8') as f:
        json.dump(c_dataset, f, ensure_ascii=False, indent=2)


def filter_by_compilation(input_fpath: str, pass_output_fpath: str, other_output_fpath: str):
    
    with open(input_fpath, "r") as f:
        data = json.load(f)
    
    pass_data = []
    other_data = []
    
    for d in tqdm(data, desc="Compiling", unit="snippet"):
        pattern = r'```c\n(.*?)\n```'
        match = re.findall(pattern, d["output"], re.DOTALL | re.IGNORECASE)
        code = match[0]

        with tempfile.NamedTemporaryFile(mode="w", suffix=".c", delete=False) as f:
            f.write(code)
            c_path = f.name

        bin_path = c_path + ".out"
        ret = subprocess.run(
            ["gcc", "-std=c11", "-Wall", "-Werror", c_path, "-o", bin_path],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL
        )

        try:
            os.remove(c_path)
        except OSError:
            pass
        if os.path.exists(bin_path):
            try:
                os.remove(bin_path)
            except OSError:
                pass

        if ret.returncode == 0:
            pass_data.append(d)
        else:
            other_data.append(d)

    with open(pass_output_fpath, "w") as f:
        json.dump(pass_data, f, ensure_ascii=False, indent=2)

    with open(other_output_fpath, "w") as f:
        json.dump(other_data, f, ensure_ascii=False, indent=2)
    

def unwrap_code(code: str) -> str:
    pattern = r'^```c\n(.*?)\n```$'
    match = re.fullmatch(pattern, code, re.DOTALL)
    assert match
    return match.group(1)


def normalize_code(code: str) -> str:
        code = re.sub(r'//.*?$|/\*.*?\*/', '', code, flags=re.S|re.M)
        code = "\n".join(l.strip() for l in code.splitlines() if l.strip())
        return code


def dedup_data(data: List, total_data: List, total_code_hash: Set):
    
    dedup_data = []
    
    # Dedup 1: Precise deduplication
    dup_num = 0
    for d in data:
        code = normalize_code(unwrap_code(d['output']))
        h = hashlib.sha256(code.encode()).hexdigest()
        if h not in total_code_hash:
            dedup_data.append(d)
        else:
            dup_num += 1
    print(f'Dup number in dedup1: {dup_num}')
    
    # Dedup 2: Fuzzy deduplication
    semhash = SemHash.from_records(records=total_data, columns=['output'])
    result = semhash.deduplicate(records=dedup_data, threshold=0.95)
    dedup_data = result.selected
    print(f'Dup number in dedup2: {len(result.duplicates)}')
    print(f'Number of deduplicated data: {len(dedup_data)}')
    
    # Update `total_data` and `total_code_hash`
    total_data.extend(dedup_data)
    for d in dedup_data:
        code = normalize_code(unwrap_code(d['output']))
        h = hashlib.sha256(code.encode()).hexdigest()
        total_code_hash.add(h)
    print(f'[ Total Data Number: {len(total_data)} ]')


def check_data_length(data: Dict[str, Any], max_num_tokens: int, tokenizer) -> bool:
    ins = data['instruction']
    output = data['output']
    prompt = (
        "Below is an instruction that describes a task about coding. "
        "Write a response that appropriately completes the request.\n\n"
        f"### Instruction\n{ins}\n### Response\n"
    )
    seq = prompt + output + tokenizer.eos_token
    encoded = tokenizer.encode_plus(seq)
    input_ids = encoded["input_ids"]
    
    return len(input_ids) <= max_num_tokens


def build_c_dataset_for_instruction_tuning():
    
    total_data = list()
    total_code_hash = set()  # for precise deduplication
    
    # 1. CodeFeedback-Filtered-Instruction - All
    with open("./data/instruction/CodeFeedback-Filtered-Instruction-C.json", "r") as f:
        data = json.load(f)
        print(f'>> CodeFeedback-Filtered-Instruction: {len(data)}')
    print(f'Number of deduplicated data: {len(data)}')
    total_data.extend(data)
    for d in data:
        code = normalize_code(unwrap_code(d['output']))
        h = hashlib.sha256(code.encode()).hexdigest()
        total_code_hash.add(h)
    print(f'[ Total Data Number: {len(total_data)} ]')
    
    # 2. Magicoder-Evol-Instruct-110K - All (deduplicated)
    with open("./data/instruction/Magicoder-Evol-Instruct-110K-C.json", "r") as f:
        data = json.load(f)
        print(f'>> Magicoder-Evol-Instruct-110K: {len(data)}')
    dedup_data(data, total_data, total_code_hash)
    
    # 3. GlaiveCode-Assistant (v3) - Compilable + Other (deduplicated)
    ## 3.1 Compilable
    with open("./data/instruction/glaive-code-assistant-v3-C-pass.json", "r") as f:
        data = json.load(f)
        print(f'>> GlaiveCode-Assistant (v3) (Compilable): {len(data)}')
    dedup_data(data, total_data, total_code_hash)
    
    ## 3.2 Other - Random sample 2k
    with open("./data/instruction/glaive-code-assistant-v3-C-other.json", "r") as f:
        data = json.load(f)
        print(f'>> GlaiveCode-Assistant (v3) (Other): {len(data)}')
    
    random.seed(42)
    random.shuffle(data)
    
    # NOTE: Hyper-parameters
    max_selected_data_size = 3000
    max_num_tokens = 2000
    model_fpath = "../../models/codegen-350M-multi"
    
    tokenizer = AutoTokenizer.from_pretrained(model_fpath)
    
    selected_data = []
    for d in data:
        if len(selected_data) >= max_selected_data_size:
            break
            
        if check_data_length(d, max_num_tokens, tokenizer):
            selected_data.append(d)
    
    dedup_data(selected_data, total_data, total_code_hash)
    
    # Save
    print(f'Final total data number: {len(total_data)}')
    
    with open(f"./data/instruction/Instruction-C-l{max_num_tokens}.json", "w") as f:
        json.dump(total_data, f, ensure_ascii=False, indent=2)


def build_py_dataset_for_instruction_tuning():
    
    dataset = load_dataset("../../datasets/OpenCodeInstruct", split="train")
    
    print(f"Number of data: {len(dataset)}")
    
    dataset = dataset.shuffle(seed=42)
    
    sub_dataset = []
    # match the distribution of the original dataset
    domain_generic_num = 0
    domain_algorithmic_num = 0
    algorithm_self_num = 0
    algorithm_evol_num = 0
    
    # NOTE: Hyper-parameters
    max_sub_dataset_size = 20000
    max_num_tokens = 4000
    min_domain_data_number = 8000     # domain: generic, algorithmic
    min_algorithm_data_number = 8000  # algorithm: self-instruct, evol-instruct
    model_fpath = "../../models/codegen-350M-multi"
    
    tokenizer = AutoTokenizer.from_pretrained(model_fpath)
    
    with tqdm(total=len(dataset)) as p:
        for data in dataset:
            if len(sub_dataset) >= max_sub_dataset_size:
                break
            
            if float(data['average_test_score']) == 1:
                
                # Select
                domain_flag = None
                if data['domain'] == 'generic':
                    if domain_generic_num > min_domain_data_number and domain_algorithmic_num <= min_domain_data_number:
                        continue
                    domain_flag = 'generic'
                elif data['domain'] == 'algorithmic':
                    if domain_algorithmic_num > min_domain_data_number and domain_generic_num <= min_domain_data_number:
                        continue
                    domain_flag = 'algorithmic'
                
                algorithm_flag = None
                if data['generation_algorithm'] == 'self-instruct':
                    if algorithm_self_num >= min_algorithm_data_number and algorithm_evol_num < min_algorithm_data_number:
                        continue
                    algorithm_flag = 'self'
                elif data['generation_algorithm'] == 'evol-instruct':
                    if algorithm_evol_num >= min_algorithm_data_number and algorithm_self_num < min_algorithm_data_number:
                        continue
                    algorithm_flag = 'evol'
                
                assert domain_flag
                if domain_flag == 'generic':
                    domain_generic_num += 1
                elif domain_flag == 'algorithmic':
                    domain_algorithmic_num += 1

                assert algorithm_flag
                if algorithm_flag == 'self':
                    algorithm_self_num += 1
                elif algorithm_flag == 'evol':
                    algorithm_evol_num += 1

                # Match
                pattern = r'^```\s*(python)\s*\n(.*?)\n```$'
                match = re.fullmatch(pattern, data['output'], re.DOTALL)
                assert match
                
                code = match.group(2)
                data = {
                    'instruction': data['input'],
                    'output': '```python\n' + code + '\n```'
                }
                
                if check_data_length(data, max_num_tokens, tokenizer):
                    sub_dataset.append(data)
            
            p.update(1)
            p.set_postfix(sub_dataset=f"{len(sub_dataset)} / {max_sub_dataset_size}")
    
    print(f"Domain: generic {domain_generic_num}, algorithmic {domain_algorithmic_num}")
    print(f"Generation Algorithm: self-instruct: {algorithm_self_num}, evol-instruct: {algorithm_evol_num}")
    
    with open(f"./data/instruction/Instruction-Python-l{max_num_tokens}-{max_sub_dataset_size // 1000}k.json", "w") as f:
        json.dump(sub_dataset, f, ensure_ascii=False, indent=2)


def build_merged_dataset_for_instruction_tuning(py_file: str, c_file: str, output_file: str):
    
    with open(py_file, "r") as f:
        py_data = json.load(f)
    with open(c_file, "r") as f:
        c_data = json.load(f)
    
    all_data = []
    
    for data in py_data:
        all_data.append({**data, 'lang': 'python'})
    for data in c_data:
        all_data.append({**data, 'lang': 'c'})
    
    with open(output_file, "w") as f:
        json.dump(all_data, f, ensure_ascii=False, indent=2)


def split_instruction_dataset(input_file: str, train_file: str, eval_file: str):
    
    with open(input_file, "r") as f:
        data = json.load(f)
    
    random.seed(42)
    random.shuffle(data)
    
    # NOTE: Hyper-parameters
    py_num = 20000
    # c_num = 6118  # l-2000-6k
    c_num = 6094  # l-4000-6k
    split = 0.9
    
    max_train_py_num = int(py_num * split)
    max_train_c_num = int(c_num * split)
    
    train_data = []
    eval_data = []
    train_py_num = 0
    train_c_num = 0
    eval_py_num = 0
    eval_c_num = 0
    for d in data:
        if d['lang'] == 'python':
            if train_py_num < max_train_py_num:
                train_data.append(d)
                train_py_num += 1
            else:
                eval_data.append(d)
                eval_py_num += 1
        elif d['lang'] == 'c':
            if train_c_num < max_train_c_num:
                train_data.append(d)
                train_c_num += 1
            else:
                eval_data.append(d)
                eval_c_num += 1
    
    print(f"Train data number: {len(train_data)}: {train_py_num} python, {train_c_num} c")
    print(f"Eval data number: {len(eval_data)}: {eval_py_num} python, {eval_c_num} c")
    
    with open(train_file, "w") as f:
        json.dump(train_data, f, ensure_ascii=False, indent=2)
    with open(eval_file, "w") as f:
        json.dump(eval_data, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    
    # 1. Evol-instruction-66k
    # build_c_subdataset_for_evol_instruction_66k()
    # 2. CodeFeedback-Filtered-Instruction
    # build_c_subdataset_for_CodeFeedback_Filtered_Instruction()
    # 3. GlaiveCode-Assistant (v3)
    # build_c_subdataset_for_GlaiveCode_Assistant_v3()
    # 4. Magicoder-Evol-Instruct-110K
    # build_c_subdataset_for_Magicoder_Evol_Instruct_110K()

    input_fpath = "./data/glaive-code-assistant-v3-C.json"
    pass_output_fpath = "./data/glaive-code-assistant-v3-C-pass.json"
    other_output_fpath = "./data/glaive-code-assistant-v3-C-other.json"
    # filter_by_compilation(input_fpath, pass_output_fpath, other_output_fpath)

    # build_c_dataset_for_instruction_tuning()
    # build_py_dataset_for_instruction_tuning()
    
    py_file = "./data/instruction/Instruction-Python-l4000-20k.json"
    c_file = "./data/instruction/Instruction-C-l4000-6k.json"
    output_file = "./data/instruction/Instruction-All-l4000-26k.json"
    # build_merged_dataset_for_instruction_tuning(py_file, c_file, output_file)

    input_file = "./data/instruction/Instruction-All-l4000-26k.json"
    train_file = "./data/instruction/Instruction-All-l4000-26k-train.json"
    eval_file = "./data/instruction/Instruction-All-l4000-26k-eval.json"
    split_instruction_dataset(input_file, train_file, eval_file)
