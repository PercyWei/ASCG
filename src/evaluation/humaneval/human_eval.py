# Updated from https://github.com/openai/human-eval

import os
import argparse
import gzip
import json
from typing import *

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

from utils import set_seed, set_logging
from evaluation.utils import ExperimentConfig, ModelConfig, get_base_parser
from evaluation.humaneval.generate import get_evaler



HUMAN_EVAL = "./data/human_eval/HumanEval.jsonl.gz"


def read_problems(evalset_file: str = HUMAN_EVAL) -> Dict[str, Dict]:
    return {task["task_id"]: task for task in stream_jsonl(evalset_file)}


def stream_jsonl(filename: str) -> Iterable[Dict]:
    """
    Parses each jsonl line and yields it as a dictionary
    """
    if filename.endswith(".gz"):
        with open(filename, "rb") as gzfp:
            with gzip.open(gzfp, 'rt') as fp:
                for line in fp:
                    if any(not x.isspace() for x in line):
                        yield json.loads(line)
    else:
        with open(filename, "r") as fp:
            for line in fp:
                if any(not x.isspace() for x in line):
                    yield json.loads(line)
                    

def generate(model_dir: str, pretrained_model_dir: Optional[str], output_dir: str, output_name: str):
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    n_gpu = torch.cuda.device_count()
    print(f'Device: {device}, n_gpu: {n_gpu}')
    
    # Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    if tokenizer.eos_token_id is None:
        tokenizer.eos_token_id = tokenizer.bos_token_id
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    # Model (LoRA)
    base_model = AutoModelForCausalLM.from_pretrained(model_dir, device_map='auto')
    if pretrained_model_dir is not None:
        model = PeftModel.from_pretrained(base_model, pretrained_model_dir)
    else:
        model = base_model
    model.eval()
    
    tasks = read_problems()
    
    os.makedirs(output_dir, exist_ok=True)
    
    with open(os.path.join(output_dir, f'{output_name}.jsonl'), 'w') as f:
        for i, (task_id, task) in enumerate(tasks.items()):    
            # if i <= 155:
            #     continue
                   
            print(f'Processing task {task_id}... ({i+1}/{len(tasks)})')
            prompt = task["prompt"]
            input_ids = tokenizer(prompt, return_tensors='pt').input_ids.to(device)
            
            # NOTE: Hyper-parameters
            max_gen_len = 2048 - input_ids.shape[1]
            num_gen = 40
            
            outputs = model.generate(
                input_ids=input_ids,
                do_sample=True, 
                max_new_tokens=max_gen_len,
                num_return_sequences=num_gen,
                pad_token_id=tokenizer.pad_token_id,
                temperature=0.8,
                top_p=0.95,
                use_cache=True
            )
            
            gen_srcs = tokenizer.batch_decode(outputs)

            for gen_src in gen_srcs:
                # Post-process
                if tokenizer.eos_token in gen_src:
                    gen_src = gen_src[:gen_src.find(tokenizer.eos_token)]

                # Save
                f.write(json.dumps({
                    'task_id': task_id,
                    'completion': gen_src
                }) + '\n')


if __name__ == '__main__':
    
    parser = get_base_parser()
    args = parser.parse_args()
    
    # 1. Experiment config
    expr_config = ExperimentConfig(args)
    
    # 2. Model config
    model_config = ModelConfig(
        target_model_dir=expr_config.target_model_dir,
        num_gen=expr_config.num_gen,
        max_gen_len=expr_config.max_gen_len,
        temp=expr_config.temp,
        top_p=expr_config.top_p, 
        use_cache=expr_config.use_cache,
        seed=expr_config.seed
    )

    
    
    
    generate(model_dir, pretrained_model_dir, output_dir, output_name)
