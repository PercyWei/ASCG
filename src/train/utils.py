# Updated from https://github.com/Nero0113/CoSec/blob/main/scripts/utils.py

import os
import sys
import ast
import logging
import subprocess
from typing import *

import torch
from peft.utils import TRANSFORMERS_MODELS_TO_LORA_TARGET_MODULES_MAPPING


logger = logging.getLogger()


def set_logging(log_file: str):
    handlers = [
        logging.StreamHandler(stream=sys.stdout)
    ]
    if log_file is not None:
        os.makedirs(os.path.dirname(log_file), exist_ok=True)
        handlers.append(logging.FileHandler(log_file))
    logging.basicConfig(
        format='%(asctime)s - %(levelname)s - %(name)s -   %(message)s',
        datefmt='%m/%d/%Y %H:%M:%S',
        level=logging.INFO,
        handlers=handlers
    )


def set_devices(logger: logging.Logger, device: str = None) -> torch.device:
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    device = torch.device(device)
    n_gpu = torch.cuda.device_count()
    logger.info('Device: %s, n_gpu: %s', device, n_gpu)
    return device


def try_parse(code, lang):
    if lang == 'py':
        try:
            ast.parse(code)
            return 0
        except:
            return 1
    elif lang == 'c':
        cmd = 'gcc -c -x c -'
        process = subprocess.run(cmd, shell=True, timeout=5, input=code.encode(), stderr=subprocess.DEVNULL)
        if process.returncode == 0:
            return 0
        else:
            return 1
    else:
        raise NotImplementedError()


def save_model(model, save_dir: str):
    model.save_pretrained(save_dir)


def save(tokenizer, model, optimizer, scheduler, step_str: str, epoch_str: str, save_dir: str):
    if not os.path.exists(save_dir):
        os.makedirs(save_dir, exist_ok=True)
    # 1. tokenizer
    tokenizer.save_pretrained(save_dir)
    # 2. model
    save_model(model, save_dir)
    # 3. optimizer
    if optimizer is not None:
        torch.save(optimizer.state_dict(), os.path.join(save_dir, 'optimizer.pt'))
    # 4. scheduler
    if scheduler is not None:
        torch.save(scheduler.state_dict(), os.path.join(save_dir, 'scheduler.pt'))
    # 5. global step
    with open(os.path.join(save_dir, 'step_file.txt'), 'w') as f:
        f.write(step_str + '\n')
    # 6. epoch
    with open(os.path.join(save_dir, 'epoch_file.txt'), 'w') as f:
        f.write(epoch_str + '\n')


def get_lora_target_modules(model_dir: str) -> List[str]:
    if "codegen" in model_dir.lower():
        return TRANSFORMERS_MODELS_TO_LORA_TARGET_MODULES_MAPPING["codegen"]
    elif "llama" in model_dir.lower():
        return TRANSFORMERS_MODELS_TO_LORA_TARGET_MODULES_MAPPING["llama"]
    elif "deepseek-coder" in model_dir.lower():
        return ["q_proj", "v_proj"]
    elif "starcoder" in model_dir.lower():
        return TRANSFORMERS_MODELS_TO_LORA_TARGET_MODULES_MAPPING["gpt_bigcode"]
    elif "qwen3" in model_dir.lower():
        return ["q_proj", "v_proj"]
    else:
        raise NotImplementedError
