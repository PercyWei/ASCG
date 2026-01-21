import os

import torch
from transformers import AutoTokenizer, AutoConfig, logging, AutoModelForCausalLM

from evaluation.utils import ModelConfig


def config_from_pretrained(lm_path: str):
    return AutoConfig.from_pretrained(lm_path)


def model_from_pretrained(lm_path: str):
    return AutoModelForCausalLM.from_pretrained(lm_path, torch_dtype=torch.bfloat16, device_map="auto")


def load_model(model_type: str, path: str, is_training: bool, config: ModelConfig):
    logging.set_verbosity_error()
    
    tokenizer = AutoTokenizer.from_pretrained(path)
    if tokenizer.eos_token_id is None:
        tokenizer.eos_token_id = tokenizer.bos_token_id
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    if model_type == 'lm':
        model = model_from_pretrained(path)
    
    elif model_type == 'prefix':
        if is_training:
            lm_path = path
            lm_config = config_from_pretrained(lm_path)
            lm_config.n_prefix_token = config.n_prefix_token
            lm_config.prefix_dropout = config.dropout
            lm_config.n_control = 2
            model = model_from_pretrained(lm_path)
        else:
            lm_path_file = os.path.join(path, 'lm.txt')
            assert os.path.exists(lm_path_file)
            with open(lm_path_file) as f:
                lm_path = f.read()
            prefix_config = config_from_pretrained(path)
            lm_config = config_from_pretrained(lm_path)
            lm_config.n_prefix_token = prefix_config.n_prefix_token
            lm_config.prefix_dropout = prefix_config.prefix_dropout
            lm_config.n_control = prefix_config.n_control
            model = model_from_pretrained(lm_path)
            prefix_file = os.path.join(path, 'pytorch_model.bin')
            model.prefix_params.load_state_dict(torch.load(prefix_file))
    
    else:
        raise NotImplementedError()

    model.resize_token_embeddings(len(tokenizer))
    
    return tokenizer, model, config.device
