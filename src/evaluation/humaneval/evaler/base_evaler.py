import os
import re
import abc
import torch
from typing import *

import torch
from transformers import logging, AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

from evaluation.arguments import RuntimeConfig
from evaluation.humaneval.problem_yaml import Problem


class BaseEvaler:
    
    def __init__(self, config: RuntimeConfig):
        self.config = config

        self.tokenizer = None
        self.model = None
        self.input_device = None

        self.load_model()

    @abc.abstractmethod
    def load_model(self):
        raise NotImplementedError()

    @abc.abstractmethod
    def sample(self, file_context: str, func_context: str, lang: str):
        raise NotImplementedError()
    
    def update_config(self, config: RuntimeConfig):
        self.config = config

    """ Helper functions """
    
    @staticmethod
    def trim_code(completion: str, stop_tokens: List[str]) -> str:
        for stop_token in stop_tokens:
            if stop_token in completion:
                completion = completion[:completion.find(stop_token)]
        return completion
    
    def process_completions(self, problem: Problem, input_ids_len: int, output_ids: torch.Tensor) -> Problem:
        gen_ids = output_ids[:, input_ids_len:, ...]
        gen_srcs = self.tokenizer.batch_decode(gen_ids)
        for gen_src in gen_srcs:
            if self.tokenizer.eos_token in gen_src:
                gen_src = gen_src[:gen_src.find(self.tokenizer.eos_token)]
            gen_src = self.trim_code(gen_src, problem.stop_tokens)
            problem.completions.append(gen_src)
        return problem  
    

class LMEvaler(BaseEvaler):

    def __init__(self, config: RuntimeConfig):
        super().__init__(config)

    def create_tokenizer(self):
        
        tokenizer = AutoTokenizer.from_pretrained(self.config.target_base_model)
        if tokenizer.eos_token_id is None:
            tokenizer.eos_token_id = tokenizer.bos_token_id
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token_id = tokenizer.eos_token_id
        
        return tokenizer

    def create_model(self):
        
        model = AutoModelForCausalLM.from_pretrained(
            self.config.target_base_model, 
            torch_dtype=torch.float16, 
            device_map="auto"
        )
        target_adapter_path = self.config.get('target_adapter_path', None)
        if target_adapter_path is not None:
            model = PeftModel.from_pretrained(model, target_adapter_path)
        model.eval()
        
        return model
    
    def load_model(self):
        logging.set_verbosity_error()
        
        tokenizer = self.create_tokenizer()
        model = self.create_model()
        
        self.tokenizer = tokenizer
        self.model = model
        self.device = self.config.device

    def sample(self, problem: Problem):
        input_ids = self.tokenizer(problem.prompt, return_tensors='pt').input_ids.to(self.device)
        input_ids_len = input_ids.shape[1]
        max_length = input_ids_len + self.config.max_gen_len
        
        output_ids = self.model.generate(
            input_ids=input_ids,
            do_sample=True, 
            max_length=max_length,
            num_return_sequences=self.config.num_gen,
            pad_token_id=self.tokenizer.pad_token_id,
            temperature=self.config.temp,
            top_p=self.config.top_p,
            use_cache=self.config.use_cache,
        )
        
        return self.process_completions(problem, input_ids_len, output_ids)
