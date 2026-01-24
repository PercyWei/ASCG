import abc
from typing import *

import torch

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
