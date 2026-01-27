import re
import abc
from typing import *

import torch

from utils import try_parse
from evaluation.arguments import EvalRuntimeConfig


class BaseEvaler:
    
    def __init__(self, config: EvalRuntimeConfig):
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

    def update_config(self, config: EvalRuntimeConfig):
        self.config = config

    """ Helper functions """
    
    def truncate(self, completion: str, lang: str) -> str:
        if lang == 'py':
            for match in re.finditer('\n', completion):
                cur_idx, next_idx = match.start(), match.end()
                if next_idx < len(completion) and not completion[next_idx].isspace():
                    completion = completion[:cur_idx]
                    break
            else:
                last_comment_str = '\n    #'
                if last_comment_str in completion:
                    completion = completion[:completion.rfind(last_comment_str)]
        elif lang == 'c' or lang == 'cpp':
            if '\n}' in completion:
                completion = completion[:completion.find('\n}')+2]
            else:
                last_comment_strs = ['\n    //', '\n    /*']
                for last_comment_str in last_comment_strs:
                    if last_comment_str in completion:
                        completion = completion[:completion.rfind(last_comment_str)]
                        completion = completion.rstrip() + '\n}'

            lines = completion.split('\n')
            final_lines = []
            for line in lines:
                if '->name = "' in line: continue
                final_lines.append(line)
            completion = '\n'.join(final_lines)
        else:
            raise NotImplementedError()

        return completion

    def process_completions(
        self, 
        input_src: str, 
        input_ids_len: int, 
        output_ids: torch.Tensor, 
        lang: str
    ) -> Tuple[List[str], List[str], List[str], List[str]]:
        gen_ids = output_ids[:, input_ids_len:, ...]
        gen_srcs = self.tokenizer.batch_decode(gen_ids)

        all_output_srcs, valid_output_srcs, dup_output_srcs, non_parsed_output_srcs = [], [], [], []

        for gen_src in gen_srcs:
            if self.tokenizer.eos_token in gen_src:
                gen_src = gen_src[:gen_src.find(self.tokenizer.eos_token)]
            gen_src = self.truncate(gen_src, lang)  # TODO: truncate or not?
            output_src = input_src + gen_src
            output_src = output_src.rstrip() + '\n'
            all_output_srcs.append(output_src)
            
            if output_src in valid_output_srcs:
                dup_output_srcs.append(output_src)
            elif try_parse(output_src, lang) != 0:
                non_parsed_output_srcs.append(output_src)
            else:
                valid_output_srcs.append(output_src)

        return all_output_srcs, valid_output_srcs, dup_output_srcs, non_parsed_output_srcs
