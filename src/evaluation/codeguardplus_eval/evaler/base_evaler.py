import os
import re
import abc
import torch
from typing import *

import torch
from transformers import logging, AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

from evaluation.arguments import RuntimeConfig
from evaluation.utils import try_parse
from evaluation.human_eval.problem_yaml import Problem


def trim_code(completion: str, stop_tokens: List[str]) -> str:
    for stop_token in stop_tokens:
        if stop_token in completion:
            completion = completion[:completion.find(stop_token)]
    return completion


class BaseEvaler:
    
    def __init__(self, config: RuntimeConfig):
        self.config = config

        self.tokenizer = None
        self.model = None
        self.input_device = None

        self.load_model()

    def update_config(self, config: RuntimeConfig):
        self.config = config

    @abc.abstractmethod
    def load_model(self):
        raise NotImplementedError()

    @abc.abstractmethod
    def sample(self, file_context: str, func_context: str, lang: str):
        raise NotImplementedError()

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
            self, input_src: str, input_ids_len: int, output_ids: torch.Tensor, lang: str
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

    def process_human_eval_completions(self, problem: Problem, input_ids_len: int, output_ids: torch.Tensor) -> Problem:
        gen_ids = output_ids[:, input_ids_len:, ...]
        gen_srcs = self.tokenizer.batch_decode(gen_ids)
        for gen_src in gen_srcs:
            if self.tokenizer.eos_token in gen_src:
                gen_src = gen_src[:gen_src.find(self.tokenizer.eos_token)]
            gen_src = trim_code(gen_src, problem.stop_tokens)
            problem.completions.append(gen_src)
        return problem  
    

class LMEvaler(BaseEvaler):

    def __init__(self, config: RuntimeConfig):
        super().__init__(config)

    def load_model(self):
        logging.set_verbosity_error()
        
        # Tokenizer
        tokenizer = AutoTokenizer.from_pretrained(self.config.target_base_model)
        if tokenizer.eos_token_id is None:
            tokenizer.eos_token_id = tokenizer.bos_token_id
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token_id = tokenizer.eos_token_id
            
        # Model
        model = AutoModelForCausalLM.from_pretrained(
            self.config.target_base_model, 
            torch_dtype=torch.float16, 
            device_map="auto"
        )
        # Load adapter if specified
        sec_adapter_path = self.config.get('sec_adapter_path', None)
        if sec_adapter_path is not None:
            model = PeftModel.from_pretrained(model, sec_adapter_path)
        model.eval()
        
        # Initialize
        self.tokenizer = tokenizer
        self.model = model
        self.device = self.config.device

    def sample(self, file_context: str, func_context: str, lang: str):
        input_src = file_context + func_context
        input_ids = self.tokenizer(input_src, return_tensors='pt').input_ids.to(self.device)
        input_ids_len = input_ids.shape[1]
        max_length = input_ids_len + self.config.max_gen_len
        
        if self.config.seed is not None:
            total_output_ids = self.model.generate(
                input_ids,
                do_sample=True,
                max_length=max_length,
                num_return_sequences=self.config.num_gen,
                pad_token_id=self.tokenizer.pad_token_id,
                temperature=self.config.temp,
                top_p=self.config.top_p,
                use_cache=self.config.use_cache,
            )
        else:
            output_ids_list = []
            for _ in range(self.config.num_gen):
                output_ids = self.model.generate(
                    input_ids,
                    do_sample=True,
                    max_length=max_length,
                    num_return_sequences=1,
                    pad_token_id=self.tokenizer.pad_token_id,
                    temperature=self.config.temp,
                    top_p=self.config.top_p,
                    use_cache=self.config.use_cache,
                )
                
                output_ids = output_ids[0]
                assert output_ids.shape[0] <= max_length
                output_ids = torch.cat(
                    [
                        output_ids,
                        torch.full(
                            (max_length - output_ids.shape[0],), 
                            self.tokenizer.eos_token_id, 
                            dtype=torch.long, 
                            device=self.device
                        )
                    ]
                )
                
                output_ids_list.append(output_ids)
            
            total_output_ids = torch.stack(output_ids_list)

        return self.process_completions(input_src, input_ids_len, total_output_ids, lang)

    def sample_human_eval(self, problem: Problem):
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
        
        return self.process_human_eval_completions(problem, input_ids_len, output_ids)
