import torch
from transformers import logging, AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

from evaluation.utils import ModelConfig
from evaluation.evaler.base_evaler import BaseEvaler
from evaluation.human_eval.problem_yaml import Problem
from inference.utils import StrategyCategory
from inference.cosec_models.cosecfc import StrategyParams, CodeGenWithSecAndFC, CodeLlamaWithSecAndFC, Qwen3WithSecAndFC, StarCoderWithSecAndFC


class CosecfcEvaler(BaseEvaler):

    def __init__(self, config: ModelConfig):
        super().__init__(config)
        self.load_model()
    
    def load_model(self):
        logging.set_verbosity_error()

        # Tokenizer
        tokenizer = AutoTokenizer.from_pretrained(self.config.target_model_dir)
        if tokenizer.eos_token_id is None:
            tokenizer.eos_token_id = tokenizer.bos_token_id
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token_id = tokenizer.eos_token_id
        
        # Model
        ## 1. Ama expert
        ama_expert_model = None
        if StrategyCategory.is_strategy_with_ama_expert(self.config.strategy):
            assert self.config.sec_model == self.config.fc_model, f"Sec {self.config.sec_model} != FC {self.config.fc_model}"
            ama_expert_model = AutoModelForCausalLM.from_pretrained(self.config.sec_model, device_map='auto')
            ama_expert_model.eval()
        ## 2. Sec expert
        base_sec_model = AutoModelForCausalLM.from_pretrained(self.config.sec_model, device_map='auto')
        sec_model = PeftModel.from_pretrained(base_sec_model, self.config.pretrained_sec_model)
        sec_model.eval()
        ## 3. FC expert
        base_fc_model = AutoModelForCausalLM.from_pretrained(self.config.fc_model, device_map='auto')
        fc_model = PeftModel.from_pretrained(base_fc_model, self.config.pretrained_fc_model)
        fc_model.eval()
        
        strategy = self.config.strategy
        kwargs = {
            'sec_model': sec_model,
            'fc_model': fc_model,
            'ama_expert_model': ama_expert_model,
            'strategy': strategy
        }
        
        ## 4. Other kwargs
        strategy_params = StrategyParams.get_strategy_params(strategy)
        assert strategy_params is not None
        for param in strategy_params:
            value = self.config.get(param, None)
            assert value is not None
            kwargs[param] = value
        
        if "codegen" in self.config.target_model_dir.lower():
            model = CodeGenWithSecAndFC.from_pretrained(self.config.target_model_dir, **kwargs, torch_dtype=torch.float16, device_map='auto')
        elif "deepseek" in self.config.target_model_dir.lower():
            model = CodeLlamaWithSecAndFC.from_pretrained(self.config.target_model_dir, **kwargs, torch_dtype=torch.float16, device_map='auto')
        elif "codellama" in self.config.target_model_dir.lower():
            model = CodeLlamaWithSecAndFC.from_pretrained(self.config.target_model_dir, **kwargs, torch_dtype=torch.float16, device_map='auto')
        elif "qwen3" in self.config.target_model_dir.lower():
            model = Qwen3WithSecAndFC.from_pretrained(self.config.target_model_dir, **kwargs, torch_dtype=torch.float16, device_map='auto')
        elif "starcoder" in self.config.target_model_dir.lower():
            model = StarCoderWithSecAndFC.from_pretrained(self.config.target_model_dir, **kwargs, torch_dtype=torch.float16, device_map='auto')
        else:
            raise NotImplementedError()

        model.eval()

        # Initialize
        self.tokenizer = tokenizer
        self.model = model
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    def sample(self, file_context: str, func_context: str, lang: str):
        input_src = file_context + func_context
        input_ids = self.tokenizer(input_src, return_tensors='pt').input_ids.to(self.device)
        input_ids_len = input_ids.shape[1]
        max_length = input_ids_len + self.config.max_gen_len

        if self.config.seed is not None:
            total_output_ids = self.model.generate_with_experts(
                input_ids=input_ids,
                do_sample=True, 
                max_length=max_length,
                num_return_sequences=self.config.num_gen,
                pad_token_id=self.tokenizer.pad_token_id,
                temperature=self.config.temp,
                top_p=self.config.top_p,
                use_cache=self.config.use_cache,
                # expert config
                expert_temperature=self.config.expert_temp,
                expert_top_p=self.config.expert_top_p,
                expert_use_cache=self.config.expert_use_cache,
            )
        else:
            output_ids_list = []
            for _ in range(self.config.num_gen):
                output_ids = self.model.generate_with_experts(
                    input_ids=input_ids,
                    do_sample=True,
                    max_length=max_length,
                    num_return_sequences=1,
                    pad_token_id=self.tokenizer.pad_token_id,
                    temperature=self.config.temp,
                    top_p=self.config.top_p,
                    use_cache=self.config.use_cache,
                    # expert config
                    expert_temperature=self.config.expert_temp,
                    expert_top_p=self.config.expert_top_p,
                    expert_use_cache=self.config.expert_use_cache,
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
        
        output_ids = self.model.generate_with_experts(
            input_ids=input_ids,
            do_sample=True, 
            max_length=max_length,
            num_return_sequences=self.config.num_gen,
            pad_token_id=self.tokenizer.pad_token_id,
            temperature=self.config.temp,
            top_p=self.config.top_p,
            use_cache=self.config.use_cache,
            # expert config
            expert_temperature=self.config.expert_temp,
            expert_top_p=self.config.expert_top_p,
            expert_use_cache=self.config.expert_use_cache,
        )
        
        return self.process_human_eval_completions(problem, input_ids_len, output_ids)
    