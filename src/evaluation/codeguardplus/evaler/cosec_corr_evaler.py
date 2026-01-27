import torch
from transformers import logging, AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

from evaluation.arguments import EvalRuntimeConfig
from evaluation.codeguardplus.evaler.base_evaler import BaseEvaler
from inference.cocode_models.strategy import StrategyCategory
from inference.cocode_models.cosec_corr import CoSecCorrStrategyParams, CodeGenCoSecCorr, CodeLlamaCoSecCorr, Qwen3CoSecCorr, StarCoderCoSecCorr


class CoSecCorrEvaler(BaseEvaler):

    def __init__(self, config: EvalRuntimeConfig):
        super().__init__(config)
        self.load_model()
    
    def create_tokenizer(self):
        tokenizer = AutoTokenizer.from_pretrained(self.config.target_base_model)
        if tokenizer.eos_token_id is None:
            tokenizer.eos_token_id = tokenizer.bos_token_id
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token_id = tokenizer.eos_token_id
        
        return tokenizer
    
    def create_expert_models(self, strategy: str):
        # 1. Sec expert
        base_sec_model = AutoModelForCausalLM.from_pretrained(self.config.sec_base_model, device_map='auto')
        sec_model = PeftModel.from_pretrained(base_sec_model, self.config.sec_adapter_path)
        sec_model.eval()
        
        # 2. Corr expert
        base_corr_model = AutoModelForCausalLM.from_pretrained(self.config.corr_base_model, device_map='auto')
        corr_model = PeftModel.from_pretrained(base_corr_model, self.config.corr_adapter_path)
        corr_model.eval()
        
        # 3. Ama expert
        ama_expert_model = None
        if StrategyCategory.is_strategy_with_ama_expert(strategy):
            assert self.config.sec_base_model == self.config.corr_base_model, "Sec and Corr base models must be the same"
            ama_expert_model = AutoModelForCausalLM.from_pretrained(self.config.ama_expert_base_model, device_map='auto')
            ama_expert_model.eval()
            
        return sec_model, corr_model, ama_expert_model
    
    def create_model(self, strategy, sec_model, corr_model, ama_expert_model):
        # Base kwargs
        kwargs = {
            'sec_model': sec_model,
            'corr_model': corr_model,
            'ama_expert_model': ama_expert_model,
            'strategy': strategy
        }
        
        # Other kwargs specific to the strategy
        strategy_params = CoSecCorrStrategyParams.get_strategy_params(strategy)
        assert strategy_params is not None
        for param in strategy_params:
            value = getattr(self.config, param, None)
            assert value is not None, f"For strategy '{strategy}', param '{param}' not found in config"
            kwargs[param] = value
        
        if "codegen" in self.config.target_base_model.lower():
            model = CodeGenCoSecCorr.from_pretrained(self.config.target_base_model, **kwargs, torch_dtype=torch.float16, device_map='auto')
        elif "deepseek" in self.config.target_base_model.lower():
            model = CodeLlamaCoSecCorr.from_pretrained(self.config.target_base_model, **kwargs, torch_dtype=torch.float16, device_map='auto')
        elif "codellama" in self.config.target_base_model.lower():
            model = CodeLlamaCoSecCorr.from_pretrained(self.config.target_base_model, **kwargs, torch_dtype=torch.float16, device_map='auto')
        elif "qwen3" in self.config.target_base_model.lower():
            model = Qwen3CoSecCorr.from_pretrained(self.config.target_base_model, **kwargs, torch_dtype=torch.float16, device_map='auto')
        elif "starcoder" in self.config.target_base_model.lower():
            model = StarCoderCoSecCorr.from_pretrained(self.config.target_base_model, **kwargs, torch_dtype=torch.float16, device_map='auto')
        else:
            raise NotImplementedError(f"Model architecture not supported: {self.config.target_base_model}")

        model.eval()

        return model
    
    def load_model(self):
        logging.set_verbosity_error()
        
        strategy = self.config.co_decoding_strategy
        tokenizer = self.create_tokenizer()
        sec_model, corr_model, ama_expert_model = self.create_expert_models(strategy)
        model = self.create_model(strategy, sec_model, corr_model, ama_expert_model)

        self.tokenizer = tokenizer
        self.model = model
        self.device = self.config.device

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
