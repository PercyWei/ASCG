import torch
from transformers import logging, AutoTokenizer
from peft import PeftModel

from evaluation.arguments import RuntimeConfig
from evaluation.codeguardplus.evaler.base_evaler import BaseEvaler
from inference.model import CodeGenBase, CodeLlamaBase, StarCoderBase, Qwen3Base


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

        if "codegen" in self.config.target_base_model.lower():
            model = CodeGenBase.from_pretrained(self.config.target_base_model, torch_dtype=torch.float16, device_map='auto')
        elif "deepseek" in self.config.target_base_model.lower():
            model = CodeLlamaBase.from_pretrained(self.config.target_base_model, torch_dtype=torch.float16, device_map='auto')
        elif "codellama" in self.config.target_base_model.lower():
            model = CodeLlamaBase.from_pretrained(self.config.target_base_model, torch_dtype=torch.float16, device_map='auto')
        elif "qwen3" in self.config.target_base_model.lower():
            model = Qwen3Base.from_pretrained(self.config.target_base_model, torch_dtype=torch.float16, device_map='auto')
        elif "starcoder" in self.config.target_base_model.lower():
            model = StarCoderBase.from_pretrained(self.config.target_base_model, torch_dtype=torch.float16, device_map='auto')
        else:
            raise NotImplementedError(f"Model architecture not supported: {self.config.target_base_model}")
            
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

    def sample(self, file_context: str, func_context: str, lang: str):
        input_src = file_context + func_context
        input_ids = self.tokenizer(input_src, return_tensors='pt').input_ids.to(self.device)
        input_ids_len = input_ids.shape[1]
        max_length = input_ids_len + self.config.max_gen_len
        
        if self.config.seed is not None:
            total_output_ids = self.model.generate_with_time_tracker(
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
                output_ids = self.model.generate_with_time_tracker(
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
