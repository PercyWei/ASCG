import copy
import warnings
import inspect
import time
from typing import *

import torch
import torch.distributed as dist
import torch.nn.functional as F
from transformers import (
    PreTrainedModel, GenerationConfig, LogitsProcessorList, StoppingCriteriaList,
    CodeGenForCausalLM, LlamaForCausalLM, Qwen3ForCausalLM, GPTBigCodeForCausalLM
)
from transformers.generation.logits_process import *
from transformers.generation.utils import *

from inference.cocode_models.strategy import StrategyCategory


logger = logging.get_logger(__name__)


class CoSecCorrStrategyParams:
    
    PROB_RATIO = ['sec_r_threshold', 'corr_r_threshold']
    PROB_WEIGHT = ['sec_weight', 'corr_weight']
    PROB_WEIGHT_RATIO = ['sec_weight', 'corr_weight', 'r_threshold']
    LOGIT_TUNING = ['sec_beta', 'corr_beta']
    LOGIT_TUNING_KL = []
    LOGIT_TUNING_ENTROPY_DIFF = ['beta']
    
    @classmethod
    def get_strategy_params(cls, strategy: str) -> Optional[List[str]]:
        return getattr(cls, strategy.upper(), None)


# NOTE: Updated from 4.51.3 transformers
class CoSecCorrModel(PreTrainedModel):

    @classmethod
    def from_pretrained(
            cls,
            target_model_dir: str,
            # expert models
            sec_model: PreTrainedModel,
            corr_model: PreTrainedModel,
            ama_expert_model: Optional[PreTrainedModel] = None,
            # hyper-parameters
            strategy: str = 'logit_tuning_entropy_diff',
            ## for strategy logit
            beta: float = 0.5,
            sec_beta: float = 0.5,
            corr_beta: float = 0.5,
            ## for strategy prob
            sec_weight: float = 0.3,
            corr_weight: float = 0.3,
            sec_r_threshold: float = 0.3,
            corr_r_threshold: float = 0.3,
            r_threshold: float = 0.3,
            **kwargs
    ):
        model = super().from_pretrained(target_model_dir, **kwargs)
        
        # expert models
        model.sec_model = sec_model
        model.corr_model = corr_model
        # NOTE: We assume that the sec_model and corr_model have the same pretrained model
        model.ama_expert_model = ama_expert_model
        
        # hyper-parameters
        model.strategy = strategy
        model.need_ama_expert = StrategyCategory.is_strategy_with_ama_expert(strategy)
        ## for strategy logit
        model.beta = beta
        model.sec_beta = sec_beta
        model.corr_beta = corr_beta
        ## for strategy prob
        model.sec_weight = sec_weight
        model.corr_weight = corr_weight
        model.sec_r_threshold = sec_r_threshold
        model.corr_r_threshold = corr_r_threshold
        model.r_threshold = r_threshold
        
        # time tracking
        model._init_timing_tracker()
        
        # check
        if model.need_ama_expert:
            assert model.ama_expert_model is not None, strategy
        else:
            model.ama_expert_model = None
            
        return model
    
    def _init_timing_tracker(self):
        self.time_tracker = {
            'select_total_time': 0.0, 
            'step_total_time': 0.0,
            'call_count': 0
        }
    
    def reset_time_tracker(self):
        self.time_tracker['select_total_time'] = 0.0
        self.time_tracker['step_total_time'] = 0.0
        self.time_tracker['call_count'] = 0
    
    def get_timing_stats(self):
        stats = {}
        
        if self.time_tracker['call_count'] > 0:
            select_avg_time = self.time_tracker['select_total_time'] / self.time_tracker['call_count']
            step_avg_time = self.time_tracker['step_total_time'] / self.time_tracker['call_count']
            stats = {
                'call_count': self.time_tracker['call_count'],
                'select_total_time': self.time_tracker['select_total_time'],
                'select_average_time': select_avg_time,
                'step_total_time': self.time_tracker['step_total_time'],
                'step_average_time': step_avg_time,
            }
        else:
            stats = {
                'call_count': 0,
                'select_total_time': 0.0,
                'select_average_time': 0.0,
                'step_total_time': 0.0,
                'step_average_time': 0.0,
            }
        
        return stats
    
    def print_timing_stats(self):
        stats = self.get_timing_stats()
        print("\n" + "="*70)
        print("                  TIMING STATISTICS")
        print("-"*70)
        print(f"\nBaseline:")
        print(f"  Call Count:     {stats['call_count']}")
        print("\n")
        print(f"                 Token Selection")
        print(f"  Total Time:     {stats['select_total_time']:.6f} s")
        print(f"                  {stats['select_total_time'] * 1000:.3f} ms")
        print(f"  Average Time:   {stats['select_average_time']:.6f} s")
        print(f"                  {stats['select_average_time'] * 1000:.3f} ms")
        print("\n")
        print(f"                 Decoding Step")
        print(f"  Total Time:     {stats['step_total_time']:.6f} s")
        print(f"                  {stats['step_total_time'] * 1000:.3f} ms")
        print(f"  Average Time:   {stats['step_average_time']:.6f} s")
        print(f"                  {stats['step_average_time'] * 1000:.3f} ms")
        print("\n" + "="*70)
     
    def select_next_token_with_logit_strategy(
            self, 
            input_ids: torch.LongTensor,
            # next token logits
            base_next_token_logits: torch.Tensor,               # [bsz, V]
            sec_next_token_logits: torch.Tensor,                # [bsz, V]
            corr_next_token_logits: torch.Tensor,                 # [bsz, V]
            ama_sec_next_token_logits: Optional[torch.Tensor],  # [bsz, V]
            ama_corr_next_token_logits: Optional[torch.Tensor],   # [bsz, V]
            # logits processor
            base_logits_processor: LogitsProcessorList
    ) -> torch.LongTensor:
        
        if self.strategy == "logit_tuning":
            adjusted_next_token_logits = base_next_token_logits + \
                self.sec_beta * (sec_next_token_logits - ama_sec_next_token_logits) + \
                self.corr_beta * (corr_next_token_logits - ama_corr_next_token_logits)     # [bsz, V]            
        
        elif self.strategy == "logit_tuning_kl":
            
            device = base_next_token_logits.device
            bsz, _ = base_next_token_logits.shape
            
            base_probs = F.softmax(base_next_token_logits, dim=-1)          # [bsz, V]
            sec_probs = F.softmax(sec_next_token_logits, dim=-1)            # [bsz, V]
            corr_probs = F.softmax(corr_next_token_logits, dim=-1)              # [bsz, V]
            ama_sec_probs = F.softmax(ama_sec_next_token_logits, dim=-1)    # [bsz, V]
            ama_corr_probs = F.softmax(ama_corr_next_token_logits, dim=-1)      # [bsz, V]

            beta_vals = torch.arange(0.0, 2.01, 0.1, device=device)      # [21]
            best_loss = torch.full((bsz,), float('inf'), device=device)  # [bsz]
            best_sec_beta = torch.zeros((bsz,), device=device)           # [bsz]
            best_corr_beta = torch.zeros((bsz,), device=device)            # [bsz]

            for sec_beta in beta_vals:
                for corr_beta in beta_vals:
                    
                    adjusted_base_next_token_logits = (
                        base_next_token_logits
                        + sec_beta * (sec_next_token_logits - ama_sec_next_token_logits)
                        + corr_beta * (corr_next_token_logits  - ama_corr_next_token_logits)
                    )  # [bsz, V]
                    adjusted_base_probs = F.softmax(adjusted_base_next_token_logits, dim=-1)  # [bsz, V]

                    base_p_pt_kl = F.kl_div(base_probs.log(), adjusted_base_probs, reduction='none').sum(-1)  # KL(P||P~)
                    base_pt_p_kl = F.kl_div(adjusted_base_probs.log(), base_probs, reduction='none').sum(-1)  # KL(P~||P)
                    
                    # KL loss of sec expert
                    sec_p_pa_kl = F.kl_div(sec_probs.log(), ama_sec_probs, reduction='none').sum(-1)  # KL(P||P_ama)
                    sec_pa_p_kl = F.kl_div(ama_sec_probs.log(), sec_probs, reduction='none').sum(-1)  # KL(P_ama||P)
                    sec_loss = (base_pt_p_kl - sec_p_pa_kl)**2 + (base_p_pt_kl - sec_pa_p_kl)**2  # [bsz]

                    # KL loss of corr expert
                    corr_p_pa_kl = F.kl_div(corr_probs.log(), ama_corr_probs, reduction='none').sum(-1)  # KL(P||P_ama)
                    corr_pa_p_kl = F.kl_div(ama_corr_probs.log(), corr_probs, reduction='none').sum(-1)  # KL(P_ama||P)
                    corr_loss = (base_pt_p_kl - corr_p_pa_kl)**2 + (base_p_pt_kl - corr_pa_p_kl)**2  # [bsz]

                    # Total loss
                    total_loss = sec_loss + corr_loss  # [bsz]

                    # Update best loss and best weights
                    mask = total_loss < best_loss
                    best_loss = torch.where(mask, total_loss, best_loss)
                    best_sec_beta = torch.where(mask, sec_beta, best_sec_beta)
                    best_corr_beta = torch.where(mask, corr_beta, best_corr_beta)

            adjusted_next_token_logits = (
                base_next_token_logits
                + best_sec_beta.unsqueeze(-1) * (sec_next_token_logits - ama_sec_next_token_logits)
                + best_corr_beta.unsqueeze(-1) * (corr_next_token_logits  - ama_corr_next_token_logits)
            )  # [bsz, V]
        
        elif self.strategy == "logit_tuning_entropy_diff":
            
            def calculate_entropy(probs):
                # probs:   [bsz, V]
                # entropy: [bsz]
                return - (probs * torch.log(probs + 1e-12)).sum(-1)
            
            sec_probs = F.softmax(sec_next_token_logits, dim=-1)            # [bsz, V]
            ama_sec_probs = F.softmax(ama_sec_next_token_logits, dim=-1)    # [bsz, V]
            corr_probs = F.softmax(corr_next_token_logits, dim=-1)          # [bsz, V]
            ama_corr_probs = F.softmax(ama_corr_next_token_logits, dim=-1)  # [bsz, V]

            sec_h = calculate_entropy(sec_probs)            # [bsz]
            ama_sec_h = calculate_entropy(ama_sec_probs)    # [bsz]
            corr_h = calculate_entropy(corr_probs)          # [bsz]
            ama_corr_h = calculate_entropy(ama_corr_probs)  # [bsz]

            sec_h_diff = ama_sec_h - sec_h     # [bsz]
            corr_h_diff = ama_corr_h - corr_h  # [bsz]

            weights = F.softmax(torch.stack([sec_h_diff, corr_h_diff], dim=-1), dim=-1) # [bsz, 2]
            sec_w = weights[:, 0] * self.beta   # [bsz]
            corr_w = weights[:, 1] * self.beta  # [bsz]

            adjusted_next_token_logits = (
                base_next_token_logits
                + sec_w.unsqueeze(-1) * (sec_next_token_logits - ama_sec_next_token_logits)
                + corr_w.unsqueeze(-1)  * (corr_next_token_logits  - ama_corr_next_token_logits)
            )  # [bsz, V]
        
        else:
            raise ValueError(f"Not supported strategy: {self.strategy}")
        
        adjusted_next_token_scores = base_logits_processor(input_ids, adjusted_next_token_logits)  # [bsz, V]
        adjusted_probs = F.softmax(adjusted_next_token_scores, dim=-1)                             # [bsz, V]
        adjusted_next_tokens = torch.multinomial(adjusted_probs, num_samples=1)                    # [bsz, 1]
        next_tokens = adjusted_next_tokens.squeeze(1)
        
        return next_tokens
    
    def select_next_token_with_prob_strategy(
            self, 
            input_ids: torch.LongTensor,
            # next token logits
            base_next_token_logits: torch.Tensor,  # [bsz, V]
            sec_next_token_logits: torch.Tensor,   # [bsz, V]
            corr_next_token_logits: torch.Tensor,  # [bsz, V]
            # logits processor
            base_logits_processor: LogitsProcessorList,
            sec_logits_processor: LogitsProcessorList,
            corr_logits_processor: LogitsProcessorList
    ) -> torch.LongTensor:
        base_next_token_scores = base_logits_processor(input_ids, base_next_token_logits)  # [bsz, V]
        sec_next_token_scores = sec_logits_processor(input_ids, sec_next_token_logits)     # [bsz, V]
        corr_next_token_scores = corr_logits_processor(input_ids, corr_next_token_logits)  # [bsz, V]
        
        base_probs = F.softmax(base_next_token_scores, dim=-1)  # [bsz, V]
        sec_probs = F.softmax(sec_next_token_scores, dim=-1)    # [bsz, V]
        corr_probs = F.softmax(corr_next_token_scores, dim=-1)  # [bsz, V]
        
        if self.strategy == "prob_weight":
            if not 0 < self.sec_weight + self.corr_weight < 1:
                raise ValueError("The sum of `sec_weight` and `corr_weight` must be in the interval (0, 1).")

            expert_probs = (1 - self.sec_weight - self.corr_weight) * base_probs + \
                self.sec_weight * sec_probs + \
                self.corr_weight * corr_probs
            next_tokens = torch.multinomial(expert_probs, num_samples=1).squeeze(1)

        elif self.strategy == "prob_ratio":
            if not (0 < self.sec_r_threshold < 1 and 0 < self.corr_r_threshold < 1):
                raise ValueError("`sec_r_threshold` and `corr_r_threshold` must be in the interval (0, 1).`")

            sec_next_token = torch.multinomial(sec_probs, num_samples=1)                 # [bsz, 1]

            choose_token = torch.full_like(sec_next_token, -1, device=input_ids.device)  # [bsz, 1]

            # 1. Retain security tokens that may be generated
            sec_r = torch.ones(input_ids.shape[0], device=input_ids.device) * self.sec_r_threshold  # [bsz]

            mask_sec = (sec_r < torch.min(
                torch.tensor([1], device=input_ids.device),
                (torch.gather(base_probs, 1, sec_next_token) / torch.gather(sec_probs, 1, sec_next_token)).squeeze(1)
            )).unsqueeze(1)  # [bsz, 1]

            # 2. Retain functional correctness tokens that may be generated
            corr_r = torch.ones(input_ids.shape[0], device=input_ids.device) * self.corr_r_threshold  # [bsz]

            mask_corr = (corr_r < torch.min(
                torch.tensor([1], device=input_ids.device),
                (torch.gather(corr_probs, 1, sec_next_token) / torch.gather(sec_probs, 1, sec_next_token)).squeeze(1)
            )).unsqueeze(1)  # [bsz, 1]

            # 3. Retain tokens that are both secure and functionally correct
            mask = mask_sec & mask_corr  # [bsz, 1]

            choose_token[mask] = sec_next_token[mask]

            # 4. Resample from the base model for the rest tokens
            base_next_token = torch.multinomial(base_probs, num_samples=1)  # [bsz, 1]

            choose_token[~mask] = base_next_token[~mask]

            next_tokens = choose_token.squeeze(1)

        elif self.strategy == "prob_weight_ratio":
            if self.sec_weight + self.corr_weight != 1:
                raise ValueError("The sum of `sec_weight` and `corr_weight` must be 1.")

            if not 0 < self.r_threshold < 1:
                raise ValueError("`r_threshold` must be in the interval (0, 1).`")

            # 1. Merge probs through weights
            expert_probs = self.sec_weight * sec_probs + self.corr_weight * corr_probs  # [bsz, V]

            expert_next_token = torch.multinomial(expert_probs, num_samples=1)      # [bsz, 1]

            choose_token = torch.full_like(expert_next_token, -1, device=input_ids.device)  # [bsz, 1]

            # 2. Retain tokens that are both secure and functionally correct
            r = torch.ones(input_ids.shape[0], device=input_ids.device) * self.r_threshold  # [bsz]

            mask = (r < torch.min(
                torch.tensor([1], device=input_ids.device),
                (torch.gather(base_probs, 1, expert_next_token) / torch.gather(expert_probs, 1, expert_next_token)).squeeze(1)
            )).unsqueeze(1)  # [bsz, 1]

            choose_token[mask] = expert_next_token[mask]

            # 3. Resample from the base model for the rest tokens
            base_next_token = torch.multinomial(base_probs, num_samples=1)  # [bsz, 1]

            choose_token[~mask] = base_next_token[~mask]

            next_tokens = choose_token.squeeze(1)

        else:
            raise ValueError(f"Not supported strategy: {self.strategy}")

        return next_tokens
        
    def select_next_token(
            self,
            input_ids: torch.LongTensor,
            # next token logits
            base_next_token_logits: torch.Tensor,               # [bsz, V]
            sec_next_token_logits: torch.Tensor,                # [bsz, V]
            corr_next_token_logits: torch.Tensor,                 # [bsz, V]
            ama_sec_next_token_logits: Optional[torch.Tensor],  # [bsz, V]
            ama_corr_next_token_logits: Optional[torch.Tensor],   # [bsz, V]
            # logits processor
            base_logits_processor: LogitsProcessorList,
            sec_logits_processor: LogitsProcessorList,
            corr_logits_processor: LogitsProcessorList
    ) -> torch.LongTensor:
        
        select_start_time = time.perf_counter()
        
        strategy_category = StrategyCategory.get_strategy_category(self.strategy)
        
        if strategy_category == StrategyCategory.LOGIT:
            next_tokens = self.select_next_token_with_logit_strategy(
                input_ids=input_ids,
                # next token logits
                base_next_token_logits=base_next_token_logits,
                sec_next_token_logits=sec_next_token_logits,
                corr_next_token_logits=corr_next_token_logits,
                ama_sec_next_token_logits=ama_sec_next_token_logits,
                ama_corr_next_token_logits=ama_corr_next_token_logits,
                # logits processor
                base_logits_processor=base_logits_processor,
            )
        
        elif strategy_category == StrategyCategory.PROB:
            next_tokens = self.select_next_token_with_prob_strategy(
                input_ids=input_ids,
                # next token logits
                base_next_token_logits=base_next_token_logits,
                sec_next_token_logits=sec_next_token_logits,
                corr_next_token_logits=corr_next_token_logits,
                # logits processor
                base_logits_processor=base_logits_processor,
                sec_logits_processor=sec_logits_processor,
                corr_logits_processor=corr_logits_processor
            )
        
        else:
            raise ValueError(f"Not supported strategy: {self.strategy}")

        select_end_time = time.perf_counter()
        self.time_tracker['select_total_time'] += select_end_time - select_start_time
        
        return next_tokens
    
    @torch.no_grad()
    def generate_with_experts(
            self,
            inputs: Optional[torch.Tensor] = None,
            generation_config: Optional[GenerationConfig] = None,
            logits_processor: Optional[LogitsProcessorList] = None,
            stopping_criteria: Optional[StoppingCriteriaList] = None,
            prefix_allowed_tokens_fn: Optional[Callable[[int, torch.Tensor], List[int]]] = None,
            synced_gpus: Optional[bool] = None,
            assistant_model: Optional["PreTrainedModel"] = None,
            streamer: Optional["BaseStreamer"] = None,
            negative_prompt_ids: Optional[torch.Tensor] = None,
            negative_prompt_attention_mask: Optional[torch.Tensor] = None,
            use_model_defaults: Optional[bool] = None,
            # [MOD] expert config
            expert_temperature: Optional[float] = 1.0,
            expert_top_p: Optional[float] = 1.0,
            expert_use_cache: Optional[bool] = True,
            **kwargs,
    ) -> Union[GenerateOutput, torch.LongTensor]:
        # 1. Handle `generation_config` and kwargs that might update it, and validate the `.generate()` call
        self._validate_model_class()
        tokenizer = kwargs.pop("tokenizer", None)  # Pull this out first, we only use it for stopping criteria
        assistant_tokenizer = kwargs.pop("assistant_tokenizer", None)  # only used for assisted generation

        generation_config, model_kwargs = self._prepare_generation_config(
            generation_config, use_model_defaults, **kwargs
        )
        self._validate_model_kwargs(model_kwargs.copy())
        self._validate_assistant(assistant_model, tokenizer, assistant_tokenizer)

        # 2. Set generation parameters if not already defined
        if synced_gpus is None:
            synced_gpus = (is_deepspeed_zero3_enabled() or is_fsdp_managed_module(self)) and dist.get_world_size() > 1

        logits_processor = logits_processor if logits_processor is not None else LogitsProcessorList()
        stopping_criteria = stopping_criteria if stopping_criteria is not None else StoppingCriteriaList()

        accepts_attention_mask = "attention_mask" in set(inspect.signature(self.forward).parameters.keys())
        requires_attention_mask = "encoder_outputs" not in model_kwargs
        kwargs_has_attention_mask = model_kwargs.get("attention_mask", None) is not None

        # 3. Define model inputs
        inputs_tensor, model_input_name, model_kwargs = self._prepare_model_inputs(
            inputs, generation_config.bos_token_id, model_kwargs
        )
        batch_size = inputs_tensor.shape[0]

        device = inputs_tensor.device
        self._prepare_special_tokens(generation_config, kwargs_has_attention_mask, device=device)

        # decoder-only models must use left-padding for batched generation.
        if not self.config.is_encoder_decoder:
            # If `input_ids` was given, check if the last id in any sequence is `pad_token_id`
            # Note: If using, `inputs_embeds` this check does not work, because we want to be more hands-off.
            if (
                generation_config._pad_token_tensor is not None
                and batch_size > 1
                and len(inputs_tensor.shape) == 2
                and torch.sum(inputs_tensor[:, -1] == generation_config._pad_token_tensor) > 0
            ):
                logger.warning(
                    "A decoder-only architecture is being used, but right-padding was detected! For correct "
                    "generation results, please set `padding_side='left'` when initializing the tokenizer."
                )

        # 4. Define other model kwargs
        # decoder-only models with inputs_embeds forwarding must use caching (otherwise we can't detect whether we are
        # generating the first new token or not, and we only want to use the embeddings for the first new token)
        if not self.config.is_encoder_decoder and model_input_name == "inputs_embeds":
            generation_config.use_cache = True

        if not kwargs_has_attention_mask and requires_attention_mask and accepts_attention_mask:
            model_kwargs["attention_mask"] = self._prepare_attention_mask_for_generation(
                inputs_tensor, generation_config, model_kwargs
            )
        elif kwargs_has_attention_mask:
            # TODO (joao): generalize this check with other types of inputs
            if model_input_name == "input_ids" and len(model_kwargs["attention_mask"].shape) > 2:
                raise ValueError("`attention_mask` passed to `generate` must be 2D.")

        if self.config.is_encoder_decoder and "encoder_outputs" not in model_kwargs:
            # if model is encoder decoder encoder_outputs are created and added to `model_kwargs`
            model_kwargs = self._prepare_encoder_decoder_kwargs_for_generation(
                inputs_tensor, model_kwargs, model_input_name, generation_config
            )

        # 5. Prepare `input_ids` which will be used for auto-regressive generation
        if self.config.is_encoder_decoder:
            input_ids, model_kwargs = self._prepare_decoder_input_ids_for_generation(
                batch_size=batch_size,
                model_input_name=model_input_name,
                model_kwargs=model_kwargs,
                decoder_start_token_id=generation_config._decoder_start_token_tensor,
                device=inputs_tensor.device,
            )
        else:
            input_ids = inputs_tensor if model_input_name == "input_ids" else model_kwargs.pop("input_ids")

        if generation_config.token_healing:
            input_ids = self.heal_tokens(input_ids, tokenizer)

        if streamer is not None:
            streamer.put(input_ids.cpu())

        # 6. Prepare `max_length` depending on other stopping criteria.
        input_ids_length = input_ids.shape[-1]
        has_default_max_length = kwargs.get("max_length") is None and generation_config.max_length is not None
        has_default_min_length = kwargs.get("min_length") is None and generation_config.min_length is not None
        generation_config = self._prepare_generated_length(
            generation_config=generation_config,
            has_default_max_length=has_default_max_length,
            has_default_min_length=has_default_min_length,
            model_input_name=model_input_name,
            inputs_tensor=inputs_tensor,
            input_ids_length=input_ids_length,
        )

        # If the model supports `logits_to_keep` in forward(), set it to 1 to avoid computing the whole
        # logit matrix. This can save a lot of memory during the first forward pass. Note that assisted decoding
        # dynamically overrides this value as it can need more than the last token logits
        if self._supports_logits_to_keep() and "logits_to_keep" not in model_kwargs:
            model_kwargs["logits_to_keep"] = 1

        self._validate_generated_length(generation_config, input_ids_length, has_default_max_length)

        # 7. Prepare the cache.
        # - `model_kwargs` may be updated in place with a cache as defined by the parameters in `generation_config`.
        # - different models have a different cache name expected by the model (default = "past_key_values")
        # - `max_length`, prepared above, is used to determine the maximum cache length
        max_cache_length = generation_config.max_length - 1
        if (
            inputs_tensor.shape[1] != input_ids_length
            and model_input_name == "inputs_embeds"
            and not self.config.is_encoder_decoder
        ):
            max_cache_length += inputs_tensor.shape[1]
        self._prepare_cache_for_generation(
            generation_config, model_kwargs, assistant_model, batch_size, max_cache_length, device
        )

        # 8. determine generation mode
        generation_mode = generation_config.get_generation_mode(assistant_model)

        if streamer is not None and (generation_config.num_beams > 1):
            raise ValueError(
                "`streamer` cannot be used with beam search (yet!). Make sure that `num_beams` is set to 1."
            )

        if self.device.type != input_ids.device.type:
            warnings.warn(
                "You are calling .generate() with the `input_ids` being on a device type different"
                f" than your model's device. `input_ids` is on {input_ids.device.type}, whereas the model"
                f" is on {self.device.type}. You may experience unexpected behaviors or slower generation."
                " Please make sure that you have put `input_ids` to the"
                f" correct device by calling for example input_ids = input_ids.to('{self.device.type}') before"
                " running `.generate()`.",
                UserWarning,
            )

        # 9. prepare logits processors and stopping criteria
        prepared_logits_processor = self._get_logits_processor(
            generation_config=generation_config,
            input_ids_seq_length=input_ids_length,
            encoder_input_ids=inputs_tensor,
            prefix_allowed_tokens_fn=prefix_allowed_tokens_fn,
            logits_processor=logits_processor,
            device=inputs_tensor.device,
            model_kwargs=model_kwargs,
            negative_prompt_ids=negative_prompt_ids,
            negative_prompt_attention_mask=negative_prompt_attention_mask,
        )
        prepared_stopping_criteria = self._get_stopping_criteria(
            generation_config=generation_config, stopping_criteria=stopping_criteria, tokenizer=tokenizer, **kwargs
        )
        
        # [MOD] =======================================================>
        def prepare_expert_generation_config(_generation_config):
            _expert_generation_config = copy.deepcopy(_generation_config)
        
            _expert_generation_config.do_sample = True
            _expert_generation_config.temperature = expert_temperature
            _expert_generation_config.top_p = expert_top_p
            _expert_generation_config.use_cache = expert_use_cache
            
            return _expert_generation_config
        
        def prepare_expert_model_kwargs(_model_kwargs):
            _expert_model_kwargs = copy.deepcopy(_model_kwargs)
            
            _expert_model_kwargs['do_sample'] = True
            _expert_model_kwargs['temperature'] = expert_temperature
            _expert_model_kwargs['top_p'] = expert_top_p
            _expert_model_kwargs['use_cache'] = expert_use_cache
            
            return _expert_model_kwargs
        
        def prepare_expert_logits_processor(_expert_model, _expert_generation_config, _expert_model_kwargs):
            expert_logits_processor = _expert_model._get_logits_processor(
                generation_config=_expert_generation_config,
                input_ids_seq_length=input_ids_length,
                encoder_input_ids=inputs_tensor,
                prefix_allowed_tokens_fn=prefix_allowed_tokens_fn,
                logits_processor=LogitsProcessorList(),
                device=inputs_tensor.device,
                model_kwargs=_expert_model_kwargs,
            )
            return expert_logits_processor
        
        # 1. sec expert
        sec_generation_config = prepare_expert_generation_config(generation_config)
        sec_model_kwargs = prepare_expert_model_kwargs(model_kwargs)
        sec_logits_processor = prepare_expert_logits_processor(self.sec_model, sec_generation_config, sec_model_kwargs)
        # 2. corr expert
        corr_generation_config = prepare_expert_generation_config(generation_config)
        corr_model_kwargs = prepare_expert_model_kwargs(model_kwargs)
        corr_logits_processor = prepare_expert_logits_processor(self.corr_model, corr_generation_config, corr_model_kwargs)
        # 3. ama expert
        if self.need_ama_expert:
            ama_expert_model_kwargs = prepare_expert_model_kwargs(model_kwargs)
        else:
            ama_expert_model_kwargs = None
        # <======================================================= [MOD]

        # Set model_kwargs `use_cache` so we can use it later in forward runs
        model_kwargs["use_cache"] = generation_config.use_cache

        # 10. go into different generation modes
        assert generation_mode == GenerationMode.SAMPLE
        
        # 11. expand input_ids with `num_return_sequences` additional sequences per batch
        input_ids, model_kwargs = self._expand_inputs_for_generation(
            input_ids=input_ids,
            expand_size=generation_config.num_return_sequences,
            is_encoder_decoder=self.config.is_encoder_decoder,
            **model_kwargs,
        )
        
        # [MOD] =======================================================>
        _, sec_model_kwargs = self.sec_model._expand_inputs_for_generation(
            input_ids=None,
            expand_size=generation_config.num_return_sequences,
            is_encoder_decoder=self.sec_model.config.is_encoder_decoder,
            **sec_model_kwargs,
        )
        _, corr_model_kwargs = self.corr_model._expand_inputs_for_generation(
            input_ids=None,
            expand_size=generation_config.num_return_sequences,
            is_encoder_decoder=self.corr_model.config.is_encoder_decoder,
            **corr_model_kwargs,
        )
        
        if self.need_ama_expert:
            _, ama_expert_model_kwargs = self.ama_expert_model._expand_inputs_for_generation(
                input_ids=None,
                expand_size=generation_config.num_return_sequences,
                is_encoder_decoder=self.ama_expert_model.config.is_encoder_decoder,
                **ama_expert_model_kwargs,
            )
        # <======================================================= [MOD]

        # 12. run sample (it degenerates to greedy search when `generation_config.do_sample=False`)
        result = self.sample_with_experts(
            input_ids,
            logits_processor=prepared_logits_processor,
            stopping_criteria=prepared_stopping_criteria,
            generation_config=generation_config,
            synced_gpus=synced_gpus,
            streamer=streamer,
            # [MOD] expert config
            ## sec expert
            sec_logits_processor=sec_logits_processor,
            sec_model_kwargs=sec_model_kwargs,
            ## corr expert
            corr_logits_processor=corr_logits_processor,
            corr_model_kwargs=corr_model_kwargs,
            ## ama expert
            ama_expert_model_kwargs=ama_expert_model_kwargs,
            **model_kwargs,
        )

        # Convert to legacy cache format if requested
        if (
            generation_config.return_legacy_cache is True
            and hasattr(result, "past_key_values")
            and getattr(result.past_key_values, "to_legacy_cache") is not None
        ):
            result.past_key_values = result.past_key_values.to_legacy_cache()
        return result
    
    def sample_with_experts(
            self,
            input_ids: torch.LongTensor,
            logits_processor: LogitsProcessorList,
            stopping_criteria: StoppingCriteriaList,
            generation_config: GenerationConfig,
            synced_gpus: bool,
            streamer: Optional["BaseStreamer"],
            # [MOD] expert config
            ## sec expert
            sec_logits_processor: LogitsProcessorList,
            sec_model_kwargs: Dict[str, Any],
            ## corr expert
            corr_logits_processor: LogitsProcessorList,
            corr_model_kwargs: Dict[str, Any],
            ## ama expert
            ama_expert_model_kwargs: Optional[Dict[str, Any]],
            **model_kwargs,
    ) -> Union[SampleOutput, torch.LongTensor]:
            
        # init values
        pad_token_id = generation_config._pad_token_tensor
        output_attentions = generation_config.output_attentions
        output_hidden_states = generation_config.output_hidden_states
        output_scores = generation_config.output_scores
        output_logits = generation_config.output_logits
        return_dict_in_generate = generation_config.return_dict_in_generate
        has_eos_stopping_criteria = any(hasattr(criteria, "eos_token_id") for criteria in stopping_criteria)
        do_sample = generation_config.do_sample

        # init attention / hidden states / scores tuples
        scores = () if (return_dict_in_generate and output_scores) else None
        raw_logits = () if (return_dict_in_generate and output_logits) else None
        decoder_attentions = () if (return_dict_in_generate and output_attentions) else None
        cross_attentions = () if (return_dict_in_generate and output_attentions) else None
        decoder_hidden_states = () if (return_dict_in_generate and output_hidden_states) else None

        # if model is an encoder-decoder, retrieve encoder attention weights and hidden states
        if return_dict_in_generate and self.config.is_encoder_decoder:
            encoder_attentions = model_kwargs["encoder_outputs"].get("attentions") if output_attentions else None
            encoder_hidden_states = (
                model_kwargs["encoder_outputs"].get("hidden_states") if output_hidden_states else None
            )

        # keep track of which sequences are already finished
        batch_size, cur_len = input_ids.shape
        this_peer_finished = False
        unfinished_sequences = torch.ones(batch_size, dtype=torch.long, device=input_ids.device)
        model_kwargs = self._get_initial_cache_position(input_ids, model_kwargs)
        
        # [MOD] =======================================================>
        sec_model_kwargs = self._get_initial_cache_position(input_ids, sec_model_kwargs)
        corr_model_kwargs = self._get_initial_cache_position(input_ids, corr_model_kwargs)
        ama_expert_model_kwargs = self._get_initial_cache_position(input_ids, ama_expert_model_kwargs) if self.need_ama_expert else None
        # <======================================================= [MOD]

        model_forward = self.__call__
        if isinstance(model_kwargs.get("past_key_values"), Cache):
            is_compileable = model_kwargs["past_key_values"].is_compileable and self._supports_static_cache
            if getattr(self, "hf_quantizer", None) is not None:
                is_compileable &= self.hf_quantizer.is_compileable
            is_compileable = is_compileable and not generation_config.disable_compile
            if is_compileable and (
                self.device.type == "cuda" or generation_config.compile_config._compile_all_devices
            ):
                os.environ["TOKENIZERS_PARALLELISM"] = "0"
                model_forward = self.get_compiled_call(generation_config.compile_config)

        if generation_config.prefill_chunk_size is not None:
            model_kwargs = self._prefill_chunking(input_ids, generation_config, **model_kwargs)
            is_prefill = False
        else:
            is_prefill = True

        while self._has_unfinished_sequences(this_peer_finished, synced_gpus, device=input_ids.device):
            # prepare model inputs
            model_inputs = self.prepare_inputs_for_generation(input_ids, **model_kwargs)

            # prepare variable output controls (note: some models won't accept all output controls)
            model_inputs.update({"output_attentions": output_attentions} if output_attentions else {})
            model_inputs.update({"output_hidden_states": output_hidden_states} if output_hidden_states else {})

            # [MOD] =======================================================>
            step_start_time = time.perf_counter()
            # <======================================================= [MOD]
            
            if is_prefill:
                outputs = self(**model_inputs, return_dict=True)
                is_prefill = False
            else:
                outputs = model_forward(**model_inputs, return_dict=True)

            # synced_gpus: don't waste resources running the code we don't need; kwargs must be updated before skipping
            model_kwargs = self._update_model_kwargs_for_generation(
                outputs,
                model_kwargs,
                is_encoder_decoder=self.config.is_encoder_decoder,
            )

            if synced_gpus and this_peer_finished:
                continue

            # Copy is needed to avoid keeping a hanging ref to outputs.logits which may be very large for first iteration
            # (the clone itself is always small)
            next_token_logits = outputs.logits[:, -1, :].to(copy=True, dtype=torch.float32, device=input_ids.device)

            # pre-process distribution
            next_token_scores = logits_processor(input_ids, next_token_logits.clone())
            
            # Store scores, attentions and hidden_states when required
            if return_dict_in_generate:
                if output_scores:
                    scores += (next_token_scores,)
                if output_logits:
                    raw_logits += (next_token_logits,)
                if output_attentions:
                    decoder_attentions += (
                        (outputs.decoder_attentions,) if self.config.is_encoder_decoder else (outputs.attentions,)
                    )
                    if self.config.is_encoder_decoder:
                        cross_attentions += (outputs.cross_attentions,)

                if output_hidden_states:
                    decoder_hidden_states += (
                        (outputs.decoder_hidden_states,)
                        if self.config.is_encoder_decoder
                        else (outputs.hidden_states,)
                    )

            # [MOD] =======================================================>
            # 1. forward of expert models
            sec_model_inputs = self.sec_model.prepare_inputs_for_generation(input_ids, **sec_model_kwargs)
            sec_model_inputs.update({"output_attentions": output_attentions} if output_attentions else {})
            sec_model_inputs.update({"output_hidden_states": output_hidden_states} if output_hidden_states else {})
            sec_outputs = self.sec_model(**sec_model_inputs, return_dict=True)
            
            corr_model_inputs = self.corr_model.prepare_inputs_for_generation(input_ids, **corr_model_kwargs)
            corr_model_inputs.update({"output_attentions": output_attentions} if output_attentions else {})
            corr_model_inputs.update({"output_hidden_states": output_hidden_states} if output_hidden_states else {})
            corr_outputs = self.corr_model(**corr_model_inputs, return_dict=True)
            
            ama_expert_outputs = None
            if self.need_ama_expert:
                ama_expert_model_inputs = self.ama_expert_model.prepare_inputs_for_generation(input_ids, **ama_expert_model_kwargs)
                ama_expert_model_inputs.update({"output_attentions": output_attentions} if output_attentions else {})
                ama_expert_model_inputs.update({"output_hidden_states": output_hidden_states} if output_hidden_states else {})
                ama_expert_outputs = self.ama_expert_model(**ama_expert_model_inputs, return_dict=True)
            
            # 2. update model kwargs of expert models
            sec_model_kwargs = self.sec_model._update_model_kwargs_for_generation(
                sec_outputs, sec_model_kwargs, is_encoder_decoder=self.sec_model.config.is_encoder_decoder
            )
            corr_model_kwargs = self.corr_model._update_model_kwargs_for_generation(
                corr_outputs, corr_model_kwargs, is_encoder_decoder=self.corr_model.config.is_encoder_decoder
            )
            
            if self.need_ama_expert:
                ama_expert_model_kwargs = self.ama_expert_model._update_model_kwargs_for_generation(
                    ama_expert_outputs, ama_expert_model_kwargs, is_encoder_decoder=self.ama_expert_model.config.is_encoder_decoder
                )
            
            # 3. get next token logits of expert models
            sec_next_token_logits = sec_outputs.logits[:, -1, :].to(copy=True, dtype=torch.float32, device=input_ids.device)
            corr_next_token_logits = corr_outputs.logits[:, -1, :].to(copy=True, dtype=torch.float32, device=input_ids.device)
            ama_expert_next_token_logits = ama_expert_outputs.logits[:, -1, :].to(copy=True, dtype=torch.float32, device=input_ids.device) \
                if self.need_ama_expert else None
            
            # 4. token selection
            next_tokens = self.select_next_token(
                input_ids=input_ids, 
                # next token logits
                base_next_token_logits=next_token_logits, 
                sec_next_token_logits=sec_next_token_logits, 
                corr_next_token_logits=corr_next_token_logits,
                ama_sec_next_token_logits=ama_expert_next_token_logits,
                ama_corr_next_token_logits=copy.deepcopy(ama_expert_next_token_logits),
                # logits processor
                base_logits_processor=logits_processor, 
                sec_logits_processor=sec_logits_processor,
                corr_logits_processor=corr_logits_processor
            )
            
            step_end_time = time.perf_counter()
            self.time_tracker['step_total_time'] += (step_end_time - step_start_time)
            self.time_tracker['call_count'] += 1
            # <======================================================= [MOD]

            # finished sentences should have their next token be a padding token
            if has_eos_stopping_criteria:
                next_tokens = next_tokens * unfinished_sequences + pad_token_id * (1 - unfinished_sequences)

            # update generated ids, model inputs, and length for next step
            input_ids = torch.cat([input_ids, next_tokens[:, None]], dim=-1)
            if streamer is not None:
                streamer.put(next_tokens.cpu())

            unfinished_sequences = unfinished_sequences & ~stopping_criteria(input_ids, scores)
            this_peer_finished = unfinished_sequences.max() == 0
            cur_len += 1

            # This is needed to properly delete outputs.logits which may be very large for first iteration
            # Otherwise a reference to outputs is kept which keeps the logits alive in the next iteration
            del outputs

        if streamer is not None:
            streamer.end()

        if return_dict_in_generate:
            if self.config.is_encoder_decoder:
                return GenerateEncoderDecoderOutput(
                    sequences=input_ids,
                    scores=scores,
                    logits=raw_logits,
                    encoder_attentions=encoder_attentions,
                    encoder_hidden_states=encoder_hidden_states,
                    decoder_attentions=decoder_attentions,
                    cross_attentions=cross_attentions,
                    decoder_hidden_states=decoder_hidden_states,
                    past_key_values=model_kwargs.get("past_key_values"),
                )
            else:
                return GenerateDecoderOnlyOutput(
                    sequences=input_ids,
                    scores=scores,
                    logits=raw_logits,
                    attentions=decoder_attentions,
                    hidden_states=decoder_hidden_states,
                    past_key_values=model_kwargs.get("past_key_values"),
                )
        else:
            return input_ids


class CodeGenCoSecCorr(CoSecCorrModel, CodeGenForCausalLM):
    def __init__(self, config):
        super().__init__(config)


class CodeLlamaCoSecCorr(CoSecCorrModel, LlamaForCausalLM):
    def __init__(self, config):
        super().__init__(config)


class Qwen3CoSecCorr(CoSecCorrModel, Qwen3ForCausalLM):
    def __init__(self, config):
        super().__init__(config)


class StarCoderCoSecCorr(CoSecCorrModel, GPTBigCodeForCausalLM):
    def __init__(self, config):
        super().__init__(config)
