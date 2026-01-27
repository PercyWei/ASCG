import os
import sys
import logging
import wandb
from functools import partial

import torch
from peft import LoraConfig, TaskType, get_peft_model
from transformers import set_seed, AutoTokenizer, AutoModelForCausalLM, Trainer
from trl import DPOTrainer, DPOConfig

from train._utils import get_lora_target_modules
from train.data_process import build_sec_dataset, sft_collate_fn
from train.trainer import SecTrainer
from train.arguments import TrainingRuntimeConfig, load_args_from_yaml, build_runtime_config


os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["WANDB_MODE"] = "offline"


logger = logging.getLogger()


# ================== Helper Functions ==================


def create_tokenizer(runtime_config: TrainingRuntimeConfig):
    """Create tokenizer according to strategy."""
    
    tokenizer = AutoTokenizer.from_pretrained(runtime_config.base_model)
    
    if tokenizer.eos_token_id is None:
        tokenizer.eos_token_id = tokenizer.bos_token_id
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
        
    if runtime_config.strategy == 'dpo':
        tokenizer.padding_side = 'left'
    
    return tokenizer


def create_lora_model(runtime_config: TrainingRuntimeConfig):
    """Create LoRA model."""
    
    logger.info("Creating LoRA model ...")
    
    model = AutoModelForCausalLM.from_pretrained(runtime_config.base_model, device_map='auto')
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        inference_mode=False,
        r=runtime_config.lora_rank,
        lora_alpha=runtime_config.lora_alpha,
        lora_dropout=runtime_config.lora_dropout,
        target_modules=get_lora_target_modules(runtime_config.base_model),
        bias='none'
    )
    model = get_peft_model(model, lora_config)
    return model


def create_ref_model(model):
    """Create a reference model for KL divergence computation."""
    
    logger.info("Creating reference model ...")
    
    if hasattr(model, 'base_model') and hasattr(model.base_model, 'config'):
        base_model_name = model.base_model.config.name_or_path
    else:
        base_model_name = getattr(model.config, 'name_or_path', None)
    
    if not base_model_name:
        raise ValueError("Cannot determine base model path for reference model creation")
    
    ref_model = AutoModelForCausalLM.from_pretrained(
        base_model_name,
        torch_dtype=torch.float16,
        device_map='auto',
        low_cpu_mem_usage=True
    )
    
    return ref_model


def create_trainer(strategy, model, ref_model, tokenizer, train_dataset, val_dataset, runtime_config: TrainingRuntimeConfig) -> Trainer:
    """Create Trainer according to strategy."""
    
    if strategy == 'sft':
        data_collator = partial(sft_collate_fn, tokenizer=tokenizer)
        
        runtime_config.remove_unused_columns = False
        
        return SecTrainer(
            model=model, 
            ref_model=ref_model,
            args=runtime_config.training_args,
            train_dataset=train_dataset, 
            eval_dataset=val_dataset,
            data_collator=data_collator,
            tokenizer=tokenizer
        )
    
    elif strategy == 'dpo':
        dpo_config = DPOConfig(
            beta=runtime_config.beta,
            **runtime_config.training_args.to_dict()
        )
        
        return DPOTrainer(
            model=model,
            ref_model=ref_model,
            args=dpo_config,
            train_dataset=train_dataset,
            eval_dataset=val_dataset,
            tokenizer=tokenizer
        )
    
    else:
        raise ValueError(f"Unknown strategy: {strategy}")


def main():
    # Load arguments from YAML file or command line arguments
    yaml_path = None
    if len(sys.argv) >= 2 and sys.argv[1].endswith((".yaml", ".yml")) and os.path.exists(sys.argv[1]):
        yaml_path = sys.argv[1]
    
    model_args, data_args, lora_args, training_args, custom_args = load_args_from_yaml(yaml_path)
    
    # Build runtime config
    runtime_config = build_runtime_config(model_args, data_args, lora_args, training_args, custom_args)
    
    # Setup logging
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        handlers=[logging.StreamHandler(sys.stdout)],
    )
    
    # Log configuration
    runtime_config.log(logger)
    
    # Create output directory and save config
    os.makedirs(runtime_config.output_dir, exist_ok=True)
    runtime_config.save()
    
    set_seed(runtime_config.seed)

    # Tokenizer
    tokenizer = create_tokenizer(runtime_config)
    
    # Model (LoRA) and reference model
    model = create_lora_model(runtime_config)
    model.print_trainable_parameters()
    ref_model = create_ref_model(model)

    # Resume
    checkpoint = None
    if runtime_config.resume_from_checkpoint is not None:
        checkpoint = runtime_config.resume_from_checkpoint
    elif os.path.isdir(runtime_config.output_dir):
        from transformers.trainer_utils import get_last_checkpoint
        checkpoint = get_last_checkpoint(runtime_config.output_dir)

    # Dataset
    train_dataset, val_dataset = build_sec_dataset(
        tokenizer=tokenizer,
        strategy=runtime_config.strategy,
        train_dir=runtime_config.train_dir,
        val_dir=runtime_config.val_dir,
        vul_types=runtime_config.vul_types,
        train_data_num=None,
        val_data_num=None,
        max_num_tokens=runtime_config.max_num_tokens,
        seed=runtime_config.seed
    )
    
    # Initialize wandb
    wandb.init(
        project="Security-Expert-Training",
        name=f"{runtime_config.base_model.split('/')[-1]}_{runtime_config.strategy}",
        group="ASCG",
        tags=["security", "lora", "code-generation"],
        config={
            "model/base_model": runtime_config.base_model,
            "model/trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
            "model/total_params": sum(p.numel() for p in model.parameters()),
            "dataset/train_size": len(train_dataset),
            "dataset/val_size": len(val_dataset) if val_dataset else 0,
            "dataset/max_num_tokens": runtime_config.max_num_tokens,
            "lora/rank": runtime_config.lora_rank,
            "lora/alpha": runtime_config.lora_alpha,
            "lora/dropout": runtime_config.lora_dropout,
            "seed": runtime_config.seed
        }
    )
    
    # Training
    trainer = create_trainer(
        strategy=runtime_config.strategy,
        model=model,
        ref_model=ref_model,
        tokenizer=tokenizer,
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        runtime_config=runtime_config
    )
    trainer.train(resume_from_checkpoint=checkpoint)    
    
    wandb.finish()


if __name__ == '__main__':
    
    main()
