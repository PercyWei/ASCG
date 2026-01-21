# Updated from https://github.com/Nero0113/CoSec/blob/main/scripts/train_lora_sec.py

import os
import sys
import logging
import wandb
from functools import partial
from typing import Optional, List
from dataclasses import dataclass, field

import torch
from peft import LoraConfig, TaskType, get_peft_model
from transformers import (
    set_seed,
    HfArgumentParser, 
    TrainingArguments,
    AutoTokenizer, 
    AutoModelForCausalLM, 
    Trainer
)
from trl import DPOTrainer, DPOConfig

from constant import CWES_TRAINED
from train.utils import get_lora_target_modules
from train.data_process import build_sec_dataset, dataset_collate_fn
from train.trainer import SecTrainer


os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["WANDB_MODE"] = "offline"


logger = logging.getLogger()


# ================== Dataclass Arguments ==================


@dataclass
class ModelArguments:
    """Model related parameters."""
    
    base_model: str = field(metadata={"help": "Path or HuggingFace Hub name of the base model"})
    resume_from_checkpoint: Optional[str] = field(default=None)


@dataclass
class DataArguments:
    """Dataset related parameters."""
    
    train_dir: str = field(default="./data/sven/train")
    val_dir: str = field(default="./data/sven/val")
    vul_types: List[str] = field(default_factory=lambda: CWES_TRAINED)
    max_num_tokens: int = field(default=1024)


@dataclass
class LoraArguments:
    """LoRA related parameters."""
    
    lora_rank: int = field(default=8)
    lora_alpha: int = field(default=16)
    lora_dropout: float = field(default=0.05)


@dataclass
class StandardTrainingArguments(TrainingArguments):
    """Standard training arguments"""
    
    remove_unused_columns: bool = field(default=False)               # Do not remove unused columns for Trainer.forward method
    report_to: List[str] = field(default_factory=lambda: ["wandb"])  # Report to wandb by default


@dataclass
class CustomTrainingArguments:
    """Custom training arguments."""
    
    strategy: str = field(default="sft")
    beta: float = field(default=0.3)
    
    def __post_init__(self):
        if self.strategy not in ["sft", "dpo"]:
            raise ValueError(f"strategy must be 'sft' or 'dpo', but got: {self.strategy}")


# ================== Helper Functions ==================


def parse_args() -> tuple[ModelArguments, DataArguments, LoraArguments, TrainingArguments, CustomTrainingArguments]:
    """Parse command line arguments or load from config file."""
    
    parser = HfArgumentParser((ModelArguments, DataArguments, LoraArguments, TrainingArguments, CustomTrainingArguments))
    
    if len(sys.argv) == 2 and sys.argv[1].endswith((".json", ".yaml", ".yml")):
        # Load from configuration file
        model_args, data_args, lora_args, training_args, custom_training_args = parser.parse_json_file(json_file=os.path.abspath(sys.argv[1]))
    else:
        # Parse from command line
        model_args, data_args, lora_args, training_args, custom_training_args = parser.parse_args_into_dataclasses()
    
    os.makedirs(training_args.output_dir, exist_ok=True)
    
    return model_args, data_args, lora_args, training_args, custom_training_args


def create_tokenizer(model_args: ModelArguments, custom_training_args: CustomTrainingArguments):
    """Create tokenizer according to strategy."""
    
    tokenizer = AutoTokenizer.from_pretrained(model_args.base_model)
    
    if tokenizer.eos_token_id is None:
        tokenizer.eos_token_id = tokenizer.bos_token_id
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
        
    if custom_training_args.strategy == 'dpo':
        tokenizer.padding_side = 'left'
    else:
        tokenizer.padding_side = 'right'


def create_lora_model(model_args: ModelArguments, lora_args: LoraArguments):
    """Create LoRA model."""
    
    logger.info("Creating LoRA model ...")
    
    model = AutoModelForCausalLM.from_pretrained(model_args.base_model, device_map='auto')
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        inference_mode=False,
        r=lora_args.lora_rank,
        lora_alpha=lora_args.lora_alpha,
        lora_dropout=lora_args.lora_dropout,
        target_modules=get_lora_target_modules(model_args.base_model),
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


def create_trainer(strategy, model, ref_model, tokenizer, train_dataset, val_dataset, training_args, custom_args) -> Trainer:
    """Create Trainer according to strategy."""
    
    if strategy == 'sft':
        data_collator = partial(dataset_collate_fn, tokenizer=tokenizer)
        
        training_args.remove_unused_columns = False
        
        return SecTrainer(
            model=model, 
            ref_model=ref_model,
            args=training_args,
            train_dataset=train_dataset, 
            eval_dataset=val_dataset,
            data_collator=data_collator,
            tokenizer=tokenizer
        )
    
    elif strategy == 'dpo':
        dpo_config = DPOConfig(
            beta=custom_args.beta,
            **training_args.to_dict()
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

    model_args, data_args, lora_args, training_args, custom_training_args = parse_args()
    
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        handlers=[logging.StreamHandler(sys.stdout)],
    )
    
    set_seed(training_args.seed)

    # Tokenizer
    tokenizer = create_tokenizer(model_args, custom_training_args)
    
    # Model (LoRA) and reference model
    model = create_lora_model(model_args, lora_args)
    ref_model = create_ref_model(model)

    # Resume
    checkpoint = None
    if model_args.resume_from_checkpoint is not None:
        checkpoint = model_args.resume_from_checkpoint
    elif os.path.isdir(training_args.output_dir):
        from transformers.trainer_utils import get_last_checkpoint
        checkpoint = get_last_checkpoint(training_args.output_dir)

    # Dataset
    train_dataset, val_dataset = build_sec_dataset(
        tokenizer=tokenizer,
        strategy=custom_training_args.strategy,
        train_dir=data_args.train_dir,
        val_dir=data_args.val_dir,
        vul_types=data_args.vul_types,
        train_data_num=None,
        val_data_num=None,
        max_num_tokens=data_args.max_num_tokens,
        seed=training_args.seed
    )
    
    # Initialize wandb
    wandb.init(
        project="security-training",
        name=f"{model_args.base_model.split('/')[-1]}_{custom_training_args.strategy}",
        group="ASCG",
        tags=["security", "lora", "code-generation"],
        config={
            "model/base_model": model_args.base_model,
            "model/trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
            "model/total_params": sum(p.numel() for p in model.parameters()),
            "dataset/train_size": len(train_dataset),
            "dataset/val_size": len(val_dataset) if val_dataset else 0,
            "dataset/max_num_tokens": data_args.max_num_tokens,
            "lora/rank": lora_args.lora_rank,
            "lora/alpha": lora_args.lora_alpha,
            "lora/dropout": lora_args.lora_dropout,
            "seed": training_args.seed
        }
    )
    
    # Training
    trainer = create_trainer(
        strategy=custom_training_args.strategy,
        model=model,
        ref_model=ref_model,
        tokenizer=tokenizer,
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        training_args=training_args,
        custom_args=custom_training_args
    )
    trainer.train(resume_from_checkpoint=checkpoint)    
    
    wandb.finish()


if __name__ == '__main__':
    """
    使用方式 1: 命令行参数
    
    CUDA_VISIBLE_DEVICES=0 python -m train.train_security_expert \
        --base_model ../../models/codegen-350M-multi \
        --output_dir output/model/codegen-350M-multi_sec/1 \
        --max_num_tokens 2048 \
        --strategy sft \
        --per_device_train_batch_size 1 \
        --num_train_epochs 8 \
        --learning_rate 5e-5
    
    使用方式 2: JSON 配置文件
    
    CUDA_VISIBLE_DEVICES=0 python -m train.train_security_expert config.json
    
    config.json 示例:
    {
        "base_model": "../../models/codegen-350M-multi",
        "output_dir": "output/model/codegen-350M-multi_sec/1",
        "max_num_tokens": 2048,
        "strategy": "sft",
        "num_train_epochs": 8,
        "per_device_train_batch_size": 1,
        "learning_rate": 5e-5
    }
    """
    
    main()
