import os
import json
from typing import Optional, List, Tuple
from dataclasses import dataclass, field, asdict

import torch
from transformers import TrainingArguments, HfArgumentParser

from utils import CWES_TRAINED


@dataclass
class ModelArguments:
    """Model related parameters."""
    
    base_model: str = field(default=None, metadata={"help": "Path or HuggingFace Hub name of the base model"})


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
    
    strategy: str = field(default="sft", metadata={"help": "Training strategy: 'sft' or 'dpo'"})
    beta: float = field(default=0.3, metadata={"help": "Beta parameter for DPO"})
    
    def __post_init__(self):
        if self.strategy not in ["sft", "dpo"]:
            raise ValueError(f"strategy must be 'sft' or 'dpo', but got: {self.strategy}")


# ================== Runtime Config ==================


class TrainingRuntimeConfig:
    """Runtime configuration for training."""
    
    # Key fields from TrainingArguments to log and save
    KEY_TRAINING_FIELDS = [
        'resume_from_checkpoint', 'output_dir', 'num_train_epochs', 
        'per_device_train_batch_size', 'gradient_accumulation_steps', 
        'learning_rate', 'warmup_steps', 'lr_scheduler_type', 
        'weight_decay', 'adam_epsilon', 'max_grad_norm', 
        'logging_steps', 'save_strategy', 
        'seed'
    ]
    
    def __init__(
        self, 
        model_args: ModelArguments, 
        data_args: DataArguments,
        lora_args: LoraArguments,
        training_args: StandardTrainingArguments,
        custom_args: CustomTrainingArguments,
        device=None
    ):
        # 1. All Arguments
        self.model_args = model_args
        self.data_args = data_args
        self.lora_args = lora_args
        self.training_args = training_args
        self.custom_args = custom_args
        
        # 2. Runtime Infos
        self.device = device

    def __getattr__(self, name):
        for args in [self.model_args, self.data_args, self.lora_args, self.training_args, self.custom_args]:
            if hasattr(args, name):
                return getattr(args, name)
        raise AttributeError(f"'TrainingRuntimeConfig' object has no attribute '{name}'")

    def __str__(self):
        return str(self.__dict__)

    def log(self, logger):
        logger.info("=" * 20 + " Training Runtime Configuration " + "=" * 20)
        
        # Log simple dataclass arguments
        simple_sections = {
            "Model Arguments": self.model_args,
            "Data Arguments": self.data_args,
            "LoRA Arguments": self.lora_args,
            "Custom Arguments": self.custom_args,
        }

        for title, args_obj in simple_sections.items():
            logger.info(f"{title}:")
            for k, v in sorted(asdict(args_obj).items()):
                logger.info(f"  {k}: {v}")
        
        # Log key training arguments (TrainingArguments has many fields)
        logger.info("Training Arguments (key):")
        for k in self.KEY_TRAINING_FIELDS:
            if hasattr(self.training_args, k):
                logger.info(f"  {k}: {getattr(self.training_args, k)}")
        
        logger.info("Runtime Info:")
        logger.info(f"  device: {self.device}")

        logger.info("=" * 71)

    def save(self) -> str:
        # Only save key training arguments
        final_config = {
            "model_args": asdict(self.model_args),
            "data_args": asdict(self.data_args),
            "lora_args": asdict(self.lora_args),
            "training_args": {
                k: getattr(self.training_args, k) 
                for k in self.KEY_TRAINING_FIELDS 
                if hasattr(self.training_args, k)
            },
            "custom_args": asdict(self.custom_args),
            "runtime_info": {"device": str(self.device)}
        }
        save_path = os.path.join(self.output_dir, "training_config.json")
        with open(save_path, 'w', encoding='utf-8') as f:
            json.dump(final_config, f, indent=2, ensure_ascii=False)
        return save_path


# ================== YAML Config Loader ==================


def load_args_from_yaml(
    yaml_path: Optional[str] = None
) -> Tuple[ModelArguments, DataArguments, LoraArguments, StandardTrainingArguments, CustomTrainingArguments]:
    """Load arguments from a YAML config file."""
    parser = HfArgumentParser((
        ModelArguments, 
        DataArguments, 
        LoraArguments, 
        StandardTrainingArguments, 
        CustomTrainingArguments
    ))
    
    if yaml_path and os.path.exists(yaml_path):
        model_args, data_args, lora_args, training_args, custom_args = parser.parse_yaml_file(yaml_path)
    else:
        model_args, data_args, lora_args, training_args, custom_args = parser.parse_args_into_dataclasses()
    
    return model_args, data_args, lora_args, training_args, custom_args


def build_runtime_config(
    model_args: ModelArguments,
    data_args: DataArguments,
    lora_args: LoraArguments,
    training_args: StandardTrainingArguments,
    custom_args: CustomTrainingArguments,
) -> TrainingRuntimeConfig:
    return TrainingRuntimeConfig(
        model_args=model_args,
        data_args=data_args,
        lora_args=lora_args,
        training_args=training_args,
        custom_args=custom_args,
        device=torch.device('cuda' if torch.cuda.is_available() else 'cpu'),
    )
