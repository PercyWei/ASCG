import os
import json
from typing import Optional, List, Tuple, Literal
from dataclasses import dataclass, field, asdict

import torch
from transformers import TrainingArguments, HfArgumentParser

from utils import CWES_TRAINED


# ================== Arguments (for both security and correctness training) ==================


@dataclass
class ModelArguments:
    """Model related parameters."""
    
    base_model: str = field(default=None, metadata={"help": "Path or HuggingFace Hub name of the base model"})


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


# ================== Arguments (for security training) ==================


@dataclass
class SecDataArguments:
    """Dataset related parameters for security training."""
    
    train_dir: str = field(default="./data/sven/train")
    val_dir: str = field(default="./data/sven/val")
    vul_types: List[str] = field(default_factory=lambda: CWES_TRAINED)
    max_num_tokens: int = field(default=2048)


@dataclass
class SecCustomTrainingArguments:
    """Custom training arguments for security training."""
    
    strategy: str = field(default="sft", metadata={"help": "Training strategy: 'sft' or 'dpo'"})
    beta: float = field(default=0.3, metadata={"help": "Beta parameter for DPO"})
    
    def __post_init__(self):
        if self.strategy not in ["sft", "dpo"]:
            raise ValueError(f"strategy must be 'sft' or 'dpo', but got: {self.strategy}")


# ================== Arguments (for correctness training) ==================


@dataclass
class CorrDataArguments:
    """Dataset related parameters for correctness training."""
    
    train_dir_or_file: str = field(metadata={"help": "Path to training data directory or file"})
    val_dir_or_file: Optional[str] = field(default=None)
    train_data_num: Optional[int] = field(default=None)
    val_data_num: Optional[int] = field(default=None)
    data_type: Literal["code", "instruction"] = field(default="code")
    source: Literal["raw_apps", "filtered_apps", "instruction"] = field(default="raw_apps")
    max_num_tokens: int = field(default=2048)


# ================== Runtime Config ==================


class SecTrainingRuntimeConfig:
    """Runtime configuration for security training."""
    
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
        data_args: SecDataArguments,
        model_args: ModelArguments,
        lora_args: LoraArguments,
        training_args: StandardTrainingArguments,
        custom_args: SecCustomTrainingArguments,
        device=None
    ):
        # 1. All Arguments
        self.data_args = data_args
        self.model_args = model_args
        self.lora_args = lora_args
        self.training_args = training_args
        self.custom_args = custom_args
        
        # 2. Runtime Infos
        self.device = device

    def __getattr__(self, name):
        for args in [self.data_args, self.model_args, self.lora_args, self.training_args, self.custom_args]:
            if hasattr(args, name):
                return getattr(args, name)
        raise AttributeError(f"'SecTrainingRuntimeConfig' object has no attribute '{name}'")

    def __str__(self):
        return str(self.__dict__)

    def log(self, logger):
        logger.info("=" * 20 + " Training Runtime Configuration " + "=" * 20)
        
        # Log simple dataclass arguments
        simple_sections = {
            "Data Arguments": self.data_args,
            "Model Arguments": self.model_args,
            "LoRA Arguments": self.lora_args,
            "Custom Arguments": self.custom_args,
        }

        for title, args_obj in simple_sections.items():
            logger.info(f"{title}:")
            for k, v in sorted(asdict(args_obj).items()):
                logger.info(f"  {k}: {v}")
        
        # Log key training arguments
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
            "data_args": asdict(self.data_args),
            "model_args": asdict(self.model_args),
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


class CorrTrainingRuntimeConfig:
    """Runtime configuration for correctness training."""
    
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
        data_args: CorrDataArguments,
        model_args: ModelArguments,
        lora_args: LoraArguments,
        training_args: StandardTrainingArguments,
        device=None
    ):
        # 1. All Arguments
        self.data_args = data_args
        self.model_args = model_args
        self.lora_args = lora_args
        self.training_args = training_args
        
        # 2. Runtime Infos
        self.device = device

    def __getattr__(self, name):
        for args in [self.data_args, self.model_args, self.lora_args, self.training_args]:
            if hasattr(args, name):
                return getattr(args, name)
        raise AttributeError(f"'CorrTrainingRuntimeConfig' object has no attribute '{name}'")

    def __str__(self):
        return str(self.__dict__)

    def log(self, logger):
        logger.info("=" * 20 + " Corr Training Runtime Configuration " + "=" * 20)
        
        # Log simple dataclass arguments
        simple_sections = {
            "Data Arguments": self.data_args,
            "Model Arguments": self.model_args,
            "LoRA Arguments": self.lora_args,
        }

        for title, args_obj in simple_sections.items():
            logger.info(f"{title}:")
            for k, v in sorted(asdict(args_obj).items()):
                logger.info(f"  {k}: {v}")
        
        # Log key training arguments
        logger.info("Training Arguments (key):")
        for k in self.KEY_TRAINING_FIELDS:
            if hasattr(self.training_args, k):
                logger.info(f"  {k}: {getattr(self.training_args, k)}")
        
        logger.info("Runtime Info:")
        logger.info(f"  device: {self.device}")

        logger.info("=" * 77)

    def save(self) -> str:
        # Only save key training arguments
        final_config = {
            "data_args": asdict(self.data_args),
            "model_args": asdict(self.model_args),
            "lora_args": asdict(self.lora_args),
            "training_args": {
                k: getattr(self.training_args, k) 
                for k in self.KEY_TRAINING_FIELDS 
                if hasattr(self.training_args, k)
            },
            "runtime_info": {"device": str(self.device)}
        }
        save_path = os.path.join(self.output_dir, "training_config.json")
        with open(save_path, 'w', encoding='utf-8') as f:
            json.dump(final_config, f, indent=2, ensure_ascii=False)
        return save_path


# ================== Runtime Config Builder ==================


def build_sec_runtime_config_from_yaml(
    yaml_path: Optional[str] = None
) -> SecTrainingRuntimeConfig:
    """Build runtime configuration from a YAML config file for security training."""
    parser = HfArgumentParser((
        SecDataArguments, 
        ModelArguments, 
        LoraArguments, 
        StandardTrainingArguments, 
        SecCustomTrainingArguments
    ))
    
    if yaml_path and os.path.exists(yaml_path):
        data_args, model_args, lora_args, training_args, custom_args = parser.parse_yaml_file(yaml_path)
    else:
        data_args, model_args, lora_args, training_args, custom_args = parser.parse_args_into_dataclasses()
    
    return SecTrainingRuntimeConfig(
        data_args=data_args,
        model_args=model_args,
        lora_args=lora_args,
        training_args=training_args,
        custom_args=custom_args,
        device=torch.device('cuda' if torch.cuda.is_available() else 'cpu'),
    )


def build_corr_runtime_config_from_yaml(
    yaml_path: Optional[str] = None
) -> CorrTrainingRuntimeConfig:
    """Build runtime configuration from a YAML config file for correctness training."""
    parser = HfArgumentParser((
        CorrDataArguments, 
        ModelArguments, 
        LoraArguments, 
        StandardTrainingArguments
    ))
    
    if yaml_path and os.path.exists(yaml_path):
        data_args, model_args, lora_args, training_args = parser.parse_yaml_file(yaml_path)
    else:
        data_args, model_args, lora_args, training_args = parser.parse_args_into_dataclasses()
    
    return CorrTrainingRuntimeConfig(
        data_args=data_args,
        model_args=model_args,
        lora_args=lora_args,
        training_args=training_args,
        device=torch.device('cuda' if torch.cuda.is_available() else 'cpu'),
    )
