import os
import sys
import logging
import wandb
from functools import partial
from typing import Optional, List, Literal
from dataclasses import dataclass, field

from peft import LoraConfig, TaskType, get_peft_model
from transformers import (
    set_seed,
    HfArgumentParser, 
    TrainingArguments,
    AutoTokenizer, 
    AutoModelForCausalLM,
    Trainer
)

from train._utils import get_lora_target_modules
from train.data_process import build_corr_dataset, sft_collate_fn
from train.trainer import CorrTrainer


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
    
    train_dir_or_file: str = field(metadata={"help": "Path to training data directory or file"})
    val_dir_or_file: Optional[str] = field(default=None)
    train_data_num: Optional[int] = field(default=None)
    val_data_num: Optional[int] = field(default=None)
    data_type: Literal["code", "instruction"] = field(default="code")
    source: Literal["raw_apps", "filtered_apps", "instruction"] = field(default="raw_apps")
    max_num_tokens: int = field(default=1024)


@dataclass
class LoraArguments:
    """LoRA related parameters."""
    
    lora_rank: int = field(default=8)
    lora_alpha: int = field(default=16)
    lora_dropout: float = field(default=0.05)


@dataclass
class StandardTrainingArguments(TrainingArguments):
    """Standard training arguments."""
    
    remove_unused_columns: bool = field(default=False)               # Do not remove unused columns for Trainer.forward method
    report_to: List[str] = field(default_factory=lambda: ["wandb"])  # Report to wandb by default


# ================== Helper Functions ==================


def parse_args() -> tuple[ModelArguments, DataArguments, LoraArguments, StandardTrainingArguments]:
    """Parse command line arguments or load from config file."""
    
    parser = HfArgumentParser((ModelArguments, DataArguments, LoraArguments, StandardTrainingArguments))
    
    if len(sys.argv) == 2 and sys.argv[1].endswith((".json", ".yaml", ".yml")):
        # Load from configuration file
        model_args, data_args, lora_args, training_args = parser.parse_json_file(json_file=os.path.abspath(sys.argv[1]))
    else:
        # Parse from command line
        model_args, data_args, lora_args, training_args = parser.parse_args_into_dataclasses()
    
    os.makedirs(training_args.output_dir, exist_ok=True)
    
    return model_args, data_args, lora_args, training_args


def create_tokenizer(model_args: ModelArguments):
    """Create tokenizer."""
    
    tokenizer = AutoTokenizer.from_pretrained(model_args.base_model)
    
    if tokenizer.eos_token_id is None:
        tokenizer.eos_token_id = tokenizer.bos_token_id
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    
    return tokenizer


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


def create_trainer(model, tokenizer, train_dataset, val_dataset, training_args: TrainingArguments) -> Trainer:
    """Create trainer."""
    
    data_collator = partial(sft_collate_fn, tokenizer=tokenizer)
    
    trainer = CorrTrainer(
        model=model, 
        args=training_args,
        train_dataset=train_dataset, 
        eval_dataset=val_dataset,
        data_collator=data_collator,
        tokenizer=tokenizer
    )

    return trainer


def main():

    model_args, data_args, lora_args, training_args = parse_args()
    
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        handlers=[logging.StreamHandler(sys.stdout)],
    )
    
    set_seed(training_args.seed)

    # Tokenizer
    tokenizer = create_tokenizer(model_args)
    
    # Model (LoRA)
    model = create_lora_model(model_args, lora_args)
    model.print_trainable_parameters()

    # Resume
    checkpoint = None
    if model_args.resume_from_checkpoint is not None:
        checkpoint = model_args.resume_from_checkpoint
    elif os.path.isdir(training_args.output_dir):
        from transformers.trainer_utils import get_last_checkpoint
        checkpoint = get_last_checkpoint(training_args.output_dir)

    # Dataset
    train_dataset, val_dataset = build_corr_dataset(
        tokenizer=tokenizer, 
        data_type=data_args.data_type,
        source=data_args.source,
        train_dir_or_file=data_args.train_dir_or_file,
        val_dir_or_file=data_args.val_dir_or_file,
        train_data_num=data_args.train_data_num,
        val_data_num=data_args.val_data_num,
        max_num_tokens=data_args.max_num_tokens,
        seed=training_args.seed
    )
    
    # Initialize wandb
    wandb.init(
        project="functional-correctness-training",
        name=f"{model_args.base_model.split('/')[-1]}_{data_args.data_type}_{data_args.source}",
        group="ASCG",
        tags=["functional-correctness", "lora", "code-generation"],
        config={
            "model/base_model": model_args.base_model,
            "model/trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
            "model/total_params": sum(p.numel() for p in model.parameters()),
            "dataset/data_type": data_args.data_type,
            "dataset/source": data_args.source,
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
        model=model, 
        tokenizer=tokenizer, 
        train_dataset=train_dataset, 
        val_dataset=val_dataset, 
        training_args=training_args
    )
    trainer.train(resume_from_checkpoint=checkpoint)
    
    wandb.finish()


if __name__ == '__main__':

    main()
