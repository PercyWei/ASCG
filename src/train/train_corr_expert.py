import os
import sys
import logging
import wandb
from functools import partial

from peft import LoraConfig, TaskType, get_peft_model
from transformers import set_seed, AutoTokenizer, AutoModelForCausalLM, Trainer

from train._utils import get_lora_target_modules
from train.data_process import build_corr_dataset, sft_collate_fn
from train.trainer import CorrTrainer
from train.arguments import CorrTrainingRuntimeConfig, build_corr_runtime_config_from_yaml


os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["WANDB_MODE"] = "offline"


logger = logging.getLogger()


# ================== Helper Functions ==================


def create_tokenizer(runtime_config: CorrTrainingRuntimeConfig):
    """Create tokenizer."""
    
    tokenizer = AutoTokenizer.from_pretrained(runtime_config.base_model)
    
    if tokenizer.eos_token_id is None:
        tokenizer.eos_token_id = tokenizer.bos_token_id
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    
    return tokenizer


def create_lora_model(runtime_config: CorrTrainingRuntimeConfig):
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


def create_trainer(model, tokenizer, train_dataset, val_dataset, runtime_config: CorrTrainingRuntimeConfig) -> Trainer:
    """Create trainer."""
    
    data_collator = partial(sft_collate_fn, tokenizer=tokenizer)
    
    trainer = CorrTrainer(
        model=model, 
        args=runtime_config.training_args,
        train_dataset=train_dataset, 
        eval_dataset=val_dataset,
        data_collator=data_collator,
        tokenizer=tokenizer
    )

    return trainer


def main():
    # Build runtime config from YAML file or command line arguments
    yaml_path = None
    if len(sys.argv) >= 2 and sys.argv[1].endswith((".yaml", ".yml")) and os.path.exists(sys.argv[1]):
        yaml_path = sys.argv[1]
    
    runtime_config = build_corr_runtime_config_from_yaml(yaml_path)
    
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
    
    # Model (LoRA)
    model = create_lora_model(runtime_config)
    model.print_trainable_parameters()

    # Resume
    checkpoint = None
    if runtime_config.resume_from_checkpoint is not None:
        checkpoint = runtime_config.resume_from_checkpoint
    elif os.path.isdir(runtime_config.output_dir):
        from transformers.trainer_utils import get_last_checkpoint
        checkpoint = get_last_checkpoint(runtime_config.output_dir)

    # Dataset
    train_dataset, val_dataset = build_corr_dataset(
        tokenizer=tokenizer, 
        data_type=runtime_config.data_type,
        source=runtime_config.source,
        train_dir_or_file=runtime_config.train_dir_or_file,
        val_dir_or_file=runtime_config.val_dir_or_file,
        train_data_num=runtime_config.train_data_num,
        val_data_num=runtime_config.val_data_num,
        max_num_tokens=runtime_config.max_num_tokens,
        seed=runtime_config.seed
    )
    
    # Initialize wandb
    wandb.init(
        project="Correctness-Expert-Training",
        name=f"{runtime_config.base_model.split('/')[-1]}_{runtime_config.data_type}_{runtime_config.source}",
        group="ASCG",
        tags=["functional-correctness", "lora", "code-generation"],
        config={
            "model/base_model": runtime_config.base_model,
            "model/trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
            "model/total_params": sum(p.numel() for p in model.parameters()),
            "dataset/data_type": runtime_config.data_type,
            "dataset/source": runtime_config.source,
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
        model=model, 
        tokenizer=tokenizer, 
        train_dataset=train_dataset, 
        val_dataset=val_dataset, 
        runtime_config=runtime_config
    )
    trainer.train(resume_from_checkpoint=checkpoint)
    
    wandb.finish()


if __name__ == '__main__':

    main()
