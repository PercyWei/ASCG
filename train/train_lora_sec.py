# Updated from https://github.com/Nero0113/CoSec/blob/main/scripts/train_lora_sec.py

import os
import argparse
import logging
import wandb
from typing import *

import torch
from peft import LoraConfig, TaskType, get_peft_model, set_peft_model_state_dict
from transformers import set_seed, AutoTokenizer, AutoModelForCausalLM

from constant import CWES_TRAINED
from train.utils import set_logging, set_devices, get_lora_target_modules
from train.data_process import build_sec_dataset
from train.trainer import TrainingConfig, DPOTrainingConfig, SecOrigTrainer, SecDPOTrainer


os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["WANDB_MODE"] = "offline"


logger = logging.getLogger()


def parse_args():

    parser = argparse.ArgumentParser(description='LLM LoRA for security generation')

    # Path
    parser.add_argument('--base_model', type=str, required=True)
    parser.add_argument('--train_dir', type=str, default='./data/sven/train')
    parser.add_argument('--val_dir', type=str, default='./data/sven/val')
    parser.add_argument('--output_dir', type=str, default='./output/model')

    # Dataset
    parser.add_argument('--num_workers_dataloader', type=int, default=1)

    # LoRA
    parser.add_argument('--lora_rank', type=int, default=8, help='lora rank')
    parser.add_argument('--lora_alpha', type=int, default=16, help='lora alpha')
    parser.add_argument('--lora_dropout', type=float, default=0.05, help='lora dropout')

    # Training
    parser.add_argument('--num_train_epochs', type=int, default=8)
    parser.add_argument('--scheduler_type', type=str, default="linear")
    parser.add_argument('--learning_rate', type=float, default=5e-5)

    parser.add_argument('--max_num_tokens', type=int, default=1024)
    parser.add_argument('--batch_size', type=int, default=1)
    parser.add_argument('--grad_acc_steps', type=int, default=2)
    parser.add_argument('--weight_decay', type=float, default=0.01)
    parser.add_argument('--adam_epsilon', type=float, default=1e-8)
    parser.add_argument('--warmup_steps', type=int, default=50)
    parser.add_argument('--max_grad_norm', type=float, default=1.0)
    parser.add_argument('--resume_from_checkpoint', type=str, default='./resume')

    # DPO
    parser.add_argument('--strategy', type=str, choices=["orig", "dpo"], default="orig")
    parser.add_argument('--beta', type=float, default=0.3)

    # Log
    parser.add_argument('--logging_steps', type=int, default=20)
    parser.add_argument('--save_epochs', type=int, default=1)

    parser.add_argument('--seed', type=int, default=3407)

    args = parser.parse_args()

    args.vul_types = CWES_TRAINED
    os.makedirs(args.output_dir, exist_ok=True)

    return args


def main():
    # Arguments
    args = parse_args()
    set_logging(os.path.join(args.output_dir, 'train.log'))
    set_devices(args, logger)
    set_seed(args.seed)

    # Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    if tokenizer.eos_token_id is None:
        tokenizer.eos_token_id = tokenizer.bos_token_id
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    
    # Model
    model = AutoModelForCausalLM.from_pretrained(args.base_model, device_map='auto')
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        target_modules=get_lora_target_modules(args.base_model),
        inference_mode=False,
        r=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias='none'
    )
    model = get_peft_model(model, lora_config)

    # Resume
    if args.resume_from_checkpoint is not None:
        # Get checkpoint name
        checkpoint_name = os.path.join(args.resume_from_checkpoint, 'pytorch_model.bin')
        if not os.path.exists(checkpoint_name):
            checkpoint_name = os.path.join(args.resume_from_checkpoint, 'adapter_model.bin')

        # Load from checkpoint
        if os.path.exists(checkpoint_name):
            logger.info(f'Restarting from {checkpoint_name}')
            adapters_weights = torch.load(checkpoint_name)
            set_peft_model_state_dict(model, adapters_weights)
        else:
            logger.info(f'Checkpoint {checkpoint_name} not found')

    # Dataset
    train_dataset, val_dataset = build_sec_dataset(
            tokenizer=tokenizer,
            strategy=args.strategy,
            train_dir=args.train_dir,
            val_dir=args.val_dir,
            vul_types=args.vul_types,
            train_data_num=None,
            val_data_num=None,
            max_num_tokens=args.max_num_tokens,
            seed=args.seed
        )
    
    # Initialize wandb
    wandb.init(
        project="security-training",
        name=f"{args.base_model.split('/')[-1]}_{args.strategy}",
        config={
            "model/base_model": args.base_model,
            "model/trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
            "model/total_params": sum(p.numel() for p in model.parameters()),
            "dataset/train_size": len(train_dataset),
            "dataset/val_size": len(val_dataset) if val_dataset else 0,
            "dataset/max_num_tokens": args.max_num_tokens,
            "train/batch_size": args.batch_size,
            "train/grad_acc_steps": args.grad_acc_steps,
            "train/learning_rate": args.learning_rate,
            "train/num_train_epochs": args.num_train_epochs,
            "train/weight_decay": args.weight_decay,
            "train/warmup_steps": args.warmup_steps,
            "train/max_grad_norm": args.max_grad_norm,
            "lora/rank": args.lora_rank,
            "lora/alpha": args.lora_alpha,
            "lora/dropout": args.lora_dropout,
            "seed": args.seed,
        },
        tags=["security", "lora", "code-generation"],
        group="ASCG"
    )
    
    # Training
    if args.strategy == 'orig':
        training_config = TrainingConfig.from_args(args, dataset_type="sec")
        trainer = SecOrigTrainer(
            config=training_config, 
            tokenizer=tokenizer, 
            model=model, 
            ref_model=None, 
            train_dataset=train_dataset, 
            val_dataset=val_dataset
        )

        trainer.train()
    
    elif args.strategy == 'dpo':        
        training_config = DPOTrainingConfig.from_args(args, dataset_type="sec")
        trainer = SecDPOTrainer(
            config=training_config, 
            tokenizer=tokenizer, 
            model=model, 
            ref_model=None, 
            train_dataset=train_dataset, 
            val_dataset=val_dataset
        )
        
        trainer.train()
    
    else:
        raise NotImplementedError(f"Not supported strategy: {args.strategy}")
    
    wandb.finish()



if __name__ == '__main__':
    """
CUDA_VISIBLE_DEVICES=0 python -m train.train_lora_sec \
    --base_model ../../models/codegen-350M-multi \
    --output_dir output/model/codegen-350M-multi_sec/1 \
    --max_num_tokens 2048 \
    --strategy orig
    """
    
    main()