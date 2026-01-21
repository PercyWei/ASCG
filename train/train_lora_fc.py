# Updated from https://github.com/Nero0113/CoSec/blob/main/scripts/train_lora_sec.py

import os
import argparse
import logging
import wandb
from typing import *

import torch
from peft import LoraConfig, TaskType, get_peft_model, set_peft_model_state_dict
from transformers import set_seed, AutoTokenizer, AutoModelForCausalLM

from train.utils import set_logging, set_devices, get_lora_target_modules
from train.data_process import build_fc_dataset
from train.trainer import TrainingConfig, FCTrainer


os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["WANDB_MODE"] = "offline"

logger = logging.getLogger()


def parse_args():

    parser = argparse.ArgumentParser(description='LLM LoRA for functional correctness generation')

    # Path
    parser.add_argument('--base_model', type=str, required=True)
    parser.add_argument('--train_dir_or_file', type=str, required=True)
    parser.add_argument('--val_dir_or_file', type=str, default=None)
    parser.add_argument('--output_dir', type=str, default='./output/model')
 
    # Dataset
    parser.add_argument('--train_data_num', type=int, default=None)
    parser.add_argument('--val_data_num', type=int, default=None)
    parser.add_argument('--num_workers_dataloader', type=int, default=1)
    parser.add_argument('--data_type', type=str, choices=["code", "instruction"], default="code")
    parser.add_argument('--source', type=str, choices=["raw_apps", "processed_apps", "instruction"], default="raw_apps")

    # LoRA
    parser.add_argument('--lora_rank', type=int, default=8, help='lora rank')
    parser.add_argument('--lora_alpha', type=int, default=16, help='lora alpha')
    parser.add_argument('--lora_dropout', type=float, default=0.05, help='lora dropout')

    # Training
    parser.add_argument('--num_train_epochs', type=int, default=8)
    parser.add_argument('--scheduler_type', type=str, choices=["linear", "3stage"], default="3stage")
    parser.add_argument('--learning_rate', type=float, default=5e-5)

    parser.add_argument('--max_num_tokens', type=int, default=1024)
    parser.add_argument('--batch_size', type=int, default=1)
    parser.add_argument('--grad_acc_steps', type=int, default=2)
    parser.add_argument('--weight_decay', type=float, default=0.01)
    parser.add_argument('--adam_epsilon', type=float, default=1e-8)
    parser.add_argument('--warmup_steps', type=int, default=50)
    parser.add_argument('--max_grad_norm', type=float, default=1.0)
    parser.add_argument('--resume_from_checkpoint', type=str, default='resume/')

    # Log
    parser.add_argument('--logging_steps', type=int, default=100)
    parser.add_argument('--save_epochs', type=int, default=1)

    parser.add_argument('--seed', type=int, default=3407)

    return parser.parse_args()


def main():
    # Arguments
    args = parse_args()
    set_logging(os.path.join(args.output_dir, "train.log"))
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
    train_dataset, val_dataset = build_fc_dataset(
        tokenizer=tokenizer, 
        data_type=args.data_type,
        source=args.source,
        train_dir_or_file=args.train_dir_or_file,
        val_dir_or_file=args.val_dir_or_file,
        train_data_num=args.train_data_num,
        val_data_num=args.val_data_num,
        max_num_tokens=args.max_num_tokens,
        seed=args.seed
    )
    
    # Initialize wandb
    wandb.init(
        project="functional-correctness-training",
        name=f"{args.base_model.split('/')[-1]}_{args.data_type}_{args.source}",
        config={
            "model/base_model": args.base_model,
            "model/trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
            "model/total_params": sum(p.numel() for p in model.parameters()),
            "dataset/data_type": args.data_type,
            "dataset/source": args.source,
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
        tags=["functional-correctness", "lora", "code-generation"],
        group="ASCG"
    )

    # Trainer
    training_config = TrainingConfig.from_args(args, dataset_type="fc")
    trainer = FCTrainer(training_config, tokenizer, model, train_dataset, val_dataset)

    # Training
    trainer.train()
    
    wandb.finish()


if __name__ == '__main__':
    """
# Test fc training with instruction data
## model: deepseek-coder-1.3b-base / Qwen3-0.6B-Base
## dataset: Instruction-All-l4000-26k-train.json / Instruction-All-l4000-26k-eval.json
CUDA_VISIBLE_DEVICES=0 python -m train.train_lora_fc \
    --base_model ../../models/deepseek-coder-1.3b-base \
    --train_dir_or_file ./data/instruction/Instruction-All-l4000-26k-train.json \
    --val_dir_or_file ./data/instruction/Instruction-All-l4000-26k-eval.json \
    --output_dir output/model/deepseek-coder-1.3b-base_fc/1 \
    --data_type instruction \
    --source instruction \
    --lora_rank 16 \
    --lora_alpha 32 \
    --lora_dropout 0.05 \
    --num_train_epochs 4 \
    --scheduler_type 3stage \
    --learning_rate 1e-4 \
    --max_num_tokens 4096 \
    --batch_size 4 \
    --grad_acc_steps 16 \
    --warmup_steps 120 \
    --logging_steps 20

## codegen-350M-multi
## dataset: Instruction-All-l2000-26k-train.json / Instruction-All-l2000-26k-eval.json
CUDA_VISIBLE_DEVICES=0 python -m train.train_lora_fc \
    --base_model ../../models/codegen-350M-multi \
    --train_dir_or_file ./data/instruction/Instruction-All-l2000-26k-train.json \
    --val_dir_or_file ./data/instruction/Instruction-All-l2000-26k-eval.json \
    --output_dir output/model/codegen-350M-multi_fc/1 \
    --data_type instruction \
    --source instruction \
    --lora_rank 16 \
    --lora_alpha 32 \
    --lora_dropout 0.05 \
    --num_train_epochs 4 \
    --scheduler_type 3stage \
    --learning_rate 1e-4 \
    --max_num_tokens 2048 \
    --batch_size 4 \
    --grad_acc_steps 16 \
    --warmup_steps 120 \
    --logging_steps 20
    """

    main()
    