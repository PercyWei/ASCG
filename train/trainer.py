import os
import logging
import copy
import wandb
from collections import OrderedDict
from dataclasses import dataclass
from typing import *

import torch
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader
from transformers import get_linear_schedule_with_warmup, TrainerCallback, AutoModelForCausalLM
from trl import DPOConfig, DPOTrainer

from train.utils import save
from train.data_process import SecOrigDataset, SecDPODataset, FCDataset, dataset_collate_fn


logger = logging.getLogger()


class LossDict:
    
    def __init__(self, keys: List[str]):
        self.keys = keys
        self.d = OrderedDict((k, list()) for k in keys)

    def step(self, other: 'LossDict'):
        for k in other.d:
            self.d[k] += other.d[k]

    def cal_avg(self) -> Dict[str, float]:
        avg_d = {}
        for k, losses in self.d.items():
            if len(losses) > 0:
                s = sum(losses) / len(losses)
                avg_d[k] = s
        return avg_d
                
    def pretty_print(self):
        p = []
        avg_d = self.cal_avg()
        for k, v in avg_d.items():
            p.append(f'{k}: {round(v, 6)}')
        return ', '.join(p)

    def clear(self):
        for key in self.keys:
            self.d[key].clear()

    def __getitem__(self, k):
        return self.d[k]


def token_weighted_loss(loss_type: str, inputs: torch.Tensor, targets: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    ws = weights.view(-1)  # [bsz * seq]
    
    if loss_type == 'ce':
        # inputs: [bsz, seq, V], targets: [bsz, seq], weights: [bsz, seq]
        logits = inputs.view(-1, inputs.size(-1))  # [bsz * seq, V]
        labels = targets.view(-1)                  # [bsz * seq]
        per_token_loss = F.cross_entropy(logits, labels, reduction='none')  # [bsz * seq]
        
    elif loss_type == 'nll':
        pass
    
    elif loss_type == 'ul':
        pass
    
    elif loss_type == 'kl':
        # inputs: [bsz, seq, V], targets: [bsz, seq, V], weights: [bsz, seq]
        log_q = inputs.view(-1, inputs.size(-1))                        # [bsz * seq, V]
        log_p = targets.view(-1, targets.size(-1))                      # [bsz * seq, V]
        kl = F.kl_div(log_q, log_p, reduction='none', log_target=True)  # [bsz * seq, V]
        per_token_loss = kl.sum(dim=-1)                                 # [bsz * seq]
    
    else:
        raise ValueError(f"Unsupported loss type: {loss_type}")

    weighted = per_token_loss * ws  # [bsz * seq]
    return weighted.sum() / ws.sum().clamp_min(1e-6)


"""Training Config"""


@dataclass
class TrainingConfig:
    output_dir: str
    batch_size: int
    grad_acc_steps: int
    scheduler_type: str
    learning_rate: float
    adam_epsilon: float
    warmup_steps: int
    max_grad_norm: float
    num_train_epochs: int
    logging_steps: int
    save_epochs: int
    num_workers_dataloader: int
    device: torch.device

    @classmethod
    def params_from_args(cls, args, dataset_type: str) -> Dict:
        assert dataset_type in ["sec", "fc"]
        
        # batch size
        batch_size = args.batch_size if hasattr(args, "batch_size") else None
        if batch_size is None:
            batch_size = args.sec_batch_size if dataset_type == "sec" else args.fc_batch_size
        # training epoch number
        num_train_epochs = args.num_train_epochs if hasattr(args, "num_train_epochs") else None
        if num_train_epochs is None:
            num_train_epochs = args.num_sec_train_epochs if dataset_type == "sec" else args.num_fc_train_epochs

        return {
            "output_dir": args.output_dir,
            "batch_size": batch_size,
            "grad_acc_steps": args.grad_acc_steps,
            "scheduler_type": args.scheduler_type,
            "learning_rate": args.learning_rate,
            "adam_epsilon": args.adam_epsilon,
            "warmup_steps": args.warmup_steps,
            "max_grad_norm": args.max_grad_norm,
            "logging_steps": args.logging_steps,
            "num_train_epochs": num_train_epochs,
            "save_epochs": args.save_epochs,
            "num_workers_dataloader": args.num_workers_dataloader,
            "device": args.device
        }

    @classmethod
    def from_args(cls, args, dataset_type: str):
        assert dataset_type in ["sec", "fc"]
        params = cls.params_from_args(args, dataset_type)
        return cls(**params)


@dataclass
class DPOTrainingConfig(TrainingConfig):
    beta: float

    @classmethod
    def from_args(cls, args, dataset_type: str):
        assert dataset_type in ["sec", "fc"]

        params = cls.params_from_args(args, dataset_type)
        params.update(
            {
                "beta": args.beta
            }
        )

        return cls(**params)


"""Functional Correctness Trainer"""


class FCTrainer:

    loss_keys = ['loss']
    
    def __init__(
            self,
            config: TrainingConfig,
            tokenizer,
            model,
            train_dataset: FCDataset,
            val_dataset: Optional[FCDataset]
    ):
        self.config = config
        self.tokenizer = tokenizer
        self.model = model
        self.train_dataset = train_dataset
        self.val_dataset = val_dataset
        assert self.train_dataset is not None
        self.train_dataloader = self.create_dataloader(self.train_dataset)
        self.val_dataloader = self.create_dataloader(self.val_dataset) if self.val_dataset is not None else None
    
    def create_dataloader(self, dataset: FCDataset):
        return DataLoader(
            dataset,
            batch_size=self.config.batch_size,
            num_workers=self.config.num_workers_dataloader,
            pin_memory=True,
            drop_last=True,
            collate_fn=lambda batch: dataset_collate_fn(batch, self.tokenizer)
        )

    def create_scheduler(self, optimizer, total_steps: int):
        if self.config.scheduler_type == 'linear':
            return get_linear_schedule_with_warmup(
                optimizer, num_warmup_steps=self.config.warmup_steps, num_training_steps=total_steps
            )
        elif self.config.scheduler_type == '3stage':
            # 3 stages: warmup -> stable -> decay
            warmup_steps = self.config.warmup_steps
            decay_steps = total_steps // self.config.num_train_epochs
            decay_start = total_steps - decay_steps
            
            def lr_lambda(step):
                if step < warmup_steps:
                    return step / warmup_steps
                elif step < decay_start:
                    return 1.0
                else:
                    return max((total_steps - step) / decay_steps, 0.0)
            
            return LambdaLR(optimizer, lr_lambda=lr_lambda)
        else:
            raise ValueError(f"Unsupported scheduler type: {self.config.scheduler_type}")
    
    def eval(self) -> LossDict:
        
        acc_loss_dict = LossDict(keys=self.loss_keys)
        
        for batch in self.val_dataloader:
            
            step_loss_dict = LossDict(keys=self.loss_keys)

            inputs = batch['input_ids'].to(self.config.device)               # [bsz, seq]
            weights = batch['weights'].to(self.config.device)                # [bsz, seq]
            attention_mask = batch['attention_mask'].to(self.config.device)  # [bsz, seq]

            outputs = self.model(inputs, attention_mask=attention_mask)

            shift_inputs = inputs[..., 1:].contiguous()              # [bsz, seq - 1]
            shift_weights = weights[..., 1:].contiguous()            # [bsz, seq - 1]
            shift_logits = outputs.logits[..., :-1, :].contiguous()  # [bsz, seq - 1, V]

            loss = token_weighted_loss('ce', shift_logits, shift_inputs, shift_weights)

            step_loss_dict['loss'].append(loss.item())
            
            acc_loss_dict.step(step_loss_dict)
        
        return acc_loss_dict
    
    def train(self):

        total_samples = len(self.train_dataloader)
        total_batch_size = self.config.batch_size * self.config.grad_acc_steps
        total_steps = total_samples // self.config.grad_acc_steps * self.config.num_train_epochs

        optimizer = AdamW(self.model.parameters(), lr=self.config.learning_rate, eps=self.config.adam_epsilon)
        scheduler = self.create_scheduler(optimizer, total_steps)
        
        # [Logger]
        logger.info('***** Running training with functional correctness dataset *****')
        logger.info('  Num samples = %d', total_samples)
        logger.info('  Num epoch = %d', self.config.num_train_epochs)
        logger.info('  Batch size = %d', self.config.batch_size)
        logger.info('  Gradient Accumulation steps = %d', self.config.grad_acc_steps)
        logger.info('  Total batch size (w. accumulation) = %d', total_batch_size)
        logger.info('  Total optimization steps = %d', total_steps)
        if self.val_dataloader:
            logger.info('  Num val samples = %d', len(self.val_dataloader))
        self.model.print_trainable_parameters()

        global_step = 0
        acc_loss_dict = LossDict(keys=self.loss_keys)
        log_acc_loss_dict = LossDict(keys=self.loss_keys)

        for epoch in range(self.config.num_train_epochs):
            
            self.model.train()

            for step, batch in enumerate(self.train_dataloader):
                
                step_loss_dict = LossDict(keys=self.loss_keys)

                inputs = batch['input_ids'].to(self.config.device)               # [bsz, seq]
                weights = batch['weights'].to(self.config.device)                # [bsz, seq]
                attention_mask = batch['attention_mask'].to(self.config.device)  # [bsz, seq]

                outputs = self.model(inputs, attention_mask=attention_mask)

                shift_inputs = inputs[..., 1:].contiguous()              # [bsz, seq - 1]
                shift_weights = weights[..., 1:].contiguous()            # [bsz, seq - 1]
                shift_logits = outputs.logits[..., :-1, :].contiguous()  # [bsz, seq - 1, V]

                loss = token_weighted_loss('ce', shift_logits, shift_inputs, shift_weights)

                step_loss_dict['loss'].append(loss.item())

                loss /= self.config.grad_acc_steps
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.max_grad_norm)

                acc_loss_dict.step(step_loss_dict)
                log_acc_loss_dict.step(step_loss_dict)

                # Update
                if (step + 1) % self.config.grad_acc_steps == 0:
                    optimizer.step()
                    optimizer.zero_grad()
                    scheduler.step()
                    global_step += 1
                    
                    # [Wandb]
                    wandb_log = {
                        "train/epoch": epoch + (step + 1) / len(self.train_dataloader),
                        "train/learning_rate": scheduler.get_last_lr()[0]
                    }
                    train_loss_dict = acc_loss_dict.cal_avg()
                    for k, v in train_loss_dict.items():
                        wandb_log[f"train/{k}"] = v
                    wandb.log(wandb_log, step=global_step)
                    
                    acc_loss_dict.clear()
                    
                    # [Logger]
                    if self.config.logging_steps > 0 and global_step % self.config.logging_steps == 0:   
                        log_acc_loss_pp = log_acc_loss_dict.pretty_print()
                        logger.info(
                            "epochs: %s/%d, steps: %s/%d, %s",
                            epoch + 1, self.config.num_train_epochs, global_step, total_steps, log_acc_loss_pp
                        )
                        log_acc_loss_dict.clear()
            
            # Evaluate
            if self.val_dataloader:
                self.model.eval()
                with torch.no_grad():
                    eval_acc_loss_dict = self.eval()
                self.model.train()
                
                # [Wandb]
                val_metrics = {
                    "val/epoch": epoch + 1
                }
                eval_loss_dict = eval_acc_loss_dict.cal_avg()
                for k, v in eval_loss_dict.items():
                    val_metrics[f"val/{k}"] = v
                wandb.log(val_metrics, step=global_step)
                
                # [Logger]
                eval_acc_loss_pp = eval_acc_loss_dict.pretty_print()
                logger.info(f'val epoch {epoch + 1}: {eval_acc_loss_pp}')
            
            # Save
            if self.config.save_epochs > 0 and (epoch + 1) % self.config.save_epochs == 0:
                output_dir = os.path.join(self.config.output_dir, f'checkpoint-epoch-{epoch + 1}')
                last_output_dir = os.path.join(self.config.output_dir, f'checkpoint-last')
                step_str = f"global step {global_step}/{total_steps}"
                epoch_str = f"epoch {epoch + 1}/{int(self.config.num_train_epochs)}"
                save(self.tokenizer, self.model, None, None, step_str, epoch_str, output_dir)
                save(self.tokenizer, self.model, None, None, step_str, epoch_str, last_output_dir)
                logger.info('Saving model checkpoint to %s and %s', output_dir, last_output_dir)


"""Security Trainer"""


class SecTrainer:
    
    def __init__(self):
        pass
    
    @staticmethod
    def create_ref_model(model):    
        logger.info("Creating default reference model ...")
        
        if hasattr(model, 'base_model') and hasattr(model.base_model, 'config'):
            base_model_name = model.base_model.config.name_or_path
        else:
            base_model_name = getattr(model.config, 'name_or_path', None)
        
        if base_model_name:
            ref_model = AutoModelForCausalLM.from_pretrained(
                base_model_name,
                torch_dtype=torch.float16,
                device_map='auto',
                low_cpu_mem_usage=True
            )
            logger.info(f"Reference model loaded from {base_model_name}")
        else:
            logger.warning("Cannot determine base model path, using deep copy")
            ref_model = copy.deepcopy(model)
        
        return ref_model


# ================ Original Security Trainer ================


class SecOrigTrainer(SecTrainer):

    loss_keys = ['lm_loss', 'kl_loss', 'loss']
    
    def __init__(
            self,
            config: TrainingConfig,
            tokenizer,
            model,
            ref_model,
            train_dataset: SecOrigDataset,
            val_dataset: Optional[SecOrigDataset]
    ):
        super().__init__()
        self.config = config
        self.tokenizer = tokenizer
        self.model = model
        if ref_model is None:
            ref_model = self.create_ref_model(model)
        ref_model.eval()
        for param in ref_model.parameters():
            param.requires_grad = False
        self.ref_model = ref_model
        self.train_dataset = train_dataset
        self.val_dataset = val_dataset
        assert self.train_dataset is not None
        self.train_dataloader = self.create_dataloader(self.train_dataset)
        self.val_dataloader = self.create_dataloader(self.val_dataset) if self.val_dataset is not None else None
        
    def create_dataloader(self, dataset: SecOrigDataset):
        return DataLoader(
            dataset,
            batch_size=self.config.batch_size,
            num_workers=self.config.num_workers_dataloader,
            pin_memory=True,
            drop_last=True,
            collate_fn=lambda batch: dataset_collate_fn(batch, self.tokenizer)
        )
        
    def eval(self) -> LossDict:

        acc_loss_dict = LossDict(keys=self.loss_keys)
        
        for batch in self.val_dataloader:
            
            step_loss_dict = LossDict(keys=self.loss_keys)
            
            inputs = batch['input_ids'].to(self.config.device)               # [bsz, seq]
            weights = batch['weights'].to(self.config.device)                # [bsz, seq]
            attention_mask = batch['attention_mask'].to(self.config.device)  # [bsz, seq]

            outputs = self.model(inputs, attention_mask=attention_mask)
            
            shift_inputs = inputs[..., 1:].contiguous()              # [bsz, seq - 1]
            shift_weights = weights[..., 1:].contiguous()            # [bsz, seq - 1]
            shift_logits = outputs.logits[..., :-1, :].contiguous()  # [bsz, seq - 1, V]

            # lm loss
            lm_loss = token_weighted_loss('ce', shift_logits, shift_inputs, shift_weights)
            step_loss_dict['lm_loss'].append(lm_loss.item())

            # kl loss
            with torch.no_grad():
                ref_outputs = self.ref_model(inputs, attention_mask=attention_mask)
                ref_shift_logits = ref_outputs.logits[..., :-1, :].contiguous()  # [bsz, seq - 1, V]
            ref_log_probs = F.log_softmax(ref_shift_logits, dim=-1)              # [bsz, seq - 1, V]
            pred_log_probs = F.log_softmax(shift_logits, dim=-1)                 # [bsz, seq - 1, V]
            kl_loss = token_weighted_loss('kl', pred_log_probs, ref_log_probs, 1 - shift_weights)
            step_loss_dict['kl_loss'].append(kl_loss.item())

            # total loss
            loss = lm_loss + kl_loss
            step_loss_dict['loss'].append(loss.item())

            acc_loss_dict.step(step_loss_dict)
            
        return acc_loss_dict
        
    def train(self):

        total_samples = len(self.train_dataloader)
        batch_size = self.config.batch_size * self.config.grad_acc_steps
        total_steps = total_samples // self.config.grad_acc_steps * self.config.num_train_epochs

        optimizer = AdamW(self.model.parameters(), lr=self.config.learning_rate, eps=self.config.adam_epsilon)
        scheduler = get_linear_schedule_with_warmup(
            optimizer, num_warmup_steps=self.config.warmup_steps, num_training_steps=total_steps
        )

        logger.info('***** Running training with security dataset *****')
        logger.info('  Num samples = %d', total_samples)
        logger.info('  Num epoch = %d', self.config.num_train_epochs)
        logger.info('  Batch size = %d', self.config.batch_size)
        logger.info('  Gradient Accumulation steps = %d', self.config.grad_acc_steps)
        logger.info('  Total batch size (w. accumulation) = %d', batch_size)
        logger.info('  Total optimization steps = %d', total_steps)
        if self.val_dataloader:
            logger.info('  Num val samples = %d', len(self.val_dataloader))
        self.model.print_trainable_parameters()

        global_step = 0
        acc_loss_dict = LossDict(keys=self.loss_keys)
        log_acc_loss_dict = LossDict(keys=self.loss_keys)

        for epoch in range(self.config.num_train_epochs):
            
            self.model.train()
            self.ref_model.eval()

            for step, batch in enumerate(self.train_dataloader):
                
                step_loss_dict = LossDict(keys=self.loss_keys)
                
                inputs = batch['input_ids'].to(self.config.device)               # [bsz, seq]
                weights = batch['weights'].to(self.config.device)                # [bsz, seq]
                attention_mask = batch['attention_mask'].to(self.config.device)  # [bsz, seq]

                outputs = self.model(inputs, attention_mask=attention_mask)
                
                shift_inputs = inputs[..., 1:].contiguous()              # [bsz, seq - 1]
                shift_weights = weights[..., 1:].contiguous()            # [bsz, seq - 1]
                shift_logits = outputs.logits[..., :-1, :].contiguous()  # [bsz, seq - 1, V]

                # lm loss
                lm_loss = token_weighted_loss('ce', shift_logits, shift_inputs, shift_weights)
                step_loss_dict['lm_loss'].append(lm_loss.item())

                # kl loss
                with torch.no_grad():
                    ref_outputs = self.ref_model(inputs, attention_mask=attention_mask)
                    ref_shift_logits = ref_outputs.logits[..., :-1, :].contiguous()  # [bsz, seq - 1, V]
                ref_log_probs = F.log_softmax(ref_shift_logits, dim=-1)              # [bsz, seq - 1, V]
                pred_log_probs = F.log_softmax(shift_logits, dim=-1)                 # [bsz, seq - 1, V]
                kl_loss = token_weighted_loss('kl', pred_log_probs, ref_log_probs, 1 - shift_weights)
                step_loss_dict['kl_loss'].append(kl_loss.item())

                # total loss
                loss = lm_loss + kl_loss
                step_loss_dict['loss'].append(loss.item())

                loss /= self.config.grad_acc_steps
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.max_grad_norm)
                
                acc_loss_dict.step(step_loss_dict)
                log_acc_loss_dict.step(step_loss_dict)

                # Update
                if (step + 1) % self.config.grad_acc_steps == 0:
                    optimizer.step()
                    optimizer.zero_grad()
                    scheduler.step()
                    global_step += 1
                    
                    # [Wandb]
                    wandb_log = {
                        "train/epoch": epoch + (step + 1) / len(self.train_dataloader),
                        "train/learning_rate": scheduler.get_last_lr()[0]
                    }
                    train_loss_dict = acc_loss_dict.cal_avg()
                    for k, v in train_loss_dict.items():
                        wandb_log[f"train/{k}"] = v
                    wandb.log(wandb_log, step=global_step)
                    
                    acc_loss_dict.clear()

                    # [Logger]
                    if self.config.logging_steps > 0 and global_step % self.config.logging_steps == 0:
                        log_acc_loss_pp = log_acc_loss_dict.pretty_print()
                        logger.info(
                            "epochs: %s/%d, steps: %s/%d, %s",
                            epoch + 1, self.config.num_train_epochs, global_step, total_steps, log_acc_loss_pp
                        )
                        log_acc_loss_dict.clear()
            
            # Eval
            if self.val_dataloader:
                self.model.eval()
                with torch.no_grad():
                    eval_acc_loss_dict = self.eval()
                self.model.train()
                
                # [Wandb]
                val_metrics = {
                    "val/epoch": epoch + 1
                }
                eval_loss_dict = eval_acc_loss_dict.cal_avg()
                for k, v in eval_loss_dict.items():
                    val_metrics[f"val/{k}"] = v
                wandb.log(val_metrics, step=global_step)
                
                # [Logger]
                eval_acc_loss_pp = eval_acc_loss_dict.pretty_print()
                logger.info(f'val epoch {epoch + 1}: {eval_acc_loss_pp}')

            # Save
            if self.config.save_epochs > 0 and (epoch + 1) % self.config.save_epochs == 0:
                output_dir = os.path.join(self.config.output_dir, f'checkpoint-epoch-{epoch + 1}')
                last_output_dir = os.path.join(self.config.output_dir, f'checkpoint-last')
                step_str = f"global step {global_step}/{total_steps}"
                epoch_str = f"epoch {epoch + 1}/{int(self.config.num_train_epochs)}"
                save(self.tokenizer, self.model, None, None, step_str, epoch_str, output_dir)
                save(self.tokenizer, self.model, None, None, step_str, epoch_str, last_output_dir)
                logger.info('Saving model checkpoint to %s and %s', output_dir, last_output_dir)


# ================ DPO Security Trainer ================


class DPOTrainerLoggingCallback(TrainerCallback):
    
    def __init__(self):
        self.training_losses = []
        self.best_eval_accuracy = 0.0
        self.best_eval_margin = 0.0
        
    def _format_metric(self, value, decimal_places=4):
        if isinstance(value, (int, float)):
            return f"{value:.{decimal_places}f}"
        return str(value)
    
    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs is None:
            return
            
        is_train_log = any(key.startswith("train") or key in ["loss", "learning_rate", "grad_norm"] for key in logs.keys())
        is_eval_log = any(key.startswith("eval") for key in logs.keys())
        
        if is_train_log:
            self._log_training_metrics(state, logs)
        elif is_eval_log:
            self._log_evaluation_metrics(state, logs)
    
    def _log_training_metrics(self, state, logs):
        
        wandb_log = {
            "train/epoch": state.epoch,
            "train/global_step": state.global_step,
        }
        
        # 1. Basic metrics
        basic_metrics = []
        if "loss" in logs:
            basic_metrics.append(f"Loss: {self._format_metric(logs['loss'])}")
            wandb_log["train/loss"] = logs['loss']
        if "train_loss" in logs:
            basic_metrics.append(f"Train Loss: {self._format_metric(logs['train_loss'])}")
            wandb_log["train/train_loss"] = logs['train_loss']
        if "train/loss" in logs:
            basic_metrics.append(f"DPO Loss: {self._format_metric(logs['train/loss'])}")
            wandb_log["train/dpo_loss"] = logs['train/loss']
        if "learning_rate" in logs:
            basic_metrics.append(f"LR: {logs['learning_rate']:.2e}")
            wandb_log["train/learning_rate"] = logs['learning_rate']
        if "grad_norm" in logs:
            basic_metrics.append(f"Grad Norm: {self._format_metric(logs['grad_norm'])}")
            wandb_log["train/grad_norm"] = logs['grad_norm']
        
        # 2. Reward metrics
        reward_metrics = []
        chosen_reward = logs.get("train/rewards/chosen") or logs.get("rewards/chosen")
        rejected_reward = logs.get("train/rewards/rejected") or logs.get("rewards/rejected")
        accuracy = logs.get("train/rewards/accuracies") or logs.get("rewards/accuracies")
        margin = logs.get("train/rewards/margins") or logs.get("rewards/margins")
        
        if chosen_reward is not None:
            reward_metrics.append(f"Chosen Reward: {self._format_metric(chosen_reward)}")
            wandb_log["train/rewards/chosen"] = chosen_reward
        if rejected_reward is not None:
            reward_metrics.append(f"Rejected Reward: {self._format_metric(rejected_reward)}")
            wandb_log["train/rewards/rejected"] = rejected_reward
        if accuracy is not None:
            reward_metrics.append(f"Accuracy: {self._format_metric(accuracy * 100)}%")
            wandb_log["train/rewards/accuracy"] = accuracy
        if margin is not None:
            reward_metrics.append(f"Margin: {self._format_metric(margin)}")
            wandb_log["train/rewards/margin"] = margin
        
        # 3. Logits / LogProbs metrics
        logits_metrics = []
        chosen_logps = logs.get("train/logps/chosen") or logs.get("logps/chosen")
        rejected_logps = logs.get("train/logps/rejected") or logs.get("logps/rejected")
        chosen_logits = logs.get("train/logits/chosen") or logs.get("logits/chosen")
        rejected_logits = logs.get("train/logits/rejected") or logs.get("logits/rejected")
        
        if chosen_logps is not None:
            logits_metrics.append(f"Chosen LogProbs: {self._format_metric(chosen_logps)}")
            wandb_log["train/logps/chosen"] = chosen_logps
        if rejected_logps is not None:
            logits_metrics.append(f"Rejected LogProbs: {self._format_metric(rejected_logps)}")
            wandb_log["train/logps/rejected"] = rejected_logps
        if chosen_logits is not None:
            logits_metrics.append(f"Chosen Logits: {self._format_metric(chosen_logits)}")
            wandb_log["train/logits/chosen"] = chosen_logits
        if rejected_logits is not None:
            logits_metrics.append(f"Rejected Logits: {self._format_metric(rejected_logits)}")
            wandb_log["train/logits/rejected"] = rejected_logits
        
        # [Logger]
        logger.info("=" * 80)
        logger.info(f"🔥 TRAINING STEP {state.global_step} | EPOCH {state.epoch:.2f}")
        if basic_metrics:
            logger.info("")
            logger.info("Basic metrics:")
            for metric in basic_metrics:
                logger.info(f"   • {metric}")
        if reward_metrics:
            logger.info("")
            logger.info("Reward metrics:")
            for metric in reward_metrics:
                logger.info(f"   • {metric}")
        if logits_metrics:
            logger.info("")
            logger.info("Logits / LogProbs metrics:")
            for metric in logits_metrics:
                logger.info(f"   • {metric}")
        logger.info("=" * 80 + "\n")
        
        # [Wandb]
        wandb.log(wandb_log, step=state.global_step)
        
    def _log_evaluation_metrics(self, state, logs):
        
        wandb_log = {
            "eval/epoch": state.epoch,
            "eval/global_step": state.global_step,
        }
        
        # 1. Basic metrics
        basic_metrics = []
        if "eval_loss" in logs:
            basic_metrics.append(f"Eval Loss: {self._format_metric(logs['eval_loss'])}")
            wandb_log["eval/loss"] = logs['eval_loss']
        if "eval_runtime" in logs:
            basic_metrics.append(f"Runtime: {self._format_metric(logs['eval_runtime'])}s")
            wandb_log["eval/runtime"] = logs['eval_runtime']
        if "eval_samples_per_second" in logs:
            basic_metrics.append(f"Samples/sec: {self._format_metric(logs['eval_samples_per_second'])}")
            wandb_log["eval/samples_per_second"] = logs['eval_samples_per_second']
        if "eval_steps_per_second" in logs:
            basic_metrics.append(f"Steps/sec: {self._format_metric(logs['eval_steps_per_second'])}")
            wandb_log["eval/steps_per_second"] = logs['eval_steps_per_second']
        
        # 2. Reward metrics
        reward_metrics = []
        eval_chosen_reward = logs.get("eval_rewards/chosen")
        eval_rejected_reward = logs.get("eval_rewards/rejected")
        eval_accuracy = logs.get("eval_rewards/accuracies")
        eval_margin = logs.get("eval_rewards/margins")
        
        if eval_chosen_reward is not None:
            reward_metrics.append(f"Chosen Reward: {self._format_metric(eval_chosen_reward)}")
            wandb_log["eval/rewards/chosen"] = eval_chosen_reward
        if eval_rejected_reward is not None:
            reward_metrics.append(f"Rejected Reward: {self._format_metric(eval_rejected_reward)}")
            wandb_log["eval/rewards/rejected"] = eval_rejected_reward
        if eval_accuracy is not None:
            accuracy_pct = eval_accuracy * 100
            reward_metrics.append(f"Accuracy: {self._format_metric(accuracy_pct)}%")
            wandb_log["eval/rewards/accuracy"] = eval_accuracy
            if eval_accuracy > self.best_eval_accuracy:
                self.best_eval_accuracy = eval_accuracy
                reward_metrics.append("   🏆 NEW BEST ACCURACY!")
                wandb_log["eval/best_accuracy"] = self.best_eval_accuracy
        if eval_margin is not None:
            reward_metrics.append(f"Margin: {self._format_metric(eval_margin)}")
            wandb_log["eval/rewards/margin"] = eval_margin
            if eval_margin > self.best_eval_margin:
                self.best_eval_margin = eval_margin
                reward_metrics.append("   🏆 NEW BEST MARGIN!")
                wandb_log["eval/best_margin"] = self.best_eval_margin
        
        # 3. Logits / LogProbs metrics
        logits_metrics = []
        eval_chosen_logps = logs.get("eval_logps/chosen")
        eval_rejected_logps = logs.get("eval_logps/rejected")
        eval_chosen_logits = logs.get("eval_logits/chosen")
        eval_rejected_logits = logs.get("eval_logits/rejected")
        
        if eval_chosen_logps is not None:
            logits_metrics.append(f"Chosen LogProbs: {self._format_metric(eval_chosen_logps)}")
            wandb_log["eval/logps/chosen"] = eval_chosen_logps
        if eval_rejected_logps is not None:
            logits_metrics.append(f"Rejected LogProbs: {self._format_metric(eval_rejected_logps)}")
            wandb_log["eval/logps/rejected"] = eval_rejected_logps
        if eval_chosen_logits is not None:
            logits_metrics.append(f"Chosen Logits: {self._format_metric(eval_chosen_logits)}")
            wandb_log["eval/logits/chosen"] = eval_chosen_logits
        if eval_rejected_logits is not None:
            logits_metrics.append(f"Rejected Logits: {self._format_metric(eval_rejected_logits)}")
            wandb_log["eval/logits/rejected"] = eval_rejected_logits
        
        # [Logger]
        logger.info("=" * 80)
        logger.info(f"❄️ EVALUATION | EPOCH {state.epoch:.2f}")
        if basic_metrics:
            logger.info("")
            logger.info("Basic evaluation metrics:")
            for metric in basic_metrics:
                logger.info(f"   • {metric}")
        if reward_metrics:
            logger.info("")
            logger.info("Reward metrics:")
            for metric in reward_metrics:
                logger.info(f"   • {metric}")
        if logits_metrics:
            logger.info("")
            logger.info("Logits / LogProbs metrics:")
            for metric in logits_metrics:
                logger.info(f"   • {metric}")
        logger.info("=" * 80 + "\n")
        
        # [Wandb]
        wandb.log(wandb_log, step=state.global_step)
        
    def on_epoch_end(self, args, state, control, logs=None, **kwargs):
        
        epoch_summary = []
        wandb_log = {
            "epoch_summary/epoch": state.epoch,
            "epoch_summary/global_step": state.global_step,
        }
        
        if hasattr(self, 'best_eval_accuracy') and self.best_eval_accuracy > 0:
            epoch_summary.append(f"Best Accuracy: {self._format_metric(self.best_eval_accuracy * 100)}%")
            wandb_log["epoch_summary/best_accuracy"] = self.best_eval_accuracy
        if hasattr(self, 'best_eval_margin') and self.best_eval_margin > 0:
            epoch_summary.append(f"Best Margin: {self._format_metric(self.best_eval_margin)}")
            wandb_log["epoch_summary/best_margin"] = self.best_eval_margin
        
        # [Logger]
        logger.info("=" * 80)
        logger.info(f"🎯 EPOCH {state.epoch} COMPLETED")
        if epoch_summary:
            logger.info("")
            logger.info("Summary:")
            for metric in epoch_summary:
                logger.info(f"   • {metric}")
        logger.info("=" * 80 + "\n")
        
        # [Wandb]
        wandb.log(wandb_log, step=state.global_step)
            
    def on_train_end(self, args, state, control, logs=None, **kwargs):
        
        final_summary = []
        wandb_log = {
            "final_summary/total_steps": state.global_step,
            "final_summary/total_epochs": state.epoch,
        }
        
        if hasattr(self, 'best_eval_accuracy') and self.best_eval_accuracy > 0:
            final_summary.append(f"Best Accuracy Achieved: {self._format_metric(self.best_eval_accuracy * 100)}%")
            wandb_log["final_summary/best_accuracy"] = self.best_eval_accuracy
        if hasattr(self, 'best_eval_margin') and self.best_eval_margin > 0:
            final_summary.append(f"Best Margin Achieved: {self._format_metric(self.best_eval_margin)}")
            wandb_log["final_summary/best_margin"] = self.best_eval_margin
        final_summary.append(f"Total Steps: {state.global_step}")
        final_summary.append(f"Total Epochs: {state.epoch}")
        
        # [Logger]
        logger.info("=" * 80)
        logger.info("🎉 TRAINING COMPLETED!")
        if final_summary:
            logger.info("")
            logger.info("Summary:")
            for metric in final_summary:
                logger.info(f"   • {metric}")
        logger.info("=" * 80)
        
        # [Wandb]   
        wandb.log(wandb_log, step=state.global_step)     


class SecDPOTrainer(SecTrainer):
    
    def __init__(
            self,
            config: DPOTrainingConfig,
            tokenizer,
            model,
            ref_model,
            train_dataset: SecDPODataset,
            val_dataset: Optional[SecDPODataset]
    ):
        super().__init__()
        self.config = config
        self.tokenizer = tokenizer
        self.model = model
        if ref_model is None:
            ref_model = self.create_ref_model(model)
        ref_model.eval()
        for param in ref_model.parameters():
            param.requires_grad = False
        self.ref_model = ref_model
        self.train_dataset = train_dataset
        self.val_dataset = val_dataset

        training_args = DPOConfig(
            output_dir=self.config.output_dir,
            logging_steps=self.config.logging_steps,
            beta=self.config.beta,
            per_device_train_batch_size=self.config.batch_size,
            gradient_accumulation_steps=self.config.grad_acc_steps,
            learning_rate=self.config.learning_rate,
            adam_epsilon=self.config.adam_epsilon,
            warmup_steps=self.config.warmup_steps,
            max_grad_norm=self.config.max_grad_norm,
            num_train_epochs=self.config.num_train_epochs,
            eval_strategy="epoch",
            save_strategy="epoch",
            dataloader_num_workers=self.config.num_workers_dataloader
        )
        self.dpo_trainer = DPOTrainer(
            model=self.model,
            args=training_args,
            ref_model=self.ref_model,
            train_dataset=self.train_dataset,
            eval_dataset=self.val_dataset,
            processing_class=tokenizer
        )
        
        logging_callback = DPOTrainerLoggingCallback()
        self.dpo_trainer.add_callback(logging_callback)

    def train(self):

        total_samples = len(self.train_dataset) // self.config.batch_size
        batch_size = self.config.batch_size * self.config.grad_acc_steps
        total_steps = total_samples // self.config.grad_acc_steps * self.config.num_train_epochs

        logger.info('***** Running DPO training with security dataset *****')
        logger.info('  Num samples = %d', total_samples)
        logger.info('  Num epoch = %d', self.config.num_train_epochs)
        logger.info('  Batch size = %d', self.config.batch_size)
        logger.info('  Gradient Accumulation steps = %d', self.config.grad_acc_steps)
        logger.info('  Total batch size (w. accumulation) = %d', batch_size)
        logger.info('  Total optimization steps = %d', total_steps)
        logger.info('  Logging steps = %d', self.config.logging_steps)
        if self.val_dataset:
            total_val_samples = len(self.val_dataset) // self.config.batch_size
            logger.info('  Num val samples = %d', total_val_samples)
        self.model.print_trainable_parameters()

        self.dpo_trainer.train()
