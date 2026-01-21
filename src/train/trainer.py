import logging

import torch
import torch.nn.functional as F
from transformers import Trainer


logger = logging.getLogger()


def token_weighted_loss(loss_type: str, inputs: torch.Tensor, targets: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """
    Compute token-weighted loss for different loss types.
    
    1. cross-entropy (ce)
    inputs : logits
    targets: labels
    weights: per-token weights
    
    2. KL divergence (kl)
    inputs : log_probs
    targets: ref_log_probs
    weights: per-token weights
    
    Args:
        loss_type: Type of loss.
        inputs: Input tensor.
        targets: Target tensor.
        weights: Per-token weights.
        
    Returns:
        Weighted loss scalar.
    """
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


class SecTrainer(Trainer):
    """
    Security-aware Trainer that combines LM loss with KL divergence loss.
    
    This trainer inherits from transformers.Trainer and overrides compute_loss to implement a custom training objective:
    - LM Loss: Cross-entropy on security-focused tokens (weighted by `weights`)
    - KL Loss: KL divergence on non-security tokens to maintain similarity to reference model (weighted by `1 - weights`)
    
    Args:
        ref_model: Reference model for KL divergence computation.
        *args, **kwargs: Arguments passed to transformers.Trainer.
    """
    
    def __init__(self, ref_model, *args, **kwargs):
        
        super().__init__(*args, **kwargs)
        
        self.ref_model = ref_model
        self.ref_model.eval()
        for param in self.ref_model.parameters():
            param.requires_grad = False
        self.ref_model.to(self.args.device)
        
        logger.info("SecOrigTrainer initialized with reference model on device: %s", self.args.device)

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        """
        Compute the combined LM loss and KL divergence loss.
        
        Args:
            model: The model being trained.
            inputs: Dictionary containing input_ids, attention_mask, and weights.
            return_outputs: Whether to return model outputs along with loss.
            num_items_in_batch: Optional number of items in batch (for gradient accumulation).
            
        Returns:
            loss or (loss, outputs) depending on return_outputs.
        """
        # Unpack inputs
        input_ids = inputs['input_ids']            # [bsz, seq]
        attention_mask = inputs['attention_mask']  # [bsz, seq]
        weights = inputs['weights']                # [bsz, seq]
        
        # Forward pass through the model
        outputs = model(input_ids, attention_mask=attention_mask)
        logits = outputs.logits  # [bsz, seq, V]
        
        # Forward pass through reference model (no gradients)
        with torch.no_grad():
            ref_outputs = self.ref_model(input_ids, attention_mask=attention_mask)
            ref_logits = ref_outputs.logits  # [bsz, seq, V]
        
        # Shift for autoregressive prediction alignment
        shift_logits = logits[..., :-1, :].contiguous()           # [bsz, seq - 1, V]
        shift_ref_logits = ref_logits[..., :-1, :].contiguous()   # [bsz, seq - 1, V]
        shift_labels = input_ids[..., 1:].contiguous()            # [bsz, seq - 1]
        shift_weights = weights[..., 1:].contiguous()             # [bsz, seq - 1]
        
        # LM Loss (cross-entropy on security tokens)
        lm_loss = token_weighted_loss('ce', shift_logits, shift_labels, shift_weights)
        
        # KL Loss (KL divergence on non-security tokens to maintain similarity to reference)
        pred_log_probs = F.log_softmax(shift_logits, dim=-1)      # [bsz, seq - 1, V]
        ref_log_probs = F.log_softmax(shift_ref_logits, dim=-1)   # [bsz, seq - 1, V]
        kl_loss = token_weighted_loss('kl', pred_log_probs, ref_log_probs, 1 - shift_weights)
        
        # Total loss
        loss = lm_loss + kl_loss
        
        # Log detailed loss metrics
        self.log({
            "train/lm_loss": lm_loss.item(),
            "train/kl_loss": kl_loss.item()
        })
        
        if return_outputs:
            return (loss, outputs)
        return loss


class CorrTrainer(Trainer):
    """
    Functional Correctness Trainer that uses weighted cross-entropy loss.
    
    This trainer inherits from transformers.Trainer and overrides compute_loss to implement
    a token-weighted cross-entropy loss for code generation training.
    
    Args:
        *args, **kwargs: Arguments passed to transformers.Trainer.
    """

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        """
        Compute the weighted cross-entropy loss.
        
        Args:
            model: The model being trained.
            inputs: Dictionary containing input_ids, attention_mask, and weights.
            return_outputs: Whether to return model outputs along with loss.
            num_items_in_batch: Optional number of items in batch (for gradient accumulation).
            
        Returns:
            loss or (loss, outputs) depending on return_outputs.
        """
        # Unpack inputs
        input_ids = inputs['input_ids']            # [bsz, seq]
        attention_mask = inputs['attention_mask']  # [bsz, seq]
        weights = inputs['weights']                # [bsz, seq]
        
        # Forward pass through the model
        outputs = model(input_ids, attention_mask=attention_mask)
        logits = outputs.logits  # [bsz, seq, V]
        
        # Shift for autoregressive prediction alignment
        shift_logits = logits[..., :-1, :].contiguous()   # [bsz, seq - 1, V]
        shift_labels = input_ids[..., 1:].contiguous()    # [bsz, seq - 1]
        shift_weights = weights[..., 1:].contiguous()     # [bsz, seq - 1]
        
        # Weighted cross-entropy loss
        loss = token_weighted_loss('ce', shift_logits, shift_labels, shift_weights)
        
        if return_outputs:
            return (loss, outputs)
        return loss
