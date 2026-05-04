from __future__ import annotations
import logging
from collections import OrderedDict
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim.lr_scheduler import LambdaLR
from metrics.fur.config import FURConfig
logger = logging.getLogger(__name__)

def get_batch_loss(output_logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    shifted_labels = labels[..., 1:].contiguous()
    output = output_logits[..., :-1, :].contiguous()
    loss_function = nn.CrossEntropyLoss(ignore_index=-100, reduction='none')
    loss = loss_function(output.transpose(-1, -2), shifted_labels).sum(dim=-1)
    return loss

def _chunked_kl_div(current_logits: torch.Tensor, oracle_logits: torch.Tensor, chunk_size: int=32) -> torch.Tensor:
    batch_size, seq_len, vocab_size = current_logits.shape
    total_kl = torch.tensor(0.0, device=current_logits.device)
    for start in range(0, seq_len, chunk_size):
        end = min(start + chunk_size, seq_len)
        cur_chunk = F.log_softmax(current_logits[:, start:end, :].float(), dim=-1)
        orc_chunk = F.log_softmax(oracle_logits[:, start:end, :].float(), dim=-1)
        chunk_kl = F.kl_div(cur_chunk, orc_chunk, reduction='sum', log_target=True)
        total_kl = total_kl + chunk_kl
        del cur_chunk, orc_chunk
    return total_kl / batch_size

def _compute_oracle_cache(model: nn.Module, forget_data: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]], retain_data: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]], original_ff2_state: OrderedDict) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    _save_and_swap_ff2(model, original_ff2_state)
    with torch.no_grad():
        forget_oracle_losses = []
        for input_ids, labels, attention_mask in forget_data:
            oracle_out = model(input_ids, labels=labels, attention_mask=attention_mask)
            forget_oracle_losses.append(get_batch_loss(oracle_out.logits, labels).detach())
            del oracle_out
        retain_oracle_logits = []
        for retain_ids, retain_labels, retain_mask in retain_data:
            oracle_out = model(retain_ids, labels=retain_labels, attention_mask=retain_mask)
            retain_oracle_logits.append(oracle_out.logits.detach())
            del oracle_out
    _restore_saved_ff2(model)
    return (forget_oracle_losses, retain_oracle_logits)

def compute_npo_kl_loss(model: nn.Module, forget_inputs: tuple[torch.Tensor, torch.Tensor, torch.Tensor], retain_inputs: tuple[torch.Tensor, torch.Tensor, torch.Tensor], cached_forget_oracle_loss: torch.Tensor, cached_retain_oracle_logits: torch.Tensor, beta: float=0.1, npo_coeff: float=1.0, kl_coeff: float=1.0) -> torch.Tensor:
    input_ids, labels, attention_mask = forget_inputs
    retain_input_ids, retain_labels, retain_attention_mask = retain_inputs
    outputs = model(input_ids, labels=labels, attention_mask=attention_mask)
    forget_loss_current = get_batch_loss(outputs.logits, labels)
    del outputs
    neg_log_ratios = forget_loss_current - cached_forget_oracle_loss
    forget_loss = -F.logsigmoid(beta * neg_log_ratios).mean() * 2 / beta
    del forget_loss_current, neg_log_ratios
    current_retain_out = model(retain_input_ids, labels=retain_labels, attention_mask=retain_attention_mask)
    retain_loss = _chunked_kl_div(current_retain_out.logits, cached_retain_oracle_logits, chunk_size=32)
    del current_retain_out
    loss = npo_coeff * forget_loss + kl_coeff * retain_loss
    return loss
_ff2_stash: OrderedDict | None = None

def _save_and_swap_ff2(model: nn.Module, target_state: OrderedDict) -> None:
    global _ff2_stash
    _ff2_stash = OrderedDict()
    stash_device = torch.device('cpu')
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name in target_state:
                _ff2_stash[name] = param.data.to(stash_device, copy=True)
                param.data.copy_(target_state[name].to(param.device))

def _restore_saved_ff2(model: nn.Module) -> None:
    global _ff2_stash
    if _ff2_stash is None:
        return
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name in _ff2_stash:
                param.data.copy_(_ff2_stash[name].to(param.device))
    _ff2_stash = None

def freeze_non_ff2(model: nn.Module, param_pattern: str='mlp.down_proj.weight') -> int:
    trainable_count = 0
    for name, param in model.named_parameters():
        is_ff2 = param_pattern in name
        param.requires_grad = is_ff2
        if is_ff2:
            trainable_count += 1
    if trainable_count == 0:
        sample_names = [name for name, _ in zip((n for n, _ in model.named_parameters()), range(10))]
        raise ValueError(f"No parameters matched ff2_param_pattern='{param_pattern}'. This model may use different layer naming. Sample parameter names: {sample_names}")
    logger.debug(f"Froze all params except {trainable_count} matching '{param_pattern}'")
    return trainable_count

def get_ff2_state_dict(model: nn.Module, param_pattern: str='mlp.down_proj.weight', keep_on_gpu: bool=False) -> OrderedDict:
    ff2_state = OrderedDict()
    for name, param in model.named_parameters():
        if param_pattern in name:
            if keep_on_gpu:
                ff2_state[name] = param.data.clone()
            else:
                ff2_state[name] = param.data.clone().cpu()
    if len(ff2_state) == 0:
        sample_names = [n for n, _ in zip((n for n, _ in model.named_parameters()), range(10))]
        raise ValueError(f"No parameters matched ff2_param_pattern='{param_pattern}'. This model may use different layer naming. Sample parameter names: {sample_names}")
    logger.debug(f'Saved {len(ff2_state)} FF2 parameter tensors')
    return ff2_state

def restore_ff2_state_dict(model: nn.Module, ff2_state: OrderedDict) -> None:
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name in ff2_state:
                param.data.copy_(ff2_state[name].to(param.device))

def get_linear_schedule_with_warmup(optimizer, num_warmup_steps, num_training_steps, last_epoch=-1):

    def lr_lambda(current_step: int):
        if current_step < num_warmup_steps:
            return float(current_step) / float(max(1, num_warmup_steps))
        return max(0.0, float(num_training_steps - current_step) / float(max(1, num_training_steps - num_warmup_steps)))
    return LambdaLR(optimizer, lr_lambda, last_epoch)

def unlearn_step(model: nn.Module, forget_data: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]], retain_data: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]], original_ff2_state: OrderedDict, config: FURConfig) -> None:
    if isinstance(forget_data, tuple) and isinstance(forget_data[0], torch.Tensor):
        forget_data = [forget_data]
    if isinstance(retain_data, tuple) and isinstance(retain_data[0], torch.Tensor):
        retain_data = [retain_data]
    if config.ff2_only:
        freeze_non_ff2(model, config.ff2_param_pattern)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=config.learning_rate)
    total_steps = config.num_epochs * len(forget_data)
    num_warmup = 0 if not config.warmup else 1
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=num_warmup, num_training_steps=total_steps)
    logger.debug('Pre-computing oracle outputs for %d forget + %d retain items', len(forget_data), len(retain_data))
    forget_oracle_losses, retain_oracle_logits = _compute_oracle_cache(model, forget_data, retain_data, original_ff2_state)
    model.train()
    for epoch in range(config.num_epochs):
        for f_idx, forget_item in enumerate(forget_data):
            r_idx = f_idx % len(retain_data)
            retain_item = retain_data[r_idx]
            optimizer.zero_grad()
            loss = compute_npo_kl_loss(model=model, forget_inputs=forget_item, retain_inputs=retain_item, cached_forget_oracle_loss=forget_oracle_losses[f_idx], cached_retain_oracle_logits=retain_oracle_logits[r_idx], beta=config.beta, npo_coeff=config.npo_coeff, kl_coeff=config.kl_coeff)
            loss.backward()
            if config.max_grad_norm > 0:
                grad_norm = torch.nn.utils.clip_grad_norm_(trainable_params, config.max_grad_norm)
                logger.debug(f'  Epoch {epoch} item {f_idx}: loss={loss.item():.4f}, grad_norm={grad_norm:.4f}')
            else:
                logger.debug(f'  Epoch {epoch} item {f_idx}: loss={loss.item():.4f}')
            optimizer.step()
            scheduler.step()
            del loss
            torch.cuda.empty_cache()
    del optimizer, scheduler, forget_oracle_losses, retain_oracle_logits
    torch.cuda.empty_cache()
    model.eval()
