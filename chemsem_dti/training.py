"""Expert optimization and data-loader random-number helpers."""
import random
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from tqdm import tqdm

def move_batch_to_device(batch, device):
    return {k: v.to(device) for k, v in batch.items()}


def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def make_loader_generator(seed, offset=0):
    generator = torch.Generator()
    generator.manual_seed(int(seed) + int(offset))
    return generator


def cross_covariance_decouple_loss(h_structure, h_semantic):
    if h_structure.size(0) < 2:
        return h_structure.new_tensor(0.0)
    h_structure = h_structure - h_structure.mean(dim=0, keepdim=True)
    h_semantic = h_semantic - h_semantic.mean(dim=0, keepdim=True)
    h_structure = h_structure / (h_structure.std(dim=0, keepdim=True, unbiased=False) + 1e-4)
    h_semantic = h_semantic / (h_semantic.std(dim=0, keepdim=True, unbiased=False) + 1e-4)
    cov = h_structure.transpose(0, 1).matmul(h_semantic) / max(1, h_structure.size(0) - 1)
    return cov.pow(2).mean()


def environment_risk_variance_loss(logits, labels, env_labels, criterion, min_count=8):
    env_losses = []
    for env_id in torch.unique(env_labels):
        mask = env_labels == env_id
        if int(mask.sum().item()) >= min_count:
            env_losses.append(criterion(logits[mask], labels[mask]))
    if len(env_losses) < 2:
        return logits.new_tensor(0.0)
    stacked = torch.stack(env_losses)
    return stacked.var(unbiased=False)


def gate_balance_loss(gate, min_mean=0.2):
    if gate.size(-1) < 2:
        return gate.new_tensor(0.0)
    branch_mean = gate.mean(dim=0)
    target = gate.new_full(branch_mean.shape, float(min_mean))
    return F.relu(target - branch_mean).pow(2).mean()


def scheduled_weight(base_weight, epoch, warmup_epochs=0, ramp_epochs=1):
    if base_weight <= 0:
        return 0.0
    if epoch <= warmup_epochs:
        return 0.0
    if ramp_epochs <= 1:
        return float(base_weight)
    progress = min(1.0, max(0.0, (epoch - warmup_epochs) / float(ramp_epochs)))
    return float(base_weight) * progress


def linearly_decayed_weight(start_weight, final_weight, epoch, decay_epochs=0):
    start_weight = max(float(start_weight), 0.0)
    final_weight = max(float(final_weight), 0.0)
    if decay_epochs <= 0 or start_weight == final_weight:
        return start_weight
    progress = min(1.0, max(0.0, (epoch - 1) / float(decay_epochs)))
    return start_weight + (final_weight - start_weight) * progress


def train_epoch(model, loader, optimizer, criterion, device, epoch, total_epochs, ema=None):
    model.train()
    total_loss, total, correct = 0.0, 0, 0
    ablation_mode = getattr(model, "ablation_mode", "full")
    use_structure = ablation_mode != "no_topology"
    use_semantic = ablation_mode != "no_semantic"
    use_environment = ablation_mode != "no_env"
    branch_loss_weight = linearly_decayed_weight(
        getattr(model, "branch_loss_weight", 0.0),
        getattr(model, "branch_loss_final_weight", getattr(model, "branch_loss_weight", 0.0)),
        epoch,
        getattr(model, "branch_loss_decay_epochs", 0),
    )
    pbar = tqdm(loader, desc=f"Epoch {epoch}/{total_epochs}", leave=False)
    for batch in pbar:
        batch = move_batch_to_device(batch, device)
        labels = batch["label"]
        env_labels = batch.get("env")

        optimizer.zero_grad()
        logits, reps = model(batch)
        loss = criterion(logits, labels)
        env_scale_kwargs = dict(
            epoch=epoch,
            warmup_epochs=getattr(model, "env_warmup_epochs", 0),
            ramp_epochs=getattr(model, "env_ramp_epochs", 1),
        )

        if use_structure and use_semantic and branch_loss_weight > 0:
            branch_loss = 0.5 * (
                criterion(reps["structure_logits"], labels)
                + criterion(reps["semantic_logits"], labels)
            )
            loss = loss + branch_loss_weight * branch_loss

        if use_environment and use_semantic and env_labels is not None and reps.get("semantic_env_logits") is not None:
            semantic_env_weight = scheduled_weight(
                getattr(model, "semantic_env_loss_weight", 0.0),
                **env_scale_kwargs,
            )
            if semantic_env_weight > 0 and reps["semantic_env_logits"].size(-1) > 1:
                loss = loss + semantic_env_weight * criterion(reps["semantic_env_logits"], env_labels)

        if use_environment and use_structure and env_labels is not None and reps.get("structure_env_logits") is not None:
            structure_env_weight = scheduled_weight(
                getattr(model, "structure_env_loss_weight", 0.0),
                **env_scale_kwargs,
            )
            if structure_env_weight > 0 and reps["structure_env_logits"].size(-1) > 1:
                loss = loss + structure_env_weight * criterion(reps["structure_env_logits"], env_labels)

        env_rex_weight = scheduled_weight(
            getattr(model, "env_rex_weight", 0.0),
            **env_scale_kwargs,
        )
        if use_environment and use_semantic and env_labels is not None and env_rex_weight > 0:
            env_rex_loss = environment_risk_variance_loss(
                reps["semantic_logits"],
                labels,
                env_labels,
                criterion,
                min_count=getattr(model, "env_min_count", 8),
            )
            loss = loss + env_rex_weight * env_rex_loss

        gate_balance_weight = getattr(model, "gate_balance_weight", 0.0)
        if use_structure and use_semantic and gate_balance_weight > 0 and reps.get("fusion_gate") is not None:
            loss = loss + gate_balance_weight * gate_balance_loss(
                reps["fusion_gate"],
                min_mean=getattr(model, "gate_min_mean", 0.2),
            )

        # Keeps graph-structure and unordered chemical-semantic representations
        # from collapsing into the same latent factors.
        if use_structure and use_semantic and getattr(model, "decouple_weight", 0.0) > 0:
            decouple_loss = cross_covariance_decouple_loss(
                reps["structure"],
                reps["chemical_semantic"],
            )
            loss = loss + model.decouple_weight * decouple_loss

        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()
        if ema is not None:
            ema.update(model)

        preds = logits.argmax(dim=-1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)
        total_loss += loss.item() * labels.size(0)
        pbar.set_postfix(loss=total_loss / max(1, total), acc=correct / max(1, total))

    return {
        "loss": total_loss / max(1, total),
        "accuracy": correct / max(1, total),
        "branch_loss_weight": branch_loss_weight,
    }
