#!/usr/bin/env python3
"""
schedulers.py - Learning rate schedulers including cosine warmup

Based on the successful approach from the other team.
"""

import numpy as np
import torch


def cosine_scheduler_with_warmup(
    base_value: float,
    final_value: float,
    epochs: int,
    niter_per_ep: int,
    warmup_epochs: int = 30,
    start_warmup_value: float = 0,
    already_trained_epochs: int = 0
):
    """
    Cosine learning rate schedule with linear warmup.
    
    Args:
        base_value: Initial learning rate after warmup
        final_value: Final learning rate
        epochs: Total number of epochs
        niter_per_ep: Number of iterations per epoch
        warmup_epochs: Number of warmup epochs
        start_warmup_value: Starting learning rate for warmup
        already_trained_epochs: Number of epochs already trained (for resuming)
    
    Returns:
        Array of learning rates for each iteration
    """
    warmup_schedule = np.array([])
    warmup_iters = warmup_epochs * niter_per_ep
    
    if warmup_epochs > 0:
        warmup_schedule = np.linspace(start_warmup_value, base_value, warmup_iters)
    
    iters = np.arange(epochs * niter_per_ep - warmup_iters)
    schedule = final_value + 0.5 * (base_value - final_value) * (1 + np.cos(np.pi * iters / len(iters)))
    
    schedule = np.concatenate((warmup_schedule, schedule))
    
    # Handle resuming from checkpoint
    if already_trained_epochs > 0:
        start_idx = already_trained_epochs * niter_per_ep
        schedule = schedule[start_idx:]
    
    assert len(schedule) == epochs * niter_per_ep, f"Schedule length mismatch: {len(schedule)} vs {epochs * niter_per_ep}"
    
    return schedule


def update_lr(optimizer, lr):
    """Update learning rate for all parameter groups."""
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr


class CosineWarmupScheduler:
    """
    Wrapper class for cosine warmup scheduler.
    
    Usage:
        scheduler = CosineWarmupScheduler(
            optimizer, base_lr=0.001, final_lr=1e-5,
            epochs=300, steps_per_epoch=len(train_loader),
            warmup_epochs=30
        )
        
        # In training loop:
        for epoch in range(epochs):
            for batch_idx, batch in enumerate(train_loader):
                scheduler.step(epoch * len(train_loader) + batch_idx)
                # ... training code ...
    """
    
    def __init__(
        self,
        optimizer,
        base_lr=1e-3,
        final_lr=1e-5,
        epochs=300,
        steps_per_epoch=100,
        warmup_epochs=30,
        start_warmup_lr=0
    ):
        self.optimizer = optimizer
        self.schedule = cosine_scheduler_with_warmup(
            base_value=base_lr,
            final_value=final_lr,
            epochs=epochs,
            niter_per_ep=steps_per_epoch,
            warmup_epochs=warmup_epochs,
            start_warmup_value=start_warmup_lr
        )
        self.current_step = 0
    
    def step(self, step=None):
        """Update learning rate based on step."""
        if step is not None:
            self.current_step = step
        
        if self.current_step < len(self.schedule):
            lr = self.schedule[self.current_step]
            update_lr(self.optimizer, lr)
        
        self.current_step += 1
        
        return self.get_last_lr()[0]
    
    def get_last_lr(self):
        """Get current learning rate."""
        return [group['lr'] for group in self.optimizer.param_groups]


def compare_schedulers(epochs=300, warmup_epochs=30):
    """Visualize different scheduler behaviors."""
    import matplotlib.pyplot as plt
    
    steps_per_epoch = 100
    total_steps = epochs * steps_per_epoch
    
    # Standard cosine
    standard = np.array([
        0.001 * (1 + np.cos(np.pi * i / total_steps)) / 2 
        for i in range(total_steps)
    ])
    
    # Cosine with warmup
    with_warmup = cosine_scheduler_with_warmup(
        base_value=0.001,
        final_value=1e-5,
        epochs=epochs,
        niter_per_ep=steps_per_epoch,
        warmup_epochs=warmup_epochs
    )
    
    # Their high LR with warmup
    high_lr = cosine_scheduler_with_warmup(
        base_value=0.01,  # 10x higher
        final_value=0.005,
        epochs=epochs,
        niter_per_ep=steps_per_epoch,
        warmup_epochs=warmup_epochs
    )
    
    # Plot
    fig, ax = plt.subplots(figsize=(12, 6))
    
    x = np.arange(total_steps) / steps_per_epoch  # Convert to epochs
    
    ax.plot(x, standard, label='Standard Cosine', alpha=0.7)
    ax.plot(x, with_warmup, label='Cosine + Warmup (your LR)', alpha=0.7)
    ax.plot(x, high_lr, label='Cosine + Warmup (their high LR)', alpha=0.7)
    
    ax.axvline(x=warmup_epochs, color='gray', linestyle='--', alpha=0.5, label='End of warmup')
    
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Learning Rate')
    ax.set_title('Learning Rate Schedules Comparison')
    ax.legend()
    ax.set_yscale('log')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('lr_schedules_comparison.png', dpi=100)
    print("Saved learning rate comparison to lr_schedules_comparison.png")


if __name__ == "__main__":
    # Test the scheduler
    print("Testing Cosine Warmup Scheduler...")
    
    # Create dummy optimizer
    model = torch.nn.Linear(10, 10)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    
    # Create scheduler
    scheduler = CosineWarmupScheduler(
        optimizer,
        base_lr=0.001,
        final_lr=1e-5,
        epochs=10,
        steps_per_epoch=50,
        warmup_epochs=2
    )
    
    # Test stepping through
    lrs = []
    for epoch in range(10):
        for batch in range(50):
            lr = scheduler.step()
            lrs.append(lr)
    
    print(f"Learning rates - First 10: {lrs[:10]}")
    print(f"Learning rates - After warmup: {lrs[100:110]}")
    print(f"Learning rates - Last 10: {lrs[-10:]}")
    
    # Compare schedulers visually
    compare_schedulers()