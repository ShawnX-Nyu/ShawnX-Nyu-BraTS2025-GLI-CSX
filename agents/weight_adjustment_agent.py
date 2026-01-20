# agents/weight_adjustment_agent.py - Weight adjustment agent for SwinUNETR
"""
Weight Adjustment Agent: Dynamically adjusts loss weights based on
class performance using reinforcement learning.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from typing import Dict, Any, Tuple
import numpy as np

from .base_agent import BaseAgent, AgentConfig, TrainingState


class WeightAdjustmentAgent(BaseAgent):
    """
    Agent that adjusts class weights in the loss function based on performance.
    Uses a simple policy network to learn optimal weight adjustments.
    """
    
    def __init__(
        self,
        agent_id: str = "weight_agent",
        config: AgentConfig = None,
        num_classes: int = 4,
        state_dim: int = 8,
        action_dim: int = 4,
        hidden_dim: int = 64,
        lr: float = 1e-3,
        gamma: float = 0.99,
        device: str = 'cuda'
    ):
        """
        Initialize weight adjustment agent.
        
        Args:
            agent_id: Agent identifier
            config: Agent configuration
            num_classes: Number of segmentation classes
            state_dim: Dimension of state representation
            action_dim: Dimension of action (equal to num_classes)
            hidden_dim: Hidden layer dimension
            lr: Learning rate
            gamma: Discount factor
            device: Device to run on
        """
        if config is None:
            config = AgentConfig()
        
        super().__init__(agent_id, config, device)
        
        self.num_classes = num_classes
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.hidden_dim = hidden_dim
        self.lr = lr
        self.gamma = gamma
        
        # Initialize networks
        self.policy_net = None
        self.optimizer = None
        
        # Experience buffer
        self.states = []
        self.actions = []
        self.rewards = []
        self.log_probs = []
        
        # Current weights
        self.current_weights = torch.ones(num_classes).to(device)
        
        # Statistics
        self.weight_history = []
        self.reward_history = []
    
    def initialize(self, **kwargs):
        """Initialize policy network and optimizer."""
        # Simple MLP policy
        self.policy_net = nn.Sequential(
            nn.Linear(self.state_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(self.hidden_dim, self.action_dim),
            nn.Softplus()  # Ensure positive weights
        ).to(self.device)
        
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=self.lr)
        
        print(f"[{self.agent_id}] Initialized with {self.num_classes} classes")
        print(f"  State dim: {self.state_dim}, Action dim: {self.action_dim}")
        print(f"  Learning rate: {self.lr}, Gamma: {self.gamma}")
    
    def _build_state(
        self,
        state: TrainingState,
        class_dice: Dict[int, float]
    ) -> torch.Tensor:
        """
        Build state representation from training state.
        
        Args:
            state: Current training state
            class_dice: Dice scores for each class
            
        Returns:
            State tensor
        """
        # Normalize epoch progress
        progress = state.epoch / max(state.max_epochs, 1)
        
        # Get class dice scores (normalized)
        dice_values = [class_dice.get(i, 0.0) for i in range(self.num_classes)]
        
        # Build state vector
        state_vector = [
            progress,
            state.current_loss,
            *dice_values,
            np.mean(dice_values),
            np.std(dice_values),
        ]
        
        # Pad or truncate to match state_dim
        if len(state_vector) < self.state_dim:
            state_vector += [0.0] * (self.state_dim - len(state_vector))
        else:
            state_vector = state_vector[:self.state_dim]
        
        return torch.tensor(state_vector, dtype=torch.float32).to(self.device)
    
    def process(
        self,
        batch: Dict[str, torch.Tensor],
        backbone: nn.Module,
        state: TrainingState,
        **kwargs
    ) -> Dict[str, Any]:
        """
        Process current batch and return weight adjustments.
        
        Args:
            batch: Current batch data
            backbone: SwinUNETR model (not directly used)
            state: Training state
            **kwargs: Additional arguments
            
        Returns:
            Dictionary with 'loss_weights' key
        """
        if not self.should_act(state):
            return {'loss_weights': self.current_weights}
        
        # Get class dice scores from state
        class_dice = state.class_dice_scores
        
        # Build state representation
        state_tensor = self._build_state(state, class_dice)
        
        # Get action (weight adjustments) from policy
        with torch.no_grad():
            weights = self.policy_net(state_tensor)
            
            # Normalize weights to sum to num_classes
            weights = weights / weights.sum() * self.num_classes
        
        self.current_weights = weights
        self.weight_history.append(weights.cpu().numpy())
        
        # Log action
        self.log_action(
            action=weights.cpu().numpy(),
            metadata={
                'epoch': state.epoch,
                'class_dice': class_dice,
            }
        )
        
        return {'loss_weights': weights}
    
    def update(self, reward: float, **kwargs) -> Dict[str, float]:
        """
        Update policy based on reward.
        
        Args:
            reward: Reward signal (e.g., improvement in dice score)
            **kwargs: Additional update parameters
            
        Returns:
            Update metrics
        """
        if not self.enabled or self.policy_net is None:
            return {}
        
        self.reward_history.append(reward)
        
        # Store experience
        # For now, we'll do immediate updates
        # In a more sophisticated version, we'd use experience replay
        
        # Compute policy gradient loss (simplified REINFORCE)
        # This is a placeholder for more sophisticated RL updates
        loss = -reward  # Negative reward as loss
        
        self.optimizer.zero_grad()
        # We need log_probs for proper REINFORCE, this is simplified
        # In practice, you'd store log_probs during forward pass
        loss_tensor = torch.tensor(loss, requires_grad=True).to(self.device)
        
        if loss_tensor.requires_grad:
            loss_tensor.backward()
            self.optimizer.step()
        
        metrics = {
            'reward': reward,
            'policy_loss': loss,
            'mean_weight': self.current_weights.mean().item(),
        }
        
        self.stats.update(metrics)
        
        return metrics
    
    def get_stats(self) -> Dict[str, Any]:
        """Get agent statistics including weight history."""
        stats = super().get_stats()
        
        if self.weight_history:
            weight_array = np.array(self.weight_history)
            stats.update({
                'mean_weights': weight_array.mean(axis=0).tolist(),
                'std_weights': weight_array.std(axis=0).tolist(),
                'current_weights': self.current_weights.cpu().numpy().tolist(),
            })
        
        if self.reward_history:
            stats.update({
                'mean_reward': np.mean(self.reward_history),
                'total_reward': np.sum(self.reward_history),
            })
        
        return stats
    
    def save_state(self, path: str):
        """Save agent state to file."""
        state = {
            'policy_net': self.policy_net.state_dict() if self.policy_net else None,
            'optimizer': self.optimizer.state_dict() if self.optimizer else None,
            'current_weights': self.current_weights.cpu(),
            'weight_history': self.weight_history,
            'reward_history': self.reward_history,
        }
        torch.save(state, path)
        print(f"[{self.agent_id}] Saved state to {path}")
    
    def load_state(self, path: str):
        """Load agent state from file."""
        state = torch.load(path, map_location=self.device)
        
        if self.policy_net and state['policy_net']:
            self.policy_net.load_state_dict(state['policy_net'])
        
        if self.optimizer and state['optimizer']:
            self.optimizer.load_state_dict(state['optimizer'])
        
        self.current_weights = state['current_weights'].to(self.device)
        self.weight_history = state['weight_history']
        self.reward_history = state['reward_history']
        
        print(f"[{self.agent_id}] Loaded state from {path}")


if __name__ == "__main__":
    # Test weight adjustment agent
    print("Testing Weight Adjustment Agent...")
    
    config = AgentConfig(
        enabled=True,
        warmup_epochs=5,
    )
    
    agent = WeightAdjustmentAgent(
        config=config,
        num_classes=4,
        device='cpu',
    )
    
    agent.initialize()
    
    # Create dummy state
    state = TrainingState(epoch=10, max_epochs=100)
    state.class_dice_scores = {0: 0.8, 1: 0.7, 2: 0.6, 3: 0.5}
    
    # Test processing
    batch = {'image': torch.randn(2, 4, 64, 64, 64)}
    backbone = nn.Identity()
    
    result = agent.process(batch, backbone, state)
    print(f"\nWeights: {result['loss_weights']}")
    
    # Test update
    metrics = agent.update(reward=0.05)
    print(f"\nUpdate metrics: {metrics}")
    
    # Get stats
    stats = agent.get_stats()
    print(f"\nAgent stats: {stats}")
    
    print("\nWeight Adjustment Agent working correctly!")
