# agents/base_agent.py - Base agent classes for SwinUNETR
"""
Base agent system for SwinUNETR with reinforcement learning.
Adapted from previous UNet agent system to work with SwinUNETR architecture.
"""

import torch
import torch.nn as nn
from abc import ABC, abstractmethod
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass, field
import numpy as np


@dataclass
class AgentConfig:
    """Configuration for agent behavior."""
    enabled: bool = True
    priority: int = 0
    warmup_epochs: int = 50
    update_frequency: int = 1
    params: Dict[str, Any] = field(default_factory=dict)
    
    def __post_init__(self):
        if self.params is None:
            self.params = {}


@dataclass
class TrainingState:
    """
    Shared training state across all agents.
    Contains current training status and performance metrics.
    """
    epoch: int = 0
    max_epochs: int = 300
    batch_idx: int = 0
    total_batches: int = 0
    current_loss: float = 0.0
    best_metric: float = 0.0
    
    # Segmentation metrics
    dice_scores: Dict[str, float] = field(default_factory=dict)
    class_dice_scores: Dict[int, float] = field(default_factory=dict)
    
    # Loss components
    loss_components: Dict[str, float] = field(default_factory=dict)
    
    # Small lesion tracking
    small_lesion_performance: Dict[str, float] = field(default_factory=dict)
    lesion_sizes: List[int] = field(default_factory=list)
    
    # Model gradients
    gradient_norm: float = 0.0
    
    def update_dice(self, dice_dict: Dict[str, float]):
        """Update dice scores."""
        self.dice_scores.update(dice_dict)
    
    def update_loss_components(self, components: Dict[str, float]):
        """Update loss components."""
        self.loss_components.update(components)
    
    def is_warmup_phase(self) -> bool:
        """Check if still in warmup phase."""
        return self.epoch < AgentConfig().warmup_epochs
    
    def get_progress(self) -> float:
        """Get training progress (0 to 1)."""
        return self.epoch / max(self.max_epochs, 1)


class BaseAgent(ABC):
    """
    Abstract base class for all agents in the system.
    Agents can modify training behavior, loss weights, or data selection.
    """
    
    def __init__(
        self, 
        agent_id: str, 
        config: AgentConfig, 
        device: str = 'cuda'
    ):
        """
        Initialize base agent.
        
        Args:
            agent_id: Unique identifier for this agent
            config: Agent configuration
            device: Device to run agent on
        """
        self.agent_id = agent_id
        self.config = config
        self.device = device
        self.enabled = config.enabled
        self.stats = {}
        self.action_history = []
        
    @abstractmethod
    def initialize(self, **kwargs):
        """
        Initialize agent-specific components.
        Called once before training starts.
        """
        pass
    
    @abstractmethod
    def process(
        self, 
        batch: Dict[str, torch.Tensor],
        backbone: nn.Module,
        state: TrainingState,
        **kwargs
    ) -> Dict[str, Any]:
        """
        Process current training step and return decisions.
        
        Args:
            batch: Current training batch
            backbone: SwinUNETR model
            state: Current training state
            **kwargs: Additional arguments
            
        Returns:
            Dictionary containing agent decisions/modifications
        """
        pass
    
    @abstractmethod
    def update(self, reward: float, **kwargs) -> Dict[str, float]:
        """
        Update agent based on reward signal.
        
        Args:
            reward: Reward signal from environment
            **kwargs: Additional update parameters
            
        Returns:
            Dictionary of update metrics
        """
        pass
    
    def should_act(self, state: TrainingState) -> bool:
        """
        Determine if agent should act in current step.
        
        Args:
            state: Current training state
            
        Returns:
            True if agent should act
        """
        if not self.enabled:
            return False
        
        # Don't act during warmup
        if state.epoch < self.config.warmup_epochs:
            return False
        
        # Act according to update frequency
        if state.batch_idx % self.config.update_frequency != 0:
            return False
        
        return True
    
    def get_stats(self) -> Dict[str, Any]:
        """
        Get agent statistics.
        
        Returns:
            Dictionary of agent statistics
        """
        base_stats = {
            'agent_id': self.agent_id,
            'enabled': self.enabled,
            'priority': self.config.priority,
            'num_actions': len(self.action_history),
        }
        base_stats.update(self.stats)
        return base_stats
    
    def reset_stats(self):
        """Reset agent statistics."""
        self.stats = {}
        self.action_history = []
    
    def log_action(self, action: Any, metadata: Optional[Dict] = None):
        """
        Log an action taken by the agent.
        
        Args:
            action: Action taken
            metadata: Additional metadata about the action
        """
        action_record = {
            'action': action,
            'timestamp': len(self.action_history),
            'metadata': metadata or {}
        }
        self.action_history.append(action_record)
    
    def get_action_summary(self) -> Dict[str, Any]:
        """Get summary of actions taken."""
        if not self.action_history:
            return {'total_actions': 0}
        
        return {
            'total_actions': len(self.action_history),
            'first_action': self.action_history[0],
            'last_action': self.action_history[-1],
        }


class DummyAgent(BaseAgent):
    """
    Dummy agent that doesn't modify anything.
    Useful for testing and as a template.
    """
    
    def initialize(self, **kwargs):
        """Initialize dummy agent."""
        print(f"[{self.agent_id}] Dummy agent initialized")
    
    def process(
        self,
        batch: Dict[str, torch.Tensor],
        backbone: nn.Module,
        state: TrainingState,
        **kwargs
    ) -> Dict[str, Any]:
        """Return empty decisions."""
        return {}
    
    def update(self, reward: float, **kwargs) -> Dict[str, float]:
        """No updates needed."""
        return {'dummy_reward': reward}


class AgentPriority:
    """Priority levels for agent execution order."""
    HIGHEST = 0
    HIGH = 1
    NORMAL = 2
    LOW = 3
    LOWEST = 4


if __name__ == "__main__":
    # Test base agent classes
    print("Testing base agent system...")
    
    config = AgentConfig(
        enabled=True,
        priority=AgentPriority.NORMAL,
        warmup_epochs=10,
    )
    
    state = TrainingState(
        epoch=5,
        max_epochs=100,
    )
    
    agent = DummyAgent("test_agent", config)
    agent.initialize()
    
    print(f"Should act at epoch {state.epoch}? {agent.should_act(state)}")
    
    state.epoch = 15
    print(f"Should act at epoch {state.epoch}? {agent.should_act(state)}")
    
    print(f"\nAgent stats: {agent.get_stats()}")
    print("\nBase agent system working correctly!")
