# agents/agent_manager.py - Agent coordination and management
"""
Agent Manager: Coordinates multiple agents and manages their execution.
"""

import torch
import torch.nn as nn
from typing import Dict, List, Any, Optional
from collections import OrderedDict

from .base_agent import BaseAgent, AgentConfig, TrainingState, AgentPriority
from .weight_adjustment_agent import WeightAdjustmentAgent
from .small_lesion_agent import SmallLesionAgent


class AgentManager:
    """
    Manages multiple agents and coordinates their actions.
    """
    
    def __init__(
        self,
        agents: Optional[List[BaseAgent]] = None,
        device: str = 'cuda'
    ):
        """
        Initialize agent manager.
        
        Args:
            agents: List of agents to manage
            device: Device to run agents on
        """
        self.device = device
        self.agents: OrderedDict[str, BaseAgent] = OrderedDict()
        
        if agents:
            for agent in agents:
                self.add_agent(agent)
    
    def add_agent(self, agent: BaseAgent):
        """
        Add an agent to the manager.
        
        Args:
            agent: Agent to add
        """
        self.agents[agent.agent_id] = agent
        print(f"Added agent: {agent.agent_id} (priority: {agent.config.priority})")
    
    def remove_agent(self, agent_id: str) -> bool:
        """
        Remove an agent from the manager.
        
        Args:
            agent_id: ID of agent to remove
            
        Returns:
            True if agent was removed
        """
        if agent_id in self.agents:
            del self.agents[agent_id]
            print(f"Removed agent: {agent_id}")
            return True
        return False
    
    def get_agent(self, agent_id: str) -> Optional[BaseAgent]:
        """Get agent by ID."""
        return self.agents.get(agent_id)
    
    def _sort_agents_by_priority(self) -> List[BaseAgent]:
        """Sort agents by priority (lower number = higher priority)."""
        return sorted(
            self.agents.values(),
            key=lambda agent: agent.config.priority
        )
    
    def initialize_all(self, **kwargs):
        """Initialize all agents."""
        print("\nInitializing agents...")
        for agent in self.agents.values():
            if agent.enabled:
                agent.initialize(**kwargs)
        print("All agents initialized.\n")
    
    def process_batch(
        self,
        batch: Dict[str, torch.Tensor],
        backbone: nn.Module,
        state: TrainingState,
        **kwargs
    ) -> Dict[str, Any]:
        """
        Process batch through all agents in priority order.
        
        Args:
            batch: Current training batch
            backbone: SwinUNETR model
            state: Training state
            **kwargs: Additional arguments
            
        Returns:
            Aggregated decisions from all agents
        """
        decisions = {}
        
        # Sort agents by priority
        sorted_agents = self._sort_agents_by_priority()
        
        # Process through each agent
        for agent in sorted_agents:
            if agent.enabled and agent.should_act(state):
                agent_decisions = agent.process(
                    batch=batch,
                    backbone=backbone,
                    state=state,
                    previous_decisions=decisions,
                    **kwargs
                )
                
                # Merge decisions (later agents can override)
                decisions.update(agent_decisions)
        
        return decisions
    
    def update_all(self, reward: float, **kwargs) -> Dict[str, Dict[str, float]]:
        """
        Update all agents with reward signal.
        
        Args:
            reward: Reward signal
            **kwargs: Additional update parameters
            
        Returns:
            Dictionary mapping agent_id to update metrics
        """
        all_metrics = {}
        
        for agent_id, agent in self.agents.items():
            if agent.enabled:
                metrics = agent.update(reward=reward, **kwargs)
                all_metrics[agent_id] = metrics
        
        return all_metrics
    
    def get_all_stats(self) -> Dict[str, Dict[str, Any]]:
        """Get statistics from all agents."""
        all_stats = {}
        
        for agent_id, agent in self.agents.items():
            all_stats[agent_id] = agent.get_stats()
        
        return all_stats
    
    def reset_all_stats(self):
        """Reset statistics for all agents."""
        for agent in self.agents.values():
            agent.reset_stats()
    
    def save_all_states(self, directory: str):
        """Save state of all agents."""
        import os
        os.makedirs(directory, exist_ok=True)
        
        for agent_id, agent in self.agents.items():
            if hasattr(agent, 'save_state'):
                path = os.path.join(directory, f"{agent_id}_state.pt")
                agent.save_state(path)
    
    def load_all_states(self, directory: str):
        """Load state of all agents."""
        import os
        
        for agent_id, agent in self.agents.items():
            if hasattr(agent, 'load_state'):
                path = os.path.join(directory, f"{agent_id}_state.pt")
                if os.path.exists(path):
                    agent.load_state(path)
    
    def __len__(self) -> int:
        """Return number of agents."""
        return len(self.agents)
    
    def __repr__(self) -> str:
        """String representation."""
        agent_list = [f"{aid} (priority={agent.config.priority})" 
                      for aid, agent in self.agents.items()]
        return f"AgentManager({len(self)} agents: {', '.join(agent_list)})"


def create_agent_system(
    mode: str = "all",
    num_classes: int = 4,
    device: str = 'cuda',
    agent_configs: Optional[Dict[str, AgentConfig]] = None,
    **kwargs
) -> AgentManager:
    """
    Factory function to create agent system with specified configuration.
    
    Args:
        mode: Which agents to enable ("all", "weight_only", "lesion_only", "none")
        num_classes: Number of segmentation classes
        device: Device to run on
        agent_configs: Custom configurations for agents
        **kwargs: Additional arguments for agent initialization
        
    Returns:
        Configured AgentManager
    """
    manager = AgentManager(device=device)
    
    if agent_configs is None:
        agent_configs = {}
    
    # Default configurations
    default_weight_config = AgentConfig(
        enabled=(mode in ["all", "weight_only"]),
        priority=AgentPriority.HIGH,
        warmup_epochs=kwargs.get('warmup_epochs', 50),
    )
    
    default_lesion_config = AgentConfig(
        enabled=(mode in ["all", "lesion_only"]),
        priority=AgentPriority.NORMAL,
        warmup_epochs=kwargs.get('warmup_epochs', 50),
    )
    
    # Create agents
    if mode != "none":
        # Weight adjustment agent
        weight_config = agent_configs.get('weight_agent', default_weight_config)
        if weight_config.enabled:
            weight_agent = WeightAdjustmentAgent(
                config=weight_config,
                num_classes=num_classes,
                lr=kwargs.get('weight_lr', 1e-3),
                device=device,
            )
            manager.add_agent(weight_agent)
        
        # Small lesion agent
        lesion_config = agent_configs.get('lesion_agent', default_lesion_config)
        if lesion_config.enabled:
            lesion_agent = SmallLesionAgent(
                config=lesion_config,
                small_threshold=kwargs.get('small_threshold', 100),
                boost_factor=kwargs.get('boost_factor', 2.0),
                device=device,
            )
            manager.add_agent(lesion_agent)
    
    return manager


def validate_mode(mode: str) -> bool:
    """Validate agent mode."""
    valid_modes = ["all", "weight_only", "lesion_only", "none"]
    return mode in valid_modes


def get_available_modes() -> List[str]:
    """Get list of available agent modes."""
    return ["all", "weight_only", "lesion_only", "none"]


def print_agent_info(manager: AgentManager):
    """Print information about agents in manager."""
    print("\n" + "="*60)
    print("AGENT SYSTEM CONFIGURATION")
    print("="*60)
    print(f"Total agents: {len(manager)}")
    print()
    
    for agent_id, agent in manager.agents.items():
        print(f"Agent: {agent_id}")
        print(f"  Enabled: {agent.enabled}")
        print(f"  Priority: {agent.config.priority}")
        print(f"  Warmup epochs: {agent.config.warmup_epochs}")
        print()
    
    print("="*60 + "\n")


if __name__ == "__main__":
    # Test agent manager
    print("Testing Agent Manager...")
    
    # Test different modes
    for mode in get_available_modes():
        print(f"\n{'='*60}")
        print(f"Testing mode: {mode}")
        print('='*60)
        
        manager = create_agent_system(
            mode=mode,
            num_classes=4,
            device='cpu',
            warmup_epochs=10,
        )
        
        print_agent_info(manager)
        
        # Initialize agents
        manager.initialize_all()
        
        # Test processing
        batch = {
            'image': torch.randn(2, 4, 64, 64, 64),
            'label': torch.randint(0, 4, (2, 4, 64, 64, 64)).float(),
        }
        
        state = TrainingState(epoch=15, max_epochs=100)
        state.class_dice_scores = {0: 0.8, 1: 0.7, 2: 0.6, 3: 0.5}
        
        backbone = nn.Identity()
        
        decisions = manager.process_batch(batch, backbone, state)
        print(f"Decisions: {list(decisions.keys())}")
        
        # Test update
        all_metrics = manager.update_all(reward=0.05)
        print(f"Update metrics from {len(all_metrics)} agents")
        
        # Get stats
        stats = manager.get_all_stats()
        print(f"Stats from {len(stats)} agents")
    
    print("\nAgent Manager working correctly!")
