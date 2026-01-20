# agents/__init__.py - Agent system package
"""
Agent system for SwinUNETR training with reinforcement learning.
"""

from .base_agent import (
    BaseAgent,
    AgentConfig,
    TrainingState,
    AgentPriority,
    DummyAgent,
)

from .weight_adjustment_agent import WeightAdjustmentAgent
from .small_lesion_agent import SmallLesionAgent

from .agent_manager import (
    AgentManager,
    create_agent_system,
    validate_mode,
    get_available_modes,
    print_agent_info,
)

__all__ = [
    # Base classes
    'BaseAgent',
    'AgentConfig',
    'TrainingState',
    'AgentPriority',
    'DummyAgent',
    
    # Specific agents
    'WeightAdjustmentAgent',
    'SmallLesionAgent',
    
    # Manager
    'AgentManager',
    'create_agent_system',
    'validate_mode',
    'get_available_modes',
    'print_agent_info',
]

__version__ = '1.0.0'
