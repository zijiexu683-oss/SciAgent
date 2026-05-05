"""
SciAgent Configuration
"""
import os
from dataclasses import dataclass, field
from enum import Enum


class Mode(Enum):
    LOCAL = "local"       # Rule-based, no API key required
    AGENT = "agent"       # Full Claude API integration


@dataclass
class Config:
    mode: Mode = Mode.LOCAL
    model: str = "claude-sonnet-4-6"
    max_tokens: int = 4096
    api_key: str = field(default_factory=lambda: os.getenv("ANTHROPIC_API_KEY", ""))

    # Solver defaults
    max_grid_points: int = 500
    default_duration: float = 0.05     # seconds
    default_courant_safety: float = 0.5

    # Output
    output_dir: str = "output"
    save_figures: bool = True
    figure_dpi: int = 150

    @property
    def is_agent_mode(self) -> bool:
        return self.mode == Mode.AGENT and bool(self.api_key)


# Global config instance
config = Config()
