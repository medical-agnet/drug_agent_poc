"""Workflow package for descriptor generation and elimination."""

from .state import DescriptorWorkflowState

__all__ = ["DescriptorAgentConfig", "DescriptorWorkflowState", "run_agent"]


def __getattr__(name: str):
    if name in {"DescriptorAgentConfig", "run_agent"}:
        from .agent import DescriptorAgentConfig, run_agent

        return {
            "DescriptorAgentConfig": DescriptorAgentConfig,
            "run_agent": run_agent,
        }[name]
    raise AttributeError(name)

