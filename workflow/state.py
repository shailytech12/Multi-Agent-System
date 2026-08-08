from typing import TypedDict

class WorkflowState(TypedDict):
    prompt: str
    images: list
    results: dict
    failed_agents: list
    feedback: dict
    iteration: int