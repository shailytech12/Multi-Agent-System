from langgraph.graph import StateGraph, END

from workflow.state import WorkflowState

from agents.agent1 import Agent1
from agents.agent2 import Agent2
from agents.agent3 import Agent3

from evaluator.evaluate import evaluate_images
from evaluator.feedback import FeedbackGenerator
from evaluator.description_match import DescriptionMatcher
from evaluator.consensus import ConsensusValidator


MAX_ITERATIONS = 5

agents = [
    Agent1(),
    Agent2(),
    Agent3()
]

feedback_generator = FeedbackGenerator()

matcher = DescriptionMatcher()
validator = ConsensusValidator()

def generate_node(state: WorkflowState):
    images = []
    for agent in agents:
        image_path = agent.generate(
            prompt=state["prompt"],
            iteration=0
        )
        images.append(image_path)
    state["images"] = images
    state["iteration"] = 0
    return state

def evaluate_node(state: WorkflowState):
    results = evaluate_images(
        state["prompt"],
        state["images"],
        matcher,
        validator
    )
    failed_agents = []
    for agent_name, data in results.items():
        print(f"\n{agent_name}")
        print(
            f"Description: "
            f"{data['description_score']:.4f}"
        )
        print(
            f"Consensus: "
            f"{data['consensus_score']:.4f}"
        )
        print(
            f"Final: "
            f"{data['final_score']:.4f}"
        )
        print(
            f"Status: "
            f"{data['status']}"
        )

        if data["status"] == "FAIL":
            failed_agents.append(agent_name)
    state["results"] = results
    state["failed_agents"] = failed_agents
    return state

def feedback_node(state: WorkflowState):
    feedback_dict = {}
    for agent_name in state["failed_agents"]:
        agent_index = (int(agent_name.split("_")[1]) - 1)
        feedback = (
            feedback_generator.generate_feedback(
                state["prompt"],
                state["images"][agent_index]
            )
        )
        print(
            f"\nFeedback for "
            f"{agent_name}\n"
            f"{feedback}"
        )
        feedback_dict[agent_name] = feedback
    state["feedback"] = feedback_dict
    return state

def regenerate_node(state: WorkflowState):
    for agent_name in state["failed_agents"]:
        agent_index = (
            int(agent_name.split("_")[1]) - 1
        )
        state["images"][agent_index] = (
            agents[agent_index].generate(
                prompt=state["prompt"],
                feedback=state["feedback"][agent_name],
                iteration=state["iteration"] + 1
            )
        )
    state["iteration"] += 1
    return state

def should_continue(state: WorkflowState):
    if len(state["failed_agents"]) == 0:
        print("\nAll agents passed.")
        return "end"
    if state["iteration"] >= MAX_ITERATIONS:
        print("\nMaximum iterations reached.")
        return "end"
    return "continue"

builder = StateGraph(WorkflowState)

builder.add_node("generate", generate_node)
builder.add_node("evaluate", evaluate_node)
builder.add_node("feedback", feedback_node)
builder.add_node("regenerate", regenerate_node)

builder.set_entry_point("generate")
builder.add_edge("generate","evaluate")

builder.add_conditional_edges(
    "evaluate",
    should_continue,
    {
        "continue": "feedback",
        "end": END
    }
)

builder.add_edge("feedback", "regenerate")
builder.add_edge("regenerate", "evaluate")
graph = builder.compile()