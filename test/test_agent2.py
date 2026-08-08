from agents.agent2 import Agent2

agent = Agent2()

path = agent.generate(
    prompt="golden retriever playing in park",
    iteration=1
)

print(path)