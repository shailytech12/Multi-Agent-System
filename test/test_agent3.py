from agents.agent3 import Agent3

agent = Agent3()

path = agent.generate(
    prompt="golden retriever playing in park",
    iteration=1
)

print(path)