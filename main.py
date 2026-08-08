from graph.image_generation_graph import graph


initial_state = {
    "prompt":
    "A close-up shot of a single glossy white ceramic coffee mug sitting on a black metal desk. "
    "Inside the mug, the coffee surface shows a perfectly clear reflection of an open window. "
    "To the exact left of the mug sits a single mint-green pencil with a pink eraser.",

    "images": [],
    "results": {},
    "failed_agents": [],
    "feedback": {},
    "iteration": 0
}


graph.invoke(initial_state)
