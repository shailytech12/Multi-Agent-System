import os
from dotenv import load_dotenv
from huggingface_hub import InferenceClient

from agents.base_agent import BaseAgent
load_dotenv()


class Agent3(BaseAgent):
    def __init__(self):
        self.client = InferenceClient(api_key=os.getenv("HF_TOKEN"))

    def generate(self, prompt:str, feedback:str="", iteration:int=0) -> str:
        print(f"[Agent3] Iteration {iteration} generating for: '{prompt}'")
        full_prompt = prompt
        if feedback:
            full_prompt += f"\n\nFeedback:\n{feedback}"
        output_path = "images/generated_agent3.png"
        try:
            image = self.client.text_to_image(
                full_prompt, model="stabilityai/stable-diffusion-xl-base-1.0"
            )
            image.save(output_path)
            print(f"[Agent3] image saved to {output_path}")
            return output_path
        except Exception as e:
            raise RuntimeError(
                f"No image returned from Hugging Face Hub for Agent 3. Error: {e}"
            )