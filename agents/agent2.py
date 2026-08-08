import os
from dotenv import load_dotenv
from PIL import Image
from huggingface_hub import InferenceClient

from agents.base_agent import BaseAgent
load_dotenv()


class Agent2(BaseAgent):
    def __init__(self):
        self.client = InferenceClient(token=os.getenv("HF_TOKEN"))

    def generate(self, prompt: str, feedback: str = "", iteration: int = 0) -> str:
        print(f"[Agent2] Iteration {iteration} generating for: '{prompt}'")
        full_prompt = prompt
        if feedback:
            full_prompt += f"\n\nFeedback:\n{feedback}"
        output_path = "images/generated_agent2.png"
        try:
            image = self.client.text_to_image(full_prompt, model="black-forest-labs/FLUX.1-schnell")
            image.save(output_path)
            print(f"[Agent2] image saved to {output_path}")
            return output_path

        except Exception as e:
            raise RuntimeError(f"No image returned from Hugging Face Hub. Error: {e}")