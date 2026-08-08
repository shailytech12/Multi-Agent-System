from groq import Groq
from dotenv import load_dotenv
from PIL import Image
import io
import os
import base64
load_dotenv()


class FeedbackGenerator:
    def __init__(self):
        self.client = Groq(api_key=os.getenv("GROQ_API_KEY"))

    def _encode_image(self, image_path):
        image = Image.open(image_path)
        image = image.convert("RGB")
        image.thumbnail((512, 512))
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=70)
        return base64.b64encode(buffer.getvalue()).decode("utf-8")

    def generate_feedback(self, prompt, image_path):
        base64_image = self._encode_image(image_path)
        response = self.client.chat.completions.create(
            model="meta-llama/llama-4-scout-17b-16e-instruct",
            temperature=0.2,
            messages=[{
                    "role": "system",
                    "content": """
                    You are an image evaluation agent.

                    Your task is to compare:

                    1. The original prompt
                    2. The generated image

                    Identify:

                    - Missing objects
                    - Missing attributes
                    - Missing actions
                    - Missing scenery
                    - Incorrect details

                    Return concise feedback that can help
                    an image generation model improve the image.

                    Do not describe what is already correct.
                    Focus only on improvements.
                    """
                },
                {
                    "role": "user",
                    "content": [{
                            "type": "text",
                            "text":
                            f"""
                            Original Prompt:

                            {prompt}

                            Analyze the image and provide feedback.
                            """
                        },
                        {
                            "type": "image_url",
                            "image_url": {"url":f"data:image/png;base64,{base64_image}"}
                        }
                    ]
                }
            ]
        )

        return response.choices[0].message.content