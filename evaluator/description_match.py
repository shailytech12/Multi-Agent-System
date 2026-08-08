from transformers import CLIPProcessor, CLIPModel
from PIL import Image
import torch

class DescriptionMatcher:
    def __init__(self):
        # Load the architecture and weights for the model
        self.model=CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
        # Load the processor (handles resizing images and converting text to numbers)
        self.processor=CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

    def score(self, image_path, prompt):
        # open the image file and ensure it is in standard RGB format
        image = Image.open(image_path).convert("RGB")

        # processor format both image and text into pytorch tensors
        inputs = self.processor(
            text=[prompt],
            images=image,
            return_tensors="pt", # "pt" means output pytorch vectors
            padding=True # standardizes input size
        )

        with torch.no_grad(): # tells pytorch we are not training just testing.(saves memory)
            outputs = self.model(**inputs) # we pass processed inputs into the model - model outputs embeddings

        image_embeds = outputs.image_embeds
        text_embeds = outputs.text_embeds

        # raw vectors have different lengths - so normalize - mathematical length = 1
        image_embeds = image_embeds/image_embeds.norm(dim=-1, keepdim=True)
        text_embeds = text_embeds/text_embeds.norm(dim=-1, keepdim=True)

        similarity = torch.matmul(image_embeds, text_embeds.T)

        logit_scale = 20.0
        expected_baseline = 0.28 # The midpoint where an image goes from "unrelated" to "matching"
        calibrated_score = 1.0 / (1.0 + torch.exp(torch.tensor(-logit_scale * (similarity - expected_baseline)))).item()
        
        return calibrated_score