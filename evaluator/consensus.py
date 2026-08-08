from transformers import CLIPModel, CLIPProcessor
from PIL import Image
import torch

class ConsensusValidator:
    def __init__(self):
        self.model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
        self.processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    
    def get_embedding(self, image_path):
        image = Image.open(image_path).convert("RGB")
        inputs = self.processor(images=image, return_tensors="pt")
        with torch.no_grad():
            outputs = self.model.vision_model(pixel_values=inputs["pixel_values"])
            embedding = outputs.pooler_output
        embedding = embedding/embedding.norm(dim=-1,keepdim=True)
        return embedding
    
    def similarity(self, image1, image2):
        emb1 = self.get_embedding(image1)
        emb2 = self.get_embedding(image2)
        score = torch.matmul(emb1, emb2.T)
        return score.item()
    
    def consensus_score(self, image_paths):
        sim12 = self.similarity(image_paths[0], image_paths[1])
        sim23 = self.similarity(image_paths[1], image_paths[2])
        sim13 = self.similarity(image_paths[0], image_paths[2])
        image1_score = (sim12+sim13)/2
        image2_score = (sim12+sim23)/2
        image3_score = (sim13+sim23)/2
        return {
            "image1": image1_score,
            "image2": image2_score,
            "image3": image3_score,
            "pairwise": {
                "sim12": sim12,
                "sim13": sim13,
                "sim23": sim23
            }
        }