"""CLIP wrapper: turns images and text into unit vectors in a shared space."""
import numpy as np
import torch
from transformers import CLIPModel, CLIPProcessor


class ClipEmbedder:
    def __init__(self, name="openai/clip-vit-base-patch32"):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = CLIPModel.from_pretrained(name).to(self.device).eval()
        self.processor = CLIPProcessor.from_pretrained(name)

    @staticmethod
    def _normalize(x):
        return (x / x.norm(dim=-1, keepdim=True)).cpu().numpy().astype(np.float32)

    @torch.no_grad()
    def images(self, pil_images):
        inputs = self.processor(images=pil_images, return_tensors="pt").to(self.device)
        pooled = self.model.vision_model(pixel_values=inputs["pixel_values"]).pooler_output
        return self._normalize(self.model.visual_projection(pooled))

    @torch.no_grad()
    def text(self, query):
        inputs = self.processor(text=[query], return_tensors="pt",
                                padding=True, truncation=True).to(self.device)
        pooled = self.model.text_model(**inputs).pooler_output
        return self._normalize(self.model.text_projection(pooled))[0]
