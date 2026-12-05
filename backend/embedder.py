import os
from typing import List, Optional

import numpy as np
import torch
import open_clip
from PIL import Image, ImageOps


class Embedder:
    """OpenCLIP image/text encoder with CUDA FP16 and CPU fallback."""

    def __init__(
        self,
        model_name: str = "ViT-B-32",
        pretrained: str = "laion2b_s34b_b79k",
        device: Optional[str] = None,
        batch_size: int = 32,
    ):
        self.model_name = model_name
        self.pretrained = pretrained
        self.batch_size = batch_size

        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            model_name, pretrained=pretrained, device=self.device
        )
        self.tokenizer = open_clip.get_tokenizer(model_name)
        self.model.eval()
        self.dtype = torch.float16 if self.device == "cuda" else torch.float32
        if self.device == "cuda":
            self.model.half()

        self.embed_dim = self.model.text_projection.shape[1] if hasattr(self.model, "text_projection") else 512

    @torch.inference_mode()
    def encode_images(self, image_paths: List[str]) -> np.ndarray:
        all_embeddings = []
        for i in range(0, len(image_paths), self.batch_size):
            batch_paths = image_paths[i:i + self.batch_size]
            images = []
            for p in batch_paths:
                img = Image.open(p)
                img = ImageOps.exif_transpose(img)
                images.append(self.preprocess(img.convert("RGB")))
            if not images:
                continue
            batch_tensor = torch.stack(images).to(self.device)
            with torch.autocast("cuda", dtype=self.dtype) if self.device == "cuda" else torch.nullcontext():
                emb = self.model.encode_image(batch_tensor)
                emb = emb / emb.norm(dim=-1, keepdim=True)
            all_embeddings.append(emb.cpu().numpy().astype(np.float32))
            if self.device == "cuda":
                torch.cuda.empty_cache()
        if not all_embeddings:
            return np.zeros((0, self.embed_dim), dtype=np.float32)
        return np.vstack(all_embeddings)

    @torch.inference_mode()
    def encode_text(self, text: str) -> np.ndarray:
        tokens = self.tokenizer([text]).to(self.device)
        with torch.autocast("cuda", dtype=self.dtype) if self.device == "cuda" else torch.nullcontext():
            emb = self.model.encode_text(tokens)
            emb = emb / emb.norm(dim=-1, keepdim=True)
        return emb.cpu().numpy().astype(np.float32).flatten()
