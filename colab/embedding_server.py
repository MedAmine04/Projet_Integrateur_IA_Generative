"""Serveur d'embeddings du serveur de calcul (Google Colab) : texte (BGE-M3) et images/texte (CLIP multilingue).

API protégée par une clé (en-tête x-api-key). Tous les vecteurs sont renvoyés normalisés (norme 1) :
la similarité cosinus est alors un simple produit scalaire.
"""
from __future__ import annotations

import base64
import hmac
import io

from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

TEXT_MODEL = "BAAI/bge-m3"
CLIP_MODEL = "xlm-roberta-base-ViT-B-32"      # CLIP multilingue (texte en français accepté)
CLIP_PRETRAINED = "laion5b_s13b_b90k"
MAX_TEXTS = 128
MAX_CHARS = 8000
MAX_IMAGE_B64 = 12_000_000


class TextIn(BaseModel):
    texts: list[str] = Field(min_length=1, max_length=MAX_TEXTS)


class ImageIn(BaseModel):
    image_b64: str = Field(max_length=MAX_IMAGE_B64)


class BgeM3:
    """BGE-M3 (dense, 1024 dimensions) via sentence-transformers."""
    name, dim = TEXT_MODEL, 1024

    def __init__(self, device: str):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(TEXT_MODEL, device=device)
        self.model.max_seq_length = 1024
        if device == "cuda":
            self.model.half()

    def encode(self, texts: list[str]) -> list[list[float]]:
        return self.model.encode(texts, batch_size=16, normalize_embeddings=True, convert_to_numpy=True).tolist()


class Clip:
    """CLIP multilingue (open_clip) : texte et image dans le même espace de 512 dimensions."""
    name, pretrained, dim = CLIP_MODEL, CLIP_PRETRAINED, 512

    def __init__(self, device: str):
        import open_clip
        import torch
        self.torch, self.device = torch, device
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(CLIP_MODEL, pretrained=CLIP_PRETRAINED, device=device)
        self.tokenizer = open_clip.get_tokenizer(CLIP_MODEL)
        self.model.eval()

    def encode_texts(self, texts: list[str]) -> list[list[float]]:
        with self.torch.no_grad():
            v = self.model.encode_text(self.tokenizer(texts).to(self.device)).float()
            return (v / v.norm(dim=-1, keepdim=True)).cpu().tolist()

    def encode_image(self, image) -> list[float]:
        with self.torch.no_grad():
            v = self.model.encode_image(self.preprocess(image).unsqueeze(0).to(self.device)).float()
            return (v / v.norm(dim=-1, keepdim=True))[0].cpu().tolist()


def create_app(bge, clip, api_key: str, device: str = "cpu") -> FastAPI:
    """bge : objet avec encode(texts) ; clip : encode_texts(texts) et encode_image(PIL.Image)."""
    if len(api_key) < 16:
        raise ValueError("Clé d'API trop courte.")
    app = FastAPI(title="MaintiDoc — serveur de calcul", docs_url=None, redoc_url=None, openapi_url=None)

    def auth(x_api_key: str = Header(default="")) -> None:
        if not hmac.compare_digest(x_api_key.encode(), api_key.encode()):
            raise HTTPException(401, "Clé d'API invalide.")

    def checked(texts: list[str]) -> list[str]:
        return [t[:MAX_CHARS] if t.strip() else "." for t in texts]

    @app.get("/health", dependencies=[Depends(auth)])
    def health() -> dict:
        return {"status": "ok", "device": device, "text_model": bge.name, "text_dim": bge.dim,
                "clip_model": clip.name, "clip_pretrained": clip.pretrained, "clip_dim": clip.dim}

    @app.post("/embed/text", dependencies=[Depends(auth)])
    def embed_text(body: TextIn) -> dict:
        return {"vectors": bge.encode(checked(body.texts))}

    @app.post("/embed/clip/text", dependencies=[Depends(auth)])
    def embed_clip_text(body: TextIn) -> dict:
        return {"vectors": clip.encode_texts(checked(body.texts))}

    @app.post("/embed/clip/image", dependencies=[Depends(auth)])
    def embed_clip_image(body: ImageIn) -> dict:
        from PIL import Image
        try:
            image = Image.open(io.BytesIO(base64.b64decode(body.image_b64))).convert("RGB")
        except Exception:
            raise HTTPException(422, "Image invalide.") from None
        return {"vector": clip.encode_image(image)}

    return app
