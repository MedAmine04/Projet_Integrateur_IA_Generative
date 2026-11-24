"""Serveur d'embeddings du serveur de calcul (Google Colab) : texte (BGE-M3) et images/texte (CLIP multilingue).

API protégée par une clé (en-tête x-api-key). Tous les vecteurs sont renvoyés normalisés (norme 1) :
la similarité cosinus est alors un simple produit scalaire.
"""
from __future__ import annotations

import base64
import hmac
import io
import json
from pathlib import Path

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


BGE_FILES = ["config.json", "pytorch_model.bin", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
             "sentencepiece.bpe.model"]


def ensure_model(model_id: str = TEXT_MODEL, download=None) -> str:
    """Télécharge uniquement les fichiers nécessaires et RE-TÉLÉCHARGE ceux qui sont vides ou corrompus
    (un téléchargement interrompu laisse parfois un fichier tronqué dans le cache, ex. tokenizer.json illisible)."""
    if download is None:
        from huggingface_hub import snapshot_download as download
    path = Path(download(model_id, allow_patterns=BGE_FILES))

    def broken() -> list[str]:
        bad = []
        for name in BGE_FILES:
            f = path / name
            if not f.is_file() or f.stat().st_size == 0:
                bad.append(name)
            elif name == "pytorch_model.bin" and f.stat().st_size < 2_000_000_000:     # poids ≈ 2,27 Go : plus petit = tronqué
                bad.append(name)
            elif name.endswith(".json"):
                try:
                    json.loads(f.read_text(encoding="utf-8"))
                except ValueError:
                    bad.append(name)
        return bad

    bad = broken()
    if bad:
        print("Fichiers incomplets, nouveau téléchargement :", bad)
        for name in bad:
            f = path / name
            print("  ", name, "existe" if f.exists() else "absent", f.stat().st_size if f.exists() else "")
        for name in bad:
            (path / name).unlink(missing_ok=True)
        path = Path(download(model_id, allow_patterns=bad, force_download=True))
        bad = broken()
        if bad:
            info = {n: ((path / n).stat().st_size if (path / n).exists() else None) for n in bad}
            raise RuntimeError(f"Fichiers du modèle toujours invalides (taille en octets) : {info}")
    return str(path)


class BgeM3:
    """BGE-M3 (dense, 1024 dimensions) chargé directement avec `transformers` : vecteur du jeton [CLS], normalisé."""
    name, dim = TEXT_MODEL, 1024

    def __init__(self, device: str, model_id: str = TEXT_MODEL, local_dir: str | None = None):
        import torch
        from transformers import AutoModel, AutoTokenizer
        self.torch, self.device = torch, device
        path = local_dir or ensure_model(model_id)
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(path)
        except Exception:      # repli : BGE-M3 est un XLM-RoBERTa
            from transformers import XLMRobertaTokenizerFast
            self.tokenizer = XLMRobertaTokenizerFast.from_pretrained(path)
        self.model = AutoModel.from_pretrained(path, use_safetensors=False)
        if device == "cuda":
            self.model = self.model.half()
        self.model = self.model.to(device).eval()

    def encode(self, texts: list[str], batch_size: int = 16) -> list[list[float]]:
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))     # textes de longueur voisine par lot : moins de bourrage
        out: list = [None] * len(texts)
        with self.torch.no_grad():
            for i in range(0, len(order), batch_size):
                idx = order[i:i + batch_size]
                batch = self.tokenizer([texts[j] for j in idx], padding=True, truncation=True, max_length=1024,
                                       return_tensors="pt").to(self.device)
                cls = self.model(**batch).last_hidden_state[:, 0].float()
                vecs = self.torch.nn.functional.normalize(cls, dim=-1).cpu().tolist()
                for j, v in zip(idx, vecs):
                    out[j] = v
        return out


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
