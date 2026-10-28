"""Clients du serveur de calcul : embeddings (BGE-M3 et CLIP) et analyse d'images (modèle vision-langage via Ollama)."""
from __future__ import annotations

import base64
import io
import time
from pathlib import Path

import requests
from PIL import Image

from .config import Settings
from .imaging import to_rgb

TEXT_DIM, CLIP_DIM = 1024, 512
VLM_PROMPT = (
    "Tu décris une image extraite d'une documentation technique de maintenance (véhicule ou machine). "
    "Décris en français, de façon factuelle et précise : le type d'image (schéma, photo, tableau de bord, pictogramme, "
    "vue éclatée…), les éléments visibles, les textes lisibles recopiés tels quels, les couleurs des voyants ou repères, "
    "les flèches et numéros de repère. N'invente rien : si un détail est illisible, ne le mentionne pas. 5 phrases maximum."
)


class ServiceUnavailable(ConnectionError):
    """Le serveur de calcul est injoignable ou refuse la connexion (message sans détail technique sensible)."""


def _jpeg_b64(path: str | Path, side: int, quality: int = 90) -> str:
    with Image.open(path) as im:
        im = to_rgb(im)
        im.thumbnail((side, side))
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode()


class ComputeClient:
    """Embeddings : BGE-M3 (texte) et CLIP (texte → image, image → image)."""

    def __init__(self, settings: Settings | None = None, timeout: int = 120):
        self.s = settings or Settings.load()
        self.timeout = timeout
        self.http = requests.Session()
        self.http.headers["x-api-key"] = self.s.embed_key

    def _call(self, method: str, path: str, **kw) -> dict:
        if not self.s.embed_url:
            raise ServiceUnavailable("Serveur de calcul non configuré (EMBED_BASE_URL manquant dans .env).")
        for attempt in range(4):   # un tunnel tout neuf peut mettre quelques secondes à répondre
            try:
                r = self.http.request(method, self.s.embed_url + path, timeout=self.timeout, **kw)
                break
            except requests.ConnectionError as exc:
                if attempt == 3:
                    raise ServiceUnavailable("Serveur de calcul injoignable : est-il démarré et le fichier .env à jour ?") from exc
                time.sleep(4)
            except requests.RequestException as exc:
                raise ServiceUnavailable("Erreur de communication avec le serveur de calcul.") from exc
        if r.status_code == 401:
            raise ServiceUnavailable("Clé d'accès au serveur de calcul invalide (EMBED_API_KEY).")
        if r.status_code >= 400:
            raise ServiceUnavailable(f"Le serveur de calcul a refusé la requête ({r.status_code}).")
        return r.json()

    def health(self) -> dict:
        info = self._call("GET", "/health")
        if info.get("text_dim") != TEXT_DIM or info.get("clip_dim") != CLIP_DIM:
            raise ServiceUnavailable("Modèles du serveur incompatibles avec l'index (dimensions différentes).")
        return info

    def is_up(self) -> bool:
        try:
            self.health()
            return True
        except Exception:
            return False

    def embed_texts(self, texts: list[str], batch: int = 32) -> list[list[float]]:
        out: list[list[float]] = []
        for i in range(0, len(texts), batch):
            out += self._call("POST", "/embed/text", json={"texts": texts[i:i + batch]})["vectors"]
        return out

    def clip_texts(self, texts: list[str]) -> list[list[float]]:
        return self._call("POST", "/embed/clip/text", json={"texts": texts})["vectors"]

    def clip_image(self, path: str | Path) -> list[float]:
        return self._call("POST", "/embed/clip/image", json={"image_b64": _jpeg_b64(path, 768)})["vector"]


class VisionClient:
    """Description d'images et génération de texte via Ollama (serveur de calcul)."""

    def __init__(self, settings: Settings | None = None, timeout: int = 300):
        self.s = settings or Settings.load()
        self.timeout = timeout

    def is_up(self) -> bool:
        try:
            r = requests.get(f"{self.s.ollama_url}/api/tags", timeout=15)
            names = {m["name"] for m in r.json().get("models", [])}
            return self.s.llm_model in names and self.s.vlm_model in names
        except Exception:
            return False

    def describe_image(self, path: str | Path, hint: str = "") -> str:
        prompt = VLM_PROMPT + (f"\nIndice (légende trouvée dans le document, à vérifier sur l'image) : {hint}" if hint else "")
        try:
            r = requests.post(f"{self.s.ollama_url}/api/generate", timeout=self.timeout, json={
                "model": self.s.vlm_model, "prompt": prompt, "stream": False, "images": [_jpeg_b64(path, 1024, 88)],
                "options": {"temperature": 0}})
            r.raise_for_status()
        except requests.RequestException as exc:
            raise ServiceUnavailable("Analyse d'image indisponible (serveur de calcul).") from exc
        return r.json()["response"].strip()
