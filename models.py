
"""
models.py

Minimal model helpers:
- Text LLM (Hugging Face Transformers)
- Image captioning model (Transformers pipeline "image-to-text")

These are optional — the app can run with "LLM OFF" (retrieval-only).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Dict, Any, List

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline


@dataclass
class HFTextLLM:
    model_name: str
    tokenizer: Any
    model: Any

    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 256,
        temperature: float = 0.2,
        top_p: float = 0.95,
        repetition_penalty: float = 1.05,
    ) -> str:
        inputs = self.tokenizer(prompt, return_tensors="pt")
        inputs = {k: v.to(self.model.device) for k, v in inputs.items()}

        do_sample = float(temperature) > 1e-6
        with torch.no_grad():
            out = self.model.generate(
                **inputs,
                max_new_tokens=int(max_new_tokens),
                do_sample=do_sample,
                temperature=float(temperature) if do_sample else 1.0,
                top_p=float(top_p) if do_sample else 1.0,
                repetition_penalty=float(repetition_penalty),
            )
        return self.tokenizer.decode(out[0], skip_special_tokens=True)


def load_hf_text_llm(
    model_name: str,
    hf_token: Optional[str] = None,
    trust_remote_code: bool = False,
) -> HFTextLLM:
    """
    Load a text-only HF LLM.
    - Runs on GPU if available, else CPU.
    - No bitsandbytes required.
    """
    kwargs: Dict[str, Any] = {}
    if hf_token:
        kwargs["token"] = hf_token

    tok = AutoTokenizer.from_pretrained(model_name, use_fast=True, trust_remote_code=trust_remote_code, **kwargs)

    model_kwargs: Dict[str, Any] = {}
    if torch.cuda.is_available():
        model_kwargs.update({"device_map": "auto", "torch_dtype": torch.float16})
    else:
        # CPU
        model_kwargs.update({"device_map": None})
    mdl = AutoModelForCausalLM.from_pretrained(model_name, trust_remote_code=trust_remote_code, **model_kwargs, **kwargs)

    # If CPU and device_map None, ensure model on CPU
    if not torch.cuda.is_available():
        mdl = mdl.to("cpu")

    return HFTextLLM(model_name=model_name, tokenizer=tok, model=mdl)


@dataclass
class ImageCaptioner:
    model_name: str
    pipe: Any

    def caption(self, image, max_new_tokens: int = 50) -> str:
        """
        Returns a single caption string.
        """
        try:
            out = self.pipe(image, max_new_tokens=int(max_new_tokens))
            # out can be list of dicts: [{"generated_text": "..."}]
            if isinstance(out, list) and out:
                if isinstance(out[0], dict):
                    return str(out[0].get("generated_text", "")).strip()
                return str(out[0]).strip()
            return str(out).strip()
        except Exception as e:
            return f"(captioning failed: {e})"


def load_image_captioner(model_name: str) -> ImageCaptioner:
    """
    Load an image captioning model.

    Default recommendation:
      - Salesforce/blip-image-captioning-base (smallish, CPU-friendly)
    """
    device = 0 if torch.cuda.is_available() else -1
    cap_pipe = pipeline("image-to-text", model=model_name, device=device)
    return ImageCaptioner(model_name=model_name, pipe=cap_pipe)
