from __future__ import annotations

import copy
import logging
from typing import Dict, Optional

from receipt_pipeline.config import Settings, get_settings
from receipt_pipeline.utils import LLMExtractionError

LOGGER = logging.getLogger(__name__)


class BaseLLMClient:
    model_name = "unknown"

    def complete(self, prompt: str) -> str:
        raise NotImplementedError


class LocalTransformersLLMClient(BaseLLMClient):
    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings = settings or get_settings()
        self.model_name = self.settings.llm_model
        self._tokenizer = None
        self._model = None
        self._torch = None
        self._resolved_device = None
        self._input_device = None

    def complete(self, prompt: str) -> str:
        self._load_model()
        assert self._tokenizer is not None
        assert self._model is not None
        assert self._torch is not None

        system_prompt = (
            "You extract structured receipt fields. "
            "Always answer with a single JSON object and no extra text."
        )
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ]

        try:
            rendered_prompt = self._tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        except AttributeError:
            rendered_prompt = self._fallback_prompt(system_prompt, prompt)

        inputs = self._tokenizer(rendered_prompt, return_tensors="pt")
        if self._input_device is not None:
            inputs = {key: value.to(self._input_device) for key, value in inputs.items()}

        with self._torch.no_grad():
            generation_config = copy.deepcopy(self._model.generation_config)
            generation_config.do_sample = False
            for attribute_name in ("temperature", "top_p", "top_k"):
                if hasattr(generation_config, attribute_name):
                    setattr(generation_config, attribute_name, None)
            generated = self._model.generate(
                **inputs,
                generation_config=generation_config,
                max_new_tokens=self.settings.max_new_tokens,
                pad_token_id=self._tokenizer.eos_token_id,
            )

        prompt_tokens = inputs["input_ids"].shape[1]
        output_tokens = generated[0][prompt_tokens:]
        response = self._tokenizer.decode(output_tokens, skip_special_tokens=True).strip()
        LOGGER.info("LLM generation completed")
        return response

    def _load_model(self) -> None:
        if self._model is not None and self._tokenizer is not None:
            return

        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise LLMExtractionError(
                "transformers and torch are required for live local LLM extraction."
            ) from exc

        self._torch = torch
        self._resolved_device = self._resolve_device(torch)
        dtype = self._resolve_dtype(torch, self._resolved_device)
        configured_device_map = self._resolve_device_map()
        token_kwargs = {}
        if self.settings.hf_token:
            token_kwargs["token"] = self.settings.hf_token

        LOGGER.info(
            "Loading local model %s on %s%s",
            self.model_name,
            self._resolved_device,
            " with device_map={0}".format(configured_device_map) if configured_device_map else "",
        )
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_name, **token_kwargs)
        model_kwargs: Dict[str, object] = {
            "dtype": dtype,
            "low_cpu_mem_usage": True,
            **token_kwargs,
        }
        quantization_config = self._build_quantization_config(dtype=dtype)
        if quantization_config is not None:
            model_kwargs["quantization_config"] = quantization_config
        if configured_device_map:
            model_kwargs["device_map"] = configured_device_map
        if self.settings.llm_attn_implementation:
            model_kwargs["attn_implementation"] = self.settings.llm_attn_implementation

        self._model = AutoModelForCausalLM.from_pretrained(self.model_name, **model_kwargs)
        if configured_device_map:
            self._input_device = self._resolve_input_device(
                hf_device_map=getattr(self._model, "hf_device_map", None),
                fallback_device=self._resolved_device,
            )
        else:
            self._input_device = self._resolved_device
        if configured_device_map is None and self._resolved_device is not None:
            self._model = self._model.to(self._resolved_device)
        self._model.eval()

    def _resolve_device(self, torch_module) -> Optional[str]:
        configured_device = (self.settings.device or "auto").lower()
        if configured_device == "auto":
            return "cuda" if torch_module.cuda.is_available() else "cpu"
        return configured_device

    def _resolve_device_map(self) -> Optional[str]:
        configured_device_map = self.settings.llm_device_map
        if configured_device_map:
            normalized = configured_device_map.strip().lower()
            if normalized in {"none", "off", "disabled"}:
                return None
            return configured_device_map

        if self._resolved_device and self._resolved_device.startswith("cuda"):
            return "auto"
        return None

    @staticmethod
    def _resolve_input_device(
        hf_device_map: Optional[Dict[str, object]],
        fallback_device: Optional[str],
    ) -> Optional[str]:
        if isinstance(hf_device_map, dict):
            for mapped_device in hf_device_map.values():
                if isinstance(mapped_device, str) and mapped_device not in {"cpu", "disk", "meta"}:
                    return mapped_device
        return fallback_device

    def _build_quantization_config(self, dtype):
        quantization_mode = self._normalize_quantization_mode(self.settings.llm_quantization)
        if quantization_mode is None:
            return None

        try:
            from transformers import BitsAndBytesConfig
        except ImportError as exc:
            raise LLMExtractionError(
                "bitsandbytes quantization requires a transformers install with BitsAndBytesConfig support."
            ) from exc

        if quantization_mode == "8bit":
            return BitsAndBytesConfig(load_in_8bit=True)
        if quantization_mode == "4bit":
            return BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=dtype,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
            )
        raise LLMExtractionError(
            "Unsupported quantization mode. Use one of: 4bit, 8bit."
        )

    @staticmethod
    def _normalize_quantization_mode(raw_mode: Optional[str]) -> Optional[str]:
        if raw_mode is None:
            return None
        normalized = raw_mode.strip().lower()
        if normalized in {"", "none", "off", "disabled"}:
            return None
        if normalized in {"4bit", "4-bit", "int4", "nf4"}:
            return "4bit"
        if normalized in {"8bit", "8-bit", "int8"}:
            return "8bit"
        return normalized

    @staticmethod
    def _resolve_dtype(torch_module, resolved_device: Optional[str]):
        if resolved_device and resolved_device.startswith("cuda"):
            if hasattr(torch_module.cuda, "is_bf16_supported") and torch_module.cuda.is_bf16_supported():
                return torch_module.bfloat16
            return torch_module.float16
        return torch_module.float32

    @staticmethod
    def _fallback_prompt(system_prompt: str, user_prompt: str) -> str:
        return "SYSTEM:\n{0}\n\nUSER:\n{1}\n\nASSISTANT:\n".format(
            system_prompt,
            user_prompt,
        )
