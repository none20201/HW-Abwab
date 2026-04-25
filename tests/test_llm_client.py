from receipt_pipeline.config import Settings
from receipt_pipeline.llm_client import LocalTransformersLLMClient


def test_llm_client_defaults_to_auto_device_map_for_cuda() -> None:
    client = LocalTransformersLLMClient(
        settings=Settings(
            llm_model="Qwen/Qwen2.5-3B-Instruct",
            device="auto",
            llm_device_map=None,
        )
    )
    client._resolved_device = "cuda"

    assert client._resolve_device_map() == "auto"


def test_llm_client_allows_disabling_device_map() -> None:
    client = LocalTransformersLLMClient(
        settings=Settings(
            llm_model="Qwen/Qwen2.5-3B-Instruct",
            device="auto",
            llm_device_map="none",
        )
    )
    client._resolved_device = "cuda"

    assert client._resolve_device_map() is None


def test_llm_client_resolves_input_device_from_hf_device_map() -> None:
    assert (
        LocalTransformersLLMClient._resolve_input_device(
            hf_device_map={"model.embed_tokens": "cuda:2", "lm_head": "cuda:3"},
            fallback_device="cuda:0",
        )
        == "cuda:2"
    )

    assert (
        LocalTransformersLLMClient._resolve_input_device(
            hf_device_map={"model.embed_tokens": "cpu", "lm_head": "disk"},
            fallback_device="cpu",
        )
        == "cpu"
    )


def test_llm_client_normalizes_quantization_modes() -> None:
    assert LocalTransformersLLMClient._normalize_quantization_mode("4-bit") == "4bit"
    assert LocalTransformersLLMClient._normalize_quantization_mode("int8") == "8bit"
    assert LocalTransformersLLMClient._normalize_quantization_mode("none") is None
