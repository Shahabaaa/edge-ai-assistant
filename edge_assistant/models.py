from __future__ import annotations

from dataclasses import dataclass

from edge_assistant.config import AssistantConfig


@dataclass(frozen=True)
class GenerationRequest:
    user_text: str
    memory_context: str


class ModelBackend:
    name = "base"

    def generate(self, request: GenerationRequest) -> str:
        raise NotImplementedError


class RuleBasedEdgeBackend(ModelBackend):
    name = "local-rule-based"

    def generate(self, request: GenerationRequest) -> str:
        text = request.user_text.strip()
        lowered = text.lower()
        if "summary" in lowered or "summarize" in lowered:
            return self._summarize(request.memory_context)
        if "remember" in lowered:
            return "Got it. I saved that in local memory."
        if "help" in lowered:
            return (
                "I can answer short questions, remember context between turns, "
                "and run with a TinyLLaMA LoRA backend when model files are configured."
            )
        if request.memory_context:
            return (
                "Based on our local context, I think the next useful step is: "
                f"{self._compact(text)}"
            )
        return f"I am running in offline edge mode. You said: {self._compact(text)}"

    def _summarize(self, context: str) -> str:
        if not context:
            return "There is not enough local memory to summarize yet."
        lines = [line for line in context.splitlines() if line.strip()]
        return "Recent context: " + " | ".join(lines[-4:])

    def _compact(self, text: str) -> str:
        return text if len(text) <= 180 else text[:177].rstrip() + "..."


class TinyLlamaLoraBackend(ModelBackend):
    name = "tinyllama-lora"

    def __init__(self, config: AssistantConfig) -> None:
        if not config.model_name_or_path:
            raise ValueError("TinyLLaMA backend needs --model.")

        try:
            import torch
            from peft import PeftModel
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError(
                "Install optional dependencies with `pip install -e .[tinyllama]`."
            ) from exc

        self.config = config
        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(config.model_name_or_path)
        load_kwargs: dict[str, object] = {}
        if config.device == "auto":
            load_kwargs["device_map"] = "auto"
        if config.quantized:
            load_kwargs["load_in_8bit"] = True

        model = AutoModelForCausalLM.from_pretrained(
            config.model_name_or_path,
            **load_kwargs,
        )
        if config.lora_adapter_path:
            model = PeftModel.from_pretrained(model, config.lora_adapter_path)
        self.model = model

    def generate(self, request: GenerationRequest) -> str:
        prompt = self._prompt(request)
        inputs = self.tokenizer(prompt, return_tensors="pt")
        if hasattr(self.model, "device"):
            inputs = {key: value.to(self.model.device) for key, value in inputs.items()}
        with self.torch.inference_mode():
            output = self.model.generate(
                **inputs,
                max_new_tokens=self.config.max_new_tokens,
                temperature=self.config.temperature,
                do_sample=self.config.temperature > 0,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        generated = self.tokenizer.decode(output[0], skip_special_tokens=True)
        return generated[len(prompt) :].strip() or generated.strip()

    def _prompt(self, request: GenerationRequest) -> str:
        return (
            "You are a concise AI assistant running on an edge device.\n"
            "Use the memory context when helpful. Keep responses short.\n\n"
            f"Memory:\n{request.memory_context or 'No stored context yet.'}\n\n"
            f"User: {request.user_text}\nAssistant:"
        )


def build_backend(config: AssistantConfig) -> ModelBackend:
    if config.model_name_or_path:
        try:
            return TinyLlamaLoraBackend(config)
        except Exception as exc:
            print(f"[edge-assistant] TinyLLaMA unavailable: {exc}")
            print("[edge-assistant] Falling back to local offline backend.")
    return RuleBasedEdgeBackend()
