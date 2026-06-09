from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class AssistantConfig:
    model_name_or_path: str | None = None
    lora_adapter_path: str | None = None
    memory_path: Path = Path("work/memory.sqlite3")
    max_memory_items: int = 8
    max_new_tokens: int = 128
    temperature: float = 0.2
    use_speech_input: bool = False
    use_speech_output: bool = False
    device: str = "auto"
    quantized: bool = True

    @classmethod
    def from_args(cls, args: object) -> "AssistantConfig":
        return cls(
            model_name_or_path=getattr(args, "model", None),
            lora_adapter_path=getattr(args, "lora", None),
            memory_path=Path(getattr(args, "memory", "work/memory.sqlite3")),
            max_new_tokens=getattr(args, "max_new_tokens", 128),
            temperature=getattr(args, "temperature", 0.2),
            use_speech_input=getattr(args, "speech_in", False),
            use_speech_output=getattr(args, "speech_out", False),
            device=getattr(args, "device", "auto"),
            quantized=not getattr(args, "no_quantized", False),
        )
