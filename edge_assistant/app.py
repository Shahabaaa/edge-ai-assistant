from __future__ import annotations

from edge_assistant.config import AssistantConfig
from edge_assistant.memory import ContextMemory
from edge_assistant.models import GenerationRequest, build_backend
from edge_assistant.speech import SpeechInput, SpeechOutput


class EdgeAssistant:
    def __init__(self, config: AssistantConfig) -> None:
        self.config = config
        self.memory = ContextMemory(config.memory_path, config.max_memory_items)
        self.backend = build_backend(config)
        self.speech_in = SpeechInput() if config.use_speech_input else None
        self.speech_out = SpeechOutput() if config.use_speech_output else None

    def respond(self, user_text: str) -> str:
        context_items = self.memory.relevant(user_text, self.config.max_memory_items)
        request = GenerationRequest(
            user_text=user_text,
            memory_context=self.memory.format_context(context_items),
        )
        answer = self.backend.generate(request)
        self.memory.add("user", user_text)
        self.memory.add("assistant", answer)
        if self.speech_out:
            self.speech_out.say(answer)
        return answer

    def next_input(self) -> str:
        if self.speech_in:
            return self.speech_in.listen()
        return input("you> ")
