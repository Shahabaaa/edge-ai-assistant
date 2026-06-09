from argparse import Namespace

from edge_assistant.app import EdgeAssistant
from edge_assistant.config import AssistantConfig


def test_assistant_responds_and_stores_context(tmp_path):
    args = Namespace(
        model=None,
        lora=None,
        memory=str(tmp_path / "memory.sqlite3"),
        max_new_tokens=64,
        temperature=0.2,
        speech_in=False,
        speech_out=False,
        device="auto",
        no_quantized=False,
    )
    assistant = EdgeAssistant(AssistantConfig.from_args(args))

    answer = assistant.respond("remember that the wake word is Nova")

    assert "saved" in answer.lower() or "edge mode" in answer.lower()
    assert len(assistant.memory.recent()) == 2
