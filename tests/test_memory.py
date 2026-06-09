from edge_assistant.memory import ContextMemory


def test_memory_persists_and_retrieves_relevant_items(tmp_path):
    memory = ContextMemory(tmp_path / "memory.sqlite3", max_items=3)
    memory.add("user", "My device uses a small battery.")
    memory.add("assistant", "We should reduce inference cost.")
    memory.add("user", "The wake word is Nova.")

    items = memory.relevant("What is my wake word?", limit=2)

    assert any("Nova" in item.content for item in items)


def test_empty_memory_has_empty_context(tmp_path):
    memory = ContextMemory(tmp_path / "memory.sqlite3")

    assert memory.relevant("anything") == []
    assert memory.format_context([]) == ""
