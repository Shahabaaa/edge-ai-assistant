# AI Assistant for Edge Devices

TinyLLaMA/LoRA-ready assistant prototype with local contextual memory and optional speech interaction.

The project runs today in an offline lightweight mode, then switches to TinyLLaMA inference when you provide a model path and install the optional transformer dependencies.

## Features

- Persistent local memory with SQLite.
- Relevant context retrieval using TF-IDF, avoiding cloud calls.
- Optional TinyLLaMA + LoRA backend for fine-tuned language generation.
- Optional speech input and output adapters.
- Edge-friendly controls for token limit, temperature, device, and quantization.

## Quick Start

```bash
python3 -m edge_assistant --once "remember that my wake word is Nova"
python3 -m edge_assistant --once "summarize our context"
python3 -m edge_assistant
```

## TinyLLaMA + LoRA Mode

Install optional dependencies, then pass a local model path and optional LoRA adapter:

```bash
python3 -m pip install -e ".[tinyllama]"
python3 -m edge_assistant \
  --model /path/to/TinyLlama-1.1B-Chat-v1.0 \
  --lora /path/to/lora-adapter \
  --max-new-tokens 96 \
  --temperature 0.2
```

For edge devices, start with quantized loading enabled. Use `--no-quantized` only when your runtime does not support 8-bit loading.

## Speech Mode

```bash
python3 -m pip install -e ".[speech]"
python3 -m edge_assistant --speech-in --speech-out
```

Speech recognition depends on the microphone and local platform support. The core assistant works without speech packages.

## Project Layout

```text
edge_assistant/
  app.py        Main assistant orchestration.
  config.py     Runtime settings.
  memory.py     SQLite memory and context retrieval.
  models.py     TinyLLaMA/LoRA backend plus offline fallback.
  speech.py     Optional speech adapters.
tests/          Smoke tests for memory and assistant behavior.
```
