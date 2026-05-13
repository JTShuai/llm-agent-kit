# llm-agent-kit

A modular, plug-and-play LLM agent toolkit with provider abstraction, structured task execution, and pluggable recording. Supports sync, async, and streaming calls.

## Features

- **Provider abstraction** — OpenAI / Azure / Gemini built-in; any OpenAI-compatible endpoint (vLLM, Ollama, ...) works out of the box.
- **Structured tasks** — `LLMTask` bundles a prompt template, input args, and a Pydantic output schema. `agent.run(task)` handles templating, calling, JSON extraction, and validation.
- **Type-safe `run()`** — `@overload` returns `T` for a single result and `list[T]` when `n > 1`.
- **Per-call overrides** — `CallOptions` overrides temperature, max_tokens, etc. on a single call.
- **Pluggable recorder** — implement `BaseRecorder` to ship metrics to Prometheus, OpenTelemetry, etc.
- **Robust JSON extraction** — strips markdown fences and surrounding prose before Pydantic validation.
- **Unified error hierarchy** — `LLMError` and its subclasses for fine-grained handling.
- **Async + streaming** — `acall()`, `arun()`, `stream()`, `astream()`.
- **Optional embeddings** — `TextEmbeddingAPI` via sentence-transformers.

## Install

```bash
pip install -e .                  # core
pip install -e ".[gemini]"        # + Gemini provider
pip install -e ".[embedding]"     # + sentence-transformers
pip install -e ".[dev]"           # + test/lint tooling
```

## Quick start

```python
from llm_agent_kit import (
    LLMAgent, LLMAgentConfig, LLMTask, CallOptions,
    LLMTaskOutputs, PromptArgs,
)

class MyArgs(PromptArgs):
    domain: str
    problem: str

class MyOutput(LLMTaskOutputs):
    reasoning: str
    answer: str

agent = LLMAgent(
    LLMAgentConfig(model="gpt-4o", kwargs={"temperature": 0.7}),
    log_dir="./logs",
)

task = LLMTask(
    prompt_template_path="prompts/my_task.txt",
    prompt_args=MyArgs(domain="robotics", problem="pick and place"),
    output_type=MyOutput,
    call_options=CallOptions(temperature=0.2),
)

result = agent.run(task)         # -> MyOutput
results = agent.run(task, n=3)   # -> list[MyOutput]
```

### Picking a provider

```python
from llm_agent_kit import OpenAIProvider, AzureProvider, GeminiProvider

# OpenAI-compatible (vLLM, Ollama, ...)
provider = OpenAIProvider(api_key="sk-...", base_url="http://localhost:8000/v1")

# Azure OpenAI
provider = AzureProvider(
    api_key="...",
    azure_endpoint="https://my.openai.azure.com/",
    api_version="2025-01-01",
)

# Gemini (requires [gemini] extra)
provider = GeminiProvider(api_key="AIza...")

agent = LLMAgent(LLMAgentConfig(model="gpt-4o"), provider=provider)
```

### Raw calls and streaming

```python
raw = agent.call("What is 2+2?")
for chunk in agent.stream("Write a poem about AI"):
    print(chunk, end="", flush=True)

# async
result = await agent.acall("Hello")
async for chunk in agent.astream("Write a poem"):
    print(chunk, end="")
```

## Environment variables

| Variable | Purpose | Default |
|----------|---------|---------|
| `API_KEY` | OpenAI / Azure API key | required (or pass in code) |
| `BASE_URL` | API endpoint URL | OpenAI default |
| `CLIENT_TYPE` | `OpenAI` / `AzureOpenAI` / `Gemini` | `OpenAI` |
| `API_VERSION` | Azure API version | required for Azure |
| `GEMINI_API_KEY` | Gemini API key | required for Gemini |
| `EMBEDDING_MODEL_PATH` | sentence-transformers model | `sentence-transformers/all-mpnet-base-v2` |

## Package layout

```
src/llm_agent_kit/
├── agent.py         # LLMAgent: call / stream / run (+ async variants)
├── task.py          # LLMTask[T]: template + JSON extraction + validation
├── provider/        # BaseProvider + OpenAI / Azure / Gemini
├── recorder.py      # BaseRecorder, DefaultRecorder, NullRecorder
├── config.py        # LLMAgentConfig, CallOptions, MODEL_COSTS
├── schemas.py       # LLMTaskOutputs, PromptArgs, Message
├── errors.py        # LLMError hierarchy
└── embedding.py     # TextEmbeddingAPI (optional)
```

## Tests

```bash
# Unit tests (Docker, recommended)
docker build -f Dockerfile.test -t llm-agent-kit-test .
docker run --rm llm-agent-kit-test

# Or locally
pip install -e ".[dev]"
pytest tests/ -v
```

Integration examples under `examples/` need a `.env` (see the env-vars table). For local vLLM endpoints, add `--network host` to the `docker run` invocation.

## License

MIT
