"""
llm-agent-kit 实战测试：本地部署的 Qwen 3.5 (vLLM)

通过 OpenAIProvider 连接本地 vLLM 部署的 Qwen 模型，
演示 call / stream / run 三种使用方式。

环境变量配置（或直接修改下方常量）：
  QWEN_HOST     vLLM 服务地址  (默认: 172.17.0.4)
  QWEN_PORT     vLLM 服务端口  (默认: 8000)
  QWEN_MODEL    模型名称       (默认: qwen)
  QWEN_API_KEY  API Key       (默认: my-secret-token)

Docker 运行方式（需要 --network host 访问本地 vLLM 服务）：
  docker run --rm --network host \\
    -v "$(pwd)/src:/app/src" \\
    -v "$(pwd)/examples:/app/examples" \\
    llm-agent-kit-test \\
    python examples/test_local_qwen.py
"""

import os
import tempfile

from llm_agent_kit import (
    LLMAgent,
    LLMAgentConfig,
    LLMTask,
    LLMTasksConfig,
    CallOptions,
    LLMTaskOutputs,
    PromptArgs,
)
from llm_agent_kit.provider.openai import OpenAIProvider

SEPARATOR = "=" * 60

# ====================================================================
# 1. 配置
# ====================================================================

HOST = os.environ.get("QWEN_HOST", "172.17.0.4")
PORT = os.environ.get("QWEN_PORT", "8000")
MODEL = os.environ.get("QWEN_MODEL", "qwen")
API_KEY = os.environ.get("QWEN_API_KEY", "my-secret-token")

BASE_URL = f"http://{HOST}:{PORT}/v1"

# 直接实例化 OpenAIProvider，指向本地 vLLM
provider = OpenAIProvider(api_key=API_KEY, base_url=BASE_URL)

agent_config = LLMAgentConfig(
    model=MODEL,
    kwargs={
        "temperature": 0.7,
        "max_tokens": 512,
        # Qwen 3.5 thinking 模式关闭（避免输出 <think> 标签）
        "extra_body": {"chat_template_kwargs": {"enable_thinking": False}},
    },
)

task_config = LLMTasksConfig(
    call_max_retries=3,
    call_retry_delay=2,
    validator_max_retries=3,
    validator_retry_delay=1,
)

agent = LLMAgent(
    llm_model_config=agent_config,
    task_config=task_config,
    provider=provider,
)

print(SEPARATOR)
print(f"  vLLM Server: {BASE_URL}")
print(f"  Model:       {MODEL}")
print(SEPARATOR)


# ====================================================================
# 2. Test A: call() — 简单对话
# ====================================================================

print("\n[Test A] agent.call() — 简单对话")
print("-" * 40)

response = agent.call(prompt="请用一句话介绍你自己。")
print(f"Response: {response}\n")


# ====================================================================
# 3. Test B: stream() — 流式输出
# ====================================================================

print("[Test B] agent.stream() — 流式输出")
print("-" * 40)

print("Response: ", end="", flush=True)
for chunk in agent.stream(prompt="What is 1 + 1? Answer in one word."):
    print(chunk, end="", flush=True)
print("\n")


# ====================================================================
# 4. Test C: run(task) — 结构化任务 + JSON 输出
# ====================================================================

class TranslationArgs(PromptArgs):
    text: str
    target_lang: str

class TranslationOutput(LLMTaskOutputs):
    translation: str
    source_lang: str

print("[Test C] agent.run(task) — 结构化 JSON 输出")
print("-" * 40)

with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
    f.write(
        "You are a professional translator.\n"
        "Translate the following text to {target_lang}.\n\n"
        "Text: {text}\n\n"
        "Respond ONLY with a JSON object containing exactly two keys:\n"
        '- "translation": the translated text\n'
        '- "source_lang": the detected source language name in English\n'
    )
    template_path = f.name

task = LLMTask(
    prompt_template_path=template_path,
    prompt_args=TranslationArgs(
        text="今天天气真不错，适合出去走走。",
        target_lang="English",
    ),
    output_type=TranslationOutput,
    call_options=CallOptions(temperature=0.0, max_tokens=256),
)

result = agent.run(task)
print(f"Translation: {result.translation}")
print(f"Source lang: {result.source_lang}\n")

os.unlink(template_path)


# ====================================================================
# 5. Test D: run(task, n=2) — 多候选输出
# ====================================================================

class JokeArgs(PromptArgs):
    topic: str

class JokeOutput(LLMTaskOutputs):
    joke: str

print("[Test D] agent.run(task, n=2) — 多候选输出")
print("-" * 40)

with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
    f.write(
        "Tell a short joke about {topic}.\n\n"
        "Respond ONLY with a JSON object containing exactly one key:\n"
        '- "joke": the joke text\n'
    )
    template_path = f.name

task = LLMTask(
    prompt_template_path=template_path,
    prompt_args=JokeArgs(topic="programming"),
    output_type=JokeOutput,
    call_options=CallOptions(temperature=0.9, max_tokens=256),
)

results = agent.run(task, n=2)
for i, r in enumerate(results):
    print(f"Joke {i+1}: {r.joke}")
print()

os.unlink(template_path)


# ====================================================================
# 6. 总结
# ====================================================================

print(SEPARATOR)
print("All tests completed!")
print(SEPARATOR)
