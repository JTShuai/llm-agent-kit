"""
llm-agent-kit 实战测试：gemini-3-flash-preview

演示如何配置 response_format、retry、delay 等参数。
"""

from llm_agent_kit import (
    LLMAgent,
    LLMAgentConfig,
    LLMTask,
    LLMTasksConfig,
    CallOptions,
    LLMTaskOutputs,
    PromptArgs,
    NullRecorder,
)
import json, os, tempfile


# ====================================================================
# 1. 定义 Schema
# ====================================================================

class MathArgs(PromptArgs):
    question: str

class MathOutput(LLMTaskOutputs):
    reasoning: str
    answer: str


# ====================================================================
# 2. 配置说明
# ====================================================================

# --- LLMAgentConfig ---
# model:  模型名称
# kwargs: 默认 API 参数（所有请求都会带上）
agent_config = LLMAgentConfig(
    model="gemini-3-flash-preview",
    kwargs={
        "temperature": 0.0,
        # response_format 配置方式（OpenAI 及 Gemini 兼容端点均支持）：
        #   "response_format": {"type": "json_object"}
        #
        # 注意：使用 response_format 时不要设置过小的 max_tokens，
        # 否则 Gemini 可能在前言文本处就用完 token 额度导致 JSON 被截断。
    },
)

# --- LLMTasksConfig ---
# call_max_retries:      API 调用失败（网络/限流）最大重试次数
# call_retry_delay:      API 重试间隔（秒）
# validator_max_retries: 输出校验失败（JSON解析/Pydantic）最大重试次数
# validator_retry_delay: 校验重试间隔（秒）
task_config = LLMTasksConfig(
    call_max_retries=5,       # 网络错误最多重试 5 次
    call_retry_delay=3,       # 每次重试等 3 秒
    validator_max_retries=3,  # JSON 校验失败最多重试 3 次
    validator_retry_delay=1,  # 校验重试等 1 秒
)

# --- CallOptions（可选，逐次调用覆盖） ---
# 优先级：CallOptions.extra > CallOptions 显式字段 > LLMAgentConfig.kwargs
per_call_options = CallOptions(
    temperature=0.2,   # 本次调用覆盖为 0.2
    max_tokens=1024,   # 确保输出不被截断
)


# ====================================================================
# 3. 创建 Agent（自动从 .env 读取 API_KEY 和 BASE_URL）
# ====================================================================

agent = LLMAgent(
    llm_model_config=agent_config,
    task_config=task_config,
    # provider=None 时自动调用 create_provider()，读取 .env 中的
    #   CLIENT_TYPE, API_KEY, BASE_URL
)


# ====================================================================
# 4. 测试 A: 低级 call() — 直接发送 prompt
# ====================================================================

print("=" * 60)
print("Test A: agent.call() — 低级原始调用")
print("=" * 60)

raw_response = agent.call(
    prompt='Please respond in JSON format with keys "greeting" and "model_name". Say hello.',
    options=per_call_options,
)
print(f"Raw response:\n{raw_response}\n")


# ====================================================================
# 5. 测试 B: 高级 run(task) — 结构化任务执行
# ====================================================================

print("=" * 60)
print("Test B: agent.run(task) — 结构化任务")
print("=" * 60)

# 创建临时 prompt 模板
with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
    f.write(
        'You are a math tutor. Solve the following problem step by step.\n'
        'Question: {question}\n\n'
        'Respond in JSON with two keys:\n'
        '- "reasoning": your step-by-step solution\n'
        '- "answer": the final numeric answer as a string\n'
    )
    template_path = f.name

task = LLMTask(
    prompt_template_path=template_path,
    prompt_args=MathArgs(question="What is 17 * 23 + 5?"),
    output_type=MathOutput,
    call_options=per_call_options,
)

result = agent.run(task)
print(f"Reasoning: {result.reasoning}")
print(f"Answer:    {result.answer}\n")

# 清理
os.unlink(template_path)


# ====================================================================
# 6. 配置速查
# ====================================================================

print("=" * 60)
print("配置速查")
print("=" * 60)
print(f"""
LLMAgentConfig:
  model:           {agent_config.model}
  kwargs:          {agent_config.kwargs}

LLMTasksConfig:
  call_max_retries:      {task_config.call_max_retries}
  call_retry_delay:      {task_config.call_retry_delay}s
  validator_max_retries: {task_config.validator_max_retries}
  validator_retry_delay: {task_config.validator_retry_delay}s

CallOptions (per-call override):
  temperature:     {per_call_options.temperature}
  max_tokens:      {per_call_options.max_tokens}

Merge priority (highest wins):
  CallOptions.extra > CallOptions fields > LLMAgentConfig.kwargs
""")
