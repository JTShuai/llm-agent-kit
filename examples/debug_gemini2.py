"""Debug: test without response_format and with higher max_tokens."""
from llm_agent_kit import LLMAgent, LLMAgentConfig, LLMTasksConfig, CallOptions

agent = LLMAgent(
    LLMAgentConfig(model="gemini-3-flash-preview", kwargs={}),
    task_config=LLMTasksConfig(call_max_retries=3, call_retry_delay=1),
)

raw = agent.call(
    'You are a math tutor. Solve: What is 17 * 23 + 5?\n'
    'You MUST respond ONLY with a JSON object (no markdown, no extra text) with keys "reasoning" and "answer".',
    options=CallOptions(temperature=0.0, max_tokens=1024),
)
print(f"Type: {type(raw)}")
print(f"Repr: {repr(raw)}")
print(f"Length: {len(raw)}")
print(f"Content:\n{raw}")
