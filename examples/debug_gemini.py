"""Debug: see raw LLM output before validation."""
from llm_agent_kit import LLMAgent, LLMAgentConfig, LLMTasksConfig, CallOptions

agent = LLMAgent(
    LLMAgentConfig(model="gemini-3-flash-preview", kwargs={"response_format": {"type": "json_object"}}),
    task_config=LLMTasksConfig(call_max_retries=3, call_retry_delay=1),
)

raw = agent.call(
    'You are a math tutor. Solve: What is 17 * 23 + 5?\n'
    'Respond in JSON with keys "reasoning" and "answer".',
    options=CallOptions(temperature=0.0, max_tokens=256),
)
print(f"Type: {type(raw)}")
print(f"Repr: {repr(raw)}")
print(f"Content:\n{raw}")
