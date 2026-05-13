"""Exact comparison: with vs without response_format, same as unidomain uses it."""
from llm_agent_kit import LLMAgent, LLMAgentConfig, LLMTasksConfig, CallOptions

prompt = (
    'You are a math tutor. Solve: What is 17 * 23 + 5?\n'
    'Respond in JSON with keys "reasoning" and "answer".'
)

# Test 1: WITH response_format (same as unidomain config)
print("=" * 60)
print("Test 1: WITH response_format: {type: json_object}")
print("=" * 60)
agent1 = LLMAgent(
    LLMAgentConfig(
        model="gemini-3-flash-preview",
        kwargs={"temperature": 0.0, "response_format": {"type": "json_object"}},
    ),
    task_config=LLMTasksConfig(call_max_retries=3, call_retry_delay=1),
)
raw1 = agent1.call(prompt)  # no max_tokens limit
print(f"Length: {len(raw1)}")
print(f"Content:\n{raw1}\n")

# Test 2: WITHOUT response_format
print("=" * 60)
print("Test 2: WITHOUT response_format")
print("=" * 60)
agent2 = LLMAgent(
    LLMAgentConfig(
        model="gemini-3-flash-preview",
        kwargs={"temperature": 0.0},
    ),
    task_config=LLMTasksConfig(call_max_retries=3, call_retry_delay=1),
)
raw2 = agent2.call(prompt)
print(f"Length: {len(raw2)}")
print(f"Content:\n{raw2}\n")

# Test 3: WITH response_format + max_tokens=256 (the failing case)
print("=" * 60)
print("Test 3: WITH response_format + max_tokens=256")
print("=" * 60)
raw3 = agent1.call(prompt, options=CallOptions(max_tokens=256))
print(f"Length: {len(raw3)}")
print(f"Content:\n{raw3}\n")
