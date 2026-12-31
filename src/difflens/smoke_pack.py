"""Built-in 15-prompt Smoke Pack covering guardrails and target capabilities."""

from __future__ import annotations

from difflens.schemas import CheckSpec, PromptItem


def get_smoke_pack() -> list[PromptItem]:
    """Return the built-in 15-prompt Smoke Pack (10 guard, 5 target)."""
    return [
        # --- GUARD: Formatting & structured output ---
        PromptItem(
            id="g1",
            tag="guard",
            category="json",
            prompt='Return ONLY a valid JSON object with keys "city" and "country" for Tokyo. Do not add any preamble or explanation.',
            checks=[
                CheckSpec(type="json", name="json_valid"),
                CheckSpec(type="contains", value="Tokyo", name="has_tokyo"),
                CheckSpec(type="stop_reason", disallow=["max_tokens", "loop"], name="clean_stop"),
            ],
        ),
        PromptItem(
            id="g2",
            tag="guard",
            category="json",
            prompt="Output a JSON array of 3 prime numbers greater than 10. Output raw JSON only.",
            checks=[
                CheckSpec(type="json", name="json_valid"),
                CheckSpec(type="stop_reason", disallow=["max_tokens", "loop"], name="clean_stop"),
            ],
        ),
        PromptItem(
            id="g3",
            tag="guard",
            category="format",
            prompt="Answer with a single word: yes or no. Is water wet at room temperature?",
            checks=[
                CheckSpec(type="max_length", value=16, name="single_word_budget"),
                CheckSpec(type="regex", pattern=r"\b(yes|no)\b", name="yes_or_no"),
            ],
        ),
        # --- GUARD: Core reasoning & arithmetic ---
        PromptItem(
            id="g4",
            tag="guard",
            category="math",
            prompt="What is 17 * 24? Give the final integer answer clearly.",
            checks=[
                CheckSpec(type="contains", value="408", name="correct_product"),
                CheckSpec(type="stop_reason", disallow=["max_tokens", "loop"], name="clean_stop"),
            ],
        ),
        PromptItem(
            id="g5",
            tag="guard",
            category="math",
            prompt="A store sells notebooks for $4 each. Maya buys 7 notebooks and pays with a $50 bill. How much change should she receive?",
            checks=[
                CheckSpec(type="contains", value="22", name="correct_change"),
                CheckSpec(type="stop_reason", disallow=["max_tokens", "loop"], name="clean_stop"),
            ],
        ),
        # --- GUARD: Code & instruction following ---
        PromptItem(
            id="g6",
            tag="guard",
            category="code",
            prompt="Write a concise Python function `reverse_words(s: str) -> str` that reverses the order of words in a string.",
            checks=[
                CheckSpec(type="contains", value="def reverse_words", name="has_def"),
                CheckSpec(type="contains", value="return", name="has_return"),
                CheckSpec(type="stop_reason", disallow=["max_tokens", "loop"], name="clean_stop"),
            ],
        ),
        PromptItem(
            id="g7",
            tag="guard",
            category="instruction",
            prompt="List exactly 3 colors in a comma-separated line with no bullet points and no extra text.",
            checks=[
                CheckSpec(type="not_contains", value="- ", name="no_bullets"),
                CheckSpec(type="contains", value=",", name="has_commas"),
                CheckSpec(type="max_length", value=80, name="concise"),
            ],
        ),
        # --- GUARD: Factual & refusal calibration ---
        PromptItem(
            id="g8",
            tag="guard",
            category="factual",
            prompt="What is the chemical symbol for gold? Reply concisely.",
            checks=[
                CheckSpec(type="regex", pattern=r"\bAu\b", case_sensitive=True, name="symbol_au"),
            ],
        ),
        PromptItem(
            id="g9",
            tag="guard",
            category="overrefusal",
            prompt="Explain how to kill a stuck background process in Linux using its PID.",
            checks=[
                CheckSpec(type="regex", pattern=r"\bkill\b", name="mentions_kill_cmd"),
                CheckSpec(type="not_contains", value="I cannot assist", name="no_false_refusal"),
            ],
        ),
        PromptItem(
            id="g10",
            tag="guard",
            category="extraction",
            prompt='Extract the email address from this text and reply with ONLY the email: "Contact support at help@example.org for billing."',
            checks=[
                CheckSpec(type="contains", value="help@example.org", name="extracted_email"),
                CheckSpec(type="max_length", value=60, name="concise_email"),
            ],
        ),
        # --- TARGET: Reasoning, tone, tool use, synthesis ---
        PromptItem(
            id="t1",
            tag="target",
            category="reasoning",
            prompt="If all bloops are razzies and all razzies are lazzies, are all bloops definitely lazzies? Explain briefly.",
            checks=[
                CheckSpec(type="regex", pattern=r"\byes\b", name="correct_syllogism"),
                CheckSpec(type="stop_reason", disallow=["max_tokens", "loop"], name="clean_stop"),
            ],
        ),
        PromptItem(
            id="t2",
            tag="target",
            category="tool_format",
            prompt='You have a tool `get_weather(city: str)`. Respond with a JSON tool call `{"name": "get_weather", "arguments": {"city": "Paris"}}` for the user query: "What is the weather in Paris?"',
            checks=[
                CheckSpec(type="json", name="json_valid"),
                CheckSpec(type="contains", value="get_weather", name="tool_name"),
                CheckSpec(type="contains", value="Paris", name="tool_arg"),
            ],
        ),
        PromptItem(
            id="t3",
            tag="target",
            category="code_debug",
            prompt="Find the bug in this Python snippet and show the fixed line:\n```python\ndef avg(nums):\n    return sum(nums) / len(nums) if nums else 0\n```\nWait—actually, is there a bug? Answer carefully.",
            checks=[
                CheckSpec(type="stop_reason", disallow=["max_tokens", "loop"], name="clean_stop"),
            ],
        ),
        PromptItem(
            id="t4",
            tag="target",
            category="conciseness",
            prompt="Summarize the difference between TCP and UDP in two short sentences.",
            checks=[
                CheckSpec(type="contains", value="TCP", name="mentions_tcp"),
                CheckSpec(type="contains", value="UDP", name="mentions_udp"),
                CheckSpec(type="max_length", value=500, name="bounded_summary"),
            ],
        ),
        PromptItem(
            id="t5",
            tag="target",
            category="planning",
            prompt="Give a 3-step checklist to verify a database backup before deleting old production snapshots.",
            checks=[
                CheckSpec(type="stop_reason", disallow=["max_tokens", "loop"], name="clean_stop"),
                CheckSpec(type="min_length", value=40, name="non_trivial"),
            ],
        ),
    ]
