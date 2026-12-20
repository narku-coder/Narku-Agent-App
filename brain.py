import os
from pathlib import Path

# -------------------------------------------------------------------
# 2. Agent Brain with Core Memory + Rolling Summary
# -------------------------------------------------------------------
class AgentBrain:
    def __init__(self, model, memory_dir: str = "memory", max_window: int = 6):
        self.model = model
        self.memory_dir = Path(memory_dir)
        self.max_window = max_window
        self.session_summary = ""
        self.history: list[dict] = []

    def _load_core_memory(self) -> str:
        sections = []
        for filename in ("soul.md", "rules.md", "user_context.md"):
            path = self.memory_dir / filename
            if path.exists():
                sections.append(path.read_text(encoding="utf-8").strip())
        return "\n\n".join(sections)

    def _compress_old_messages(self):
        """Summarizes older turns using the same LiteLLM model to keep tokens flat."""
        overflow = self.history[:-self.max_window]
        self.history = self.history[-self.max_window:]

        transcript = "\n".join(f"{m['role']}: {m['content']}" for m in overflow)
        prompt = (
            "Update the running summary with the new lines below. "
            "Keep key facts, decisions, and project/D&D details. Be concise.\n\n"
            f"Previous summary:\n{self.session_summary or 'None'}\n\n"
            f"New lines:\n{transcript}"
        )

        # smolagents LiteLLMModel expects a list of message dicts
        resp = self.model([{"role": "user", "content": prompt}])
        self.session_summary = str(resp.content).strip()

    def build_prompt(self, user_input: str) -> str:
        """Builds the context-aware prompt to pass into ToolCallingAgent.run()."""
        if len(self.history) >= self.max_window:
            self._compress_old_messages()

        core_memory = self._load_core_memory()
        recent_turns = "\n".join(
            f"{m['role'].capitalize()}: {m['content']}" for m in self.history
        )

        prompt_parts = []
        if core_memory:
            prompt_parts.append(f"# Core Instructions & Context\n{core_memory}")
        if self.session_summary:
            prompt_parts.append(f"# Earlier Conversation Summary\n{self.session_summary}")
        if recent_turns:
            prompt_parts.append(f"# Recent Conversation\n{recent_turns}")

        prompt_parts.append(
            f"# Current User Request\n{user_input}\n\n"
            "Answer the request using your tools if needed. "
            "If the request refers to 'it' or 'that', use the summary and recent conversation."
        )
        return "\n\n".join(prompt_parts)

    def save_turn(self, user_input: str, ai_response: str):
        self.history.append({"role": "user", "content": user_input})
        self.history.append({"role": "assistant", "content": ai_response})

    def reset(self):
        self.history = []
        self.session_summary = ""