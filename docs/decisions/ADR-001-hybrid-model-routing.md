# ADR-001: Hybrid Model Routing for CPU-Only Development and Production Resilience

- **Status:** Accepted
- **Context:** Running large local LLMs (14B–70B) is impractical on CPU-only developer laptops, while relying on a single cloud API creates vendor lock-in, rate-limit outages, and unnecessary token costs on simple tasks.
- **Decision:** Route each agent role (`planner`, `worker`, `verifier`, `memory`, `fallback`) independently through `HybridModelRouter` (`backend/src/sara/llm/router.py`) using LangChain `BaseChatModel` adapters (`openai`, `gemini`, `ollama`, `mock`).
- **Consequences:**
  - Heavy planning/verification uses frontier API models when configured; lightweight steps can route to local CPU Ollama models.
  - Automated CI and local testing run deterministically via `SaraMockChatModel` with zero GPU or API cost.
  - Any primary model failure automatically triggers failover to `fallback` and logs `fallback_triggered=True` telemetry.
