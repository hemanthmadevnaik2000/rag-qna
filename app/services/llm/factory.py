from app.services.llm.base import BaseLLM
from app.core.config import settings


def get_llm(provider: str | None = None, model: str | None = None) -> BaseLLM:
    """Return an LLM instance for the given provider (or the configured default)."""
    resolved_provider = provider or settings.llm_provider

    if resolved_provider == "openai":
        from app.services.llm.openai_llm import OpenAILLM
        return OpenAILLM(model=model)

    elif resolved_provider == "anthropic":
        from app.services.llm.anthropic_llm import AnthropicLLM
        return AnthropicLLM(model=model)

    # Add more providers here:
    # elif resolved_provider == "google":
    #     from app.services.llm.google_llm import GoogleLLM
    #     return GoogleLLM(model=model)

    else:
        raise ValueError(f"Unknown LLM provider: {resolved_provider}")
