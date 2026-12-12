import os
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model

load_dotenv()


def get_model():
    return init_chat_model(os.getenv("MODEL", "anthropic:claude-sonnet-4-5"), temperature=0)


def structured(schema):
    """Structured-output runnable with retry + optional fallback model."""
    main = get_model().with_structured_output(schema).with_retry(stop_after_attempt=3)
    fb = os.getenv("FALLBACK_MODEL")
    if fb:
        alt = init_chat_model(fb, temperature=0).with_structured_output(schema).with_retry(stop_after_attempt=2)
        return main.with_fallbacks([alt])
    return main
