from functools import lru_cache

from azure.identity import DefaultAzureCredential, get_bearer_token_provider
from openai import AsyncAzureOpenAI
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    azure_openai_endpoint: str = "https://your-foundry-resource.openai.azure.com/"
    azure_openai_api_version: str = "2024-10-21"
    azure_openai_chat_deployment: str = "gpt-5.4-mini"
    azure_openai_embedding_deployment: str = "text-embedding-3-small"
    use_azure_ad_auth: bool = True
    azure_openai_api_key: str | None = None

    database_url: str = "postgresql://health_user:health_pass@localhost:5433/health_assistant"
    max_clarification_turns: int = 3
    rag_top_k: int = 5
    rag_min_similarity: float = 0.35
    otel_console_export: bool = False
    otel_exporter_otlp_endpoint: str | None = None


@lru_cache
def get_settings() -> Settings:
    return Settings()


def build_azure_openai_client(settings: Settings | None = None) -> AsyncAzureOpenAI:
    cfg = settings or get_settings()
    if cfg.use_azure_ad_auth:
        token_provider = get_bearer_token_provider(
            DefaultAzureCredential(),
            "https://cognitiveservices.azure.com/.default",
        )
        return AsyncAzureOpenAI(
            azure_endpoint=cfg.azure_openai_endpoint,
            api_version=cfg.azure_openai_api_version,
            azure_ad_token_provider=token_provider,
        )
    if not cfg.azure_openai_api_key:
        raise ValueError("AZURE_OPENAI_API_KEY is required when USE_AZURE_AD_AUTH=false")
    return AsyncAzureOpenAI(
        azure_endpoint=cfg.azure_openai_endpoint,
        api_version=cfg.azure_openai_api_version,
        api_key=cfg.azure_openai_api_key,
    )
