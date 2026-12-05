from app.config import build_azure_openai_client, get_settings


async def embed_texts(texts: list[str]) -> list[list[float]]:
    """Generate dense embeddings using the configured Azure OpenAI embedding deployment."""
    if not texts:
        return []
    settings = get_settings()
    client = build_azure_openai_client(settings)
    response = await client.embeddings.create(
        model=settings.azure_openai_embedding_deployment,
        input=texts,
    )
    return [item.embedding for item in response.data]


async def embed_query(text: str) -> list[float]:
    vectors = await embed_texts([text])
    return vectors[0]
