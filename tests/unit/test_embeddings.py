import math
from unittest.mock import Mock

from models.embeddings import VllmEmbeddings


def test_vllm_embeddings_use_configured_input_type_and_normalize():
    response = Mock()
    response.json.return_value = {"embeddings": {"float": [[3.0, 4.0]]}}
    client = Mock()
    client.post.return_value = response
    embeddings = VllmEmbeddings(
        model_name="embedding-model",
        base_url="http://localhost:8001/v1",
    )
    embeddings.client = client

    vector = embeddings.embed_query("question")

    assert math.isclose(sum(value * value for value in vector), 1.0)
    client.post.assert_called_once_with(
        "http://localhost:8001/v2/embed",
        json={
            "model": "embedding-model",
            "input_type": "default",
            "texts": ["question"],
            "embedding_types": ["float"],
        },
    )
    response.raise_for_status.assert_called_once()
