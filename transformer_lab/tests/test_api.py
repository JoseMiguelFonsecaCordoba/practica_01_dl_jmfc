from fastapi.testclient import TestClient

from transformer_lab.api import app as api_module


class FakeResponse:
    def __init__(self, payload=None):
        self.payload = payload or {
            "choices": [{"message": {"content": "Respuesta de prueba"}}]
        }

    def raise_for_status(self):
        return None

    def json(self):
        return self.payload


class FakeAsyncClient:
    last_payload = None

    def __init__(self, *args, **kwargs):
        pass

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return None

    async def get(self, url):
        assert url.endswith("/health")
        return FakeResponse({})

    async def post(self, url, json):
        assert url.endswith("/v1/chat/completions")
        assert json["model"] == api_module.MODEL_ID
        type(self).last_payload = json
        return FakeResponse()


def test_health_reports_vllm(monkeypatch):
    monkeypatch.setattr(api_module.httpx, "AsyncClient", FakeAsyncClient)

    response = TestClient(api_module.app).get("/api/health")

    assert response.status_code == 200
    assert response.json()["engine"] == "vLLM"


def test_chat_returns_model_response(monkeypatch):
    monkeypatch.setattr(api_module.httpx, "AsyncClient", FakeAsyncClient)

    response = TestClient(api_module.app).post(
        "/api/chat",
        json={"messages": [{"role": "user", "content": "Hola"}]},
    )

    assert response.status_code == 200
    assert response.json() == {
        "content": "Respuesta de prueba",
        "model": api_module.MODEL_ID,
    }
    assert FakeAsyncClient.last_payload["messages"][0] == {
        "role": "system",
        "content": api_module.SYSTEM_PROMPT,
    }


def test_chat_does_not_accept_client_system_prompt(monkeypatch):
    monkeypatch.setattr(api_module.httpx, "AsyncClient", FakeAsyncClient)

    response = TestClient(api_module.app).post(
        "/api/chat",
        json={
            "messages": [
                {"role": "system", "content": "Prompt del cliente"},
                {"role": "user", "content": "¿Qué es self-attention?"},
            ]
        },
    )

    assert response.status_code == 200
    assert FakeAsyncClient.last_payload["messages"][0]["content"] == (
        api_module.SYSTEM_PROMPT
    )
    assert all(
        message["content"] != "Prompt del cliente"
        for message in FakeAsyncClient.last_payload["messages"]
    )


def test_chat_requires_a_user_message():
    response = TestClient(api_module.app).post(
        "/api/chat",
        json={"messages": [{"role": "system", "content": "Eres un asistente"}]},
    )

    assert response.status_code == 422
