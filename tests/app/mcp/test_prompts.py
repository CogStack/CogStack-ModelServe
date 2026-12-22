import os
import httpx
import pytest
from contextlib import asynccontextmanager
from unittest.mock import MagicMock, Mock, patch
from mcp.server.fastmcp import FastMCP
from mcp.shared.memory import create_connected_server_and_client_session
from app.mcp.domain import AppContext
from app.mcp.prompts import register_module
from app.mcp.prompts.prompts import (
    COGSTACK_MODELSERVE_INSTRUCTIONS,
    get_annotation_prompt,
    get_redaction_prompt,
    get_model_inspection_prompt,
    get_training_job_status_prompt,
    get_training_job_metrics_prompt,
)


async def _rpc(client: httpx.AsyncClient, payload: dict, session_id: str | None = None, api_key: str | None = None) -> httpx.Response:
    headers = {
        "Accept": "application/json, text/event-stream",
        "Content-Type": "application/json",
    }
    if session_id:
        headers["mcp-session-id"] = session_id
    if api_key:
        headers["X-API-Key"] = api_key
    return await client.post("/mcp", json=payload, headers=headers)


def _make_ctx(api_key: str = "key1") -> Mock:
    ctx = Mock()
    ctx.request_context.request.headers.get.return_value = api_key
    return ctx


def _make_mcp_server() -> FastMCP:
    @asynccontextmanager
    async def _lifespan(_app: FastMCP):
        yield AppContext(
            metadata_api=MagicMock(),
            annotation_api=MagicMock(),
            redaction_api=MagicMock(),
            training_api=MagicMock(),
        )

    return FastMCP("test_cms_server", lifespan=_lifespan)


class TestMcpPrompts:

    def test_instructions_content(self):
        assert len(COGSTACK_MODELSERVE_INSTRUCTIONS) > 0
        assert "model://card" in COGSTACK_MODELSERVE_INSTRUCTIONS
        assert "get_model_info" not in COGSTACK_MODELSERVE_INSTRUCTIONS
        assert "get_annotations" in COGSTACK_MODELSERVE_INSTRUCTIONS
        assert "redact_text" in COGSTACK_MODELSERVE_INSTRUCTIONS
        assert "get_train_eval_info" in COGSTACK_MODELSERVE_INSTRUCTIONS
        assert "get_train_eval_metrics" in COGSTACK_MODELSERVE_INSTRUCTIONS

    def test_annotation_prompt(self):
        text = "Patient diagnosed with type 2 diabetes and hypertension."
        prompt_str = get_annotation_prompt(text)
        assert text in prompt_str
        assert "get_annotations" in prompt_str

    def test_redaction_prompt(self):
        text = "John Doe born on 1980-01-01 visited hospital."
        prompt_str = get_redaction_prompt(text)
        assert text in prompt_str
        assert "redact_text" in prompt_str

    def test_model_inspection_prompt(self):
        prompt_str = get_model_inspection_prompt()
        assert "model://card" in prompt_str

    def test_training_job_status_prompt(self):
        job_id = "job-abc-123"
        prompt_str = get_training_job_status_prompt(job_id)
        assert job_id in prompt_str
        assert "get_train_eval_info" in prompt_str

    def test_training_job_metrics_prompt(self):
        job_id = "job-xyz-789"
        prompt_str = get_training_job_metrics_prompt(job_id)
        assert job_id in prompt_str
        assert "get_train_eval_metrics" in prompt_str

    def test_register_module(self):
        mock_mcp = MagicMock()
        registered_prompts = {}

        def mock_prompt(name=None, description=None):
            def decorator(fn):
                registered_prompts[name] = {"func": fn, "description": description}
                return fn
            return decorator

        mock_mcp.prompt.side_effect = mock_prompt

        register_module(mock_mcp)

        expected_prompt_names = [
            "annotation",
            "redaction",
            "model_inspection",
            "training_job_status",
            "training_job_metrics",
        ]

        for expected_name in expected_prompt_names:
            assert expected_name in registered_prompts
            fn = registered_prompts[expected_name]["func"]
            # Test invocation of each registered prompt function
            if expected_name in ["annotation", "redaction", "process_note"]:
                result = fn("Sample text", ctx=_make_ctx())
                assert isinstance(result, str)
                assert "Sample text" in result
            elif expected_name in ["training_job_status", "training_job_metrics"]:
                result = fn("job-123", ctx=_make_ctx())
                assert isinstance(result, str)
                assert "job-123" in result
            elif expected_name == "model_inspection":
                result = fn(ctx=_make_ctx())
                assert isinstance(result, str)
                assert "model://card" in result

    def test_register_module_requires_valid_api_key(self):
        mock_mcp = MagicMock()
        registered_prompts = {}

        def mock_prompt(name=None, description=None):
            def decorator(fn):
                registered_prompts[name] = {"func": fn, "description": description}
                return fn
            return decorator

        mock_mcp.prompt.side_effect = mock_prompt

        register_module(mock_mcp)

        fn = registered_prompts["annotation"]["func"]

        with patch.dict(os.environ, {"CMS_MCP_API_KEYS": "key1,key2"}, clear=True):
            with pytest.raises(PermissionError):
                fn("Sample text", ctx=_make_ctx("invalid"))

            result = fn("Sample text", ctx=_make_ctx("key1"))
            assert "Sample text" in result

            with pytest.raises(PermissionError):
                fn("Sample text", ctx=_make_ctx(None))

    @pytest.mark.asyncio
    async def test_register_module_prompts_are_listed_and_rendered(self):
        mcp = _make_mcp_server()
        register_module(mcp)

        prompts = await mcp.list_prompts()
        prompt_names = [p.name for p in prompts]
        assert prompt_names == [
            "annotation",
            "redaction",
            "model_inspection",
            "training_job_status",
            "training_job_metrics",
        ]

        # The context is not exposed as a prompt argument
        annotation_prompt = next(p for p in prompts if p.name == "annotation")
        assert [a.name for a in (annotation_prompt.arguments or [])] == ["text"]

        model_inspection_prompt = next(p for p in prompts if p.name == "model_inspection")
        assert not model_inspection_prompt.arguments

        async with create_connected_server_and_client_session(mcp) as client:
            result = await client.get_prompt("annotation", {"text": "Patient has fever"})
            assert "Patient has fever" in result.messages[0].content.text

            result = await client.get_prompt("model_inspection")
            assert "model://card" in result.messages[0].content.text

    @pytest.mark.asyncio
    async def test_register_module_enforces_api_key_over_http(self):
        with patch.dict(os.environ, {"CMS_MCP_API_KEYS": "key1,key2"}, clear=True):
            mcp = _make_mcp_server()
            register_module(mcp)
            app = mcp.streamable_http_app()
            transport = httpx.ASGITransport(app=app)

            async with app.router.lifespan_context(app):
                async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8080") as client:
                    init_response = await _rpc(client, {
                        "jsonrpc": "2.0",
                        "id": 1,
                        "method": "initialize",
                        "params": {
                            "protocolVersion": "2024-11-05",
                            "capabilities": {},
                            "clientInfo": {"name": "test", "version": "1"},
                        },
                    })
                    assert init_response.status_code == 200
                    session_id = init_response.headers["mcp-session-id"]

                    await _rpc(client, {"jsonrpc": "2.0", "method": "notifications/initialized"}, session_id=session_id)

                    prompt_request = {
                        "jsonrpc": "2.0",
                        "id": 2,
                        "method": "prompts/get",
                        "params": {"name": "model_inspection", "arguments": {}},
                    }

                    # A valid API key is required to render the prompt
                    response = await _rpc(client, prompt_request, session_id=session_id, api_key="key1")
                    assert "result" in response.text
                    assert "model://card" in response.text

                    response = await _rpc(client, prompt_request, session_id=session_id)
                    assert "The API key is either invalid or missing" in response.text

                    response = await _rpc(client, prompt_request, session_id=session_id, api_key="invalid")
                    assert "The API key is either invalid or missing" in response.text
