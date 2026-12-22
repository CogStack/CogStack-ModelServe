import urllib3
import pytest
import cms_client
from contextlib import asynccontextmanager
from unittest.mock import MagicMock
from cms_client.models.model_card import ModelCard
from cms_client.models.model_type import ModelType
from mcp.server.fastmcp import FastMCP
from mcp.shared.memory import create_connected_server_and_client_session
from app.mcp.domain import AppContext
from app.mcp.resources import register_module
from app.mcp.resources.model_card import (
    read_model_card,
    get_metadata_api,
)


def _make_model_card_response() -> ModelCard:
    return ModelCard(
        api_version="1.0.0",
        model_type=ModelType.MEDCAT_SNOMED,
        model_description="SNOMED clinical NLP model",
        model_card={"architecture": "MedCAT"},
    )


class TestModelCardResource:

    def test_read_model_card_success(self, mocker):
        mock_api_instance = mocker.MagicMock()
        mock_response = _make_model_card_response()
        mock_api_instance.get_model_card.return_value = mock_response

        output = read_model_card(mock_api_instance)
        assert output == mock_response.to_dict()

    def test_read_model_card_api_exception(self, mocker):
        mock_api_instance = mocker.MagicMock()
        mock_api_instance.get_model_card.side_effect = cms_client.exceptions.ApiException(reason="API error")

        output = read_model_card(mock_api_instance)
        assert output == {"status": "error", "reason": "API error"}

    def test_read_model_card_timeout_error(self, mocker):
        mock_api_instance = mocker.MagicMock()
        mock_api_instance.get_model_card.side_effect = urllib3.exceptions.TimeoutError()

        output = read_model_card(mock_api_instance)
        assert output == {"status": "error", "reason": "Request timed out. Retrying or aborting gracefully."}

    def test_read_model_card_general_exception(self, mocker):
        mock_api_instance = mocker.MagicMock()
        mock_api_instance.get_model_card.side_effect = Exception("Unexpected error")

        output = read_model_card(mock_api_instance)
        assert output == {"status": "error", "reason": "Unexpected error: Unexpected error"}

    def test_get_metadata_api_outside_of_a_request_raises(self, mocker):
        mock_api_instance = mocker.MagicMock()
        mcp = _make_mcp_server(mock_api_instance)

        with pytest.raises(ValueError, match="Context is not available outside of a request"):
            get_metadata_api(mcp)

    @pytest.mark.asyncio
    async def test_register_module_resources(self, mocker):
        mock_api_instance = mocker.MagicMock()
        mock_response = _make_model_card_response()
        mock_api_instance.get_model_card.return_value = mock_response

        mcp = _make_mcp_server(mock_api_instance)
        register_module(mcp)

        resources = await mcp.list_resources()
        resource_uris = [str(r.uri) for r in resources]
        assert "model://card" in resource_uris

        async with create_connected_server_and_client_session(mcp) as client:
            card_content = await client.read_resource("model://card")
            assert len(card_content.contents) > 0
            assert "medcat_snomed" in card_content.contents[0].text
            assert "SNOMED clinical NLP model" in card_content.contents[0].text

        # The API client is the one provided by the application context
        mock_api_instance.get_model_card.assert_called()

    @pytest.mark.asyncio
    async def test_register_module_resources_uses_app_context_client(self, mocker):
        mock_api_instance = mocker.MagicMock()
        mock_response = _make_model_card_response()
        mock_api_instance.get_model_card.return_value = mock_response

        mcp = _make_mcp_server(mock_api_instance)
        register_module(mcp)

        async with create_connected_server_and_client_session(mcp) as client:
            await client.read_resource("model://card")

        mock_api_instance.get_model_card.assert_called_once()

    @pytest.mark.asyncio
    async def test_register_module_does_not_register_tools(self, mocker):
        mcp = _make_mcp_server(mocker.MagicMock())
        register_module(mcp)

        tools = await mcp.list_tools()
        tool_names = [t.name for t in tools]
        assert "get_model_info" not in tool_names


def _make_mcp_server(metadata_api: MagicMock) -> FastMCP:
    @asynccontextmanager
    async def _lifespan(_app: FastMCP):
        yield AppContext(
            metadata_api=metadata_api,
            annotation_api=MagicMock(),
            redaction_api=MagicMock(),
            training_api=MagicMock(),
        )

    return FastMCP("test_cms_server", lifespan=_lifespan)
