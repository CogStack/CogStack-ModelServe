from typing import Dict, Any
from mcp.server.fastmcp import FastMCP
from app.mcp.logger import get_logger
from app.mcp.utils import require_api_key
from .model_card import get_metadata_api, read_model_card

logger = get_logger(__name__)

__all__ = [
    "register_module",
]


def register_module(mcp: FastMCP) -> None:
    """
    Registers all resource templates with the FastMCP server instance.

    Args:
        mcp (FastMCP): The FastMCP server instance.
    """
    logger.debug("Registering MCP resources module")

    @mcp.resource(
        "model://card",
        name="model_card",
        description="Retrieves the model card, metadata, and vocabulary information of the currently served model.",
        mime_type="application/json",
    )
    @require_api_key
    def model_card_resource() -> Dict[str, Any]:
        """
        Retrieves the model card and metadata of the currently served model.

        Returns:
            Dict[str, Any]: The model card dictionary.
        """
        return read_model_card(get_metadata_api(mcp))
