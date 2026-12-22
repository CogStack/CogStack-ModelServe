from typing import Dict, Any
from urllib3.exceptions import TimeoutError
from mcp.server.fastmcp import FastMCP
from cms_client import MetadataApi
from cms_client.exceptions import ApiException
from ..logger import get_logger

logger = get_logger(__name__)


def get_metadata_api(mcp: FastMCP) -> MetadataApi:
    """
    Retrieves the Metadata API client from the application context.

    Args:
        mcp (FastMCP): The FastMCP server instance handling the request.

    Returns:
        MetadataApi: The Metadata API instance.
    """
    ctx = mcp.get_context()
    return ctx.request_context.lifespan_context.metadata_api


def read_model_card(metadata_api: MetadataApi) -> Dict[str, Any]:
    """
    Retrieves the model card metadata from the Metadata API.

    Args:
        metadata_api (MetadataApi): The Metadata API instance.

    Returns:
        Dict[str, Any]: A dictionary containing the model metadata information.
    """
    try:
        api_response = metadata_api.get_model_card()
        return api_response.to_dict()
    except ApiException as e:
        logger.error(f"API Exception when calling get_model_card: {e}")
        return {
            "status": "error",
            "reason": e.reason,
        }
    except TimeoutError:
        logger.error("Request timed out when calling get_model_card")
        return {
            "status": "error",
            "reason": "Request timed out. Retrying or aborting gracefully.",
        }
    except Exception as e:
        logger.error(f"Unexpected error: {e}")
        return {
            "status": "error",
            "reason": f"Unexpected error: {e}",
        }
