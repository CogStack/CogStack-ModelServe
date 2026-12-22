"""cms-mcp-server"""

import os
import uvicorn
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Optional
from starlette.applications import Starlette
from starlette.routing import Mount
from starlette.middleware import Middleware
from mcp.server.fastmcp import FastMCP
from cms_client import (
    ApiClient,
    Configuration,
    MetadataApi,
    AnnotationsApi,
    RedactionApi,
    TrainingApi,
)
from app.mcp.domain import AppContext, TransportType
from app.mcp.tools import annotation, train_eval
from app.mcp import resources
from app.mcp import prompts
from app.mcp.oauth.oauth import OAuthManager
from app.mcp.oauth.middleware import OAuthMiddleware
from app.mcp.logger import get_logger

logger = get_logger(__name__)

# Global OAuth manager
oauth_manager: Optional[OAuthManager] = None


@asynccontextmanager
async def app_lifespan(app: FastMCP) -> AsyncIterator[AppContext]:
    """Application lifespan context manager"""
    configuration = Configuration(
        host=os.environ.get("CMS_BASE_URL", "http://127.0.0.1:8000")
    )
    configuration.access_token = os.environ.get("CMS_ACCESS_TOKEN", "")
    configuration.api_key["APIKeyCookie"] = os.environ.get("CMS_API_KEY", "Bearer")

    api_client = ApiClient(configuration)
    try:
        yield AppContext(
            metadata_api=MetadataApi(api_client),
            annotation_api=AnnotationsApi(api_client),
            redaction_api=RedactionApi(api_client),
            training_api=TrainingApi(api_client),
        )
    finally:
        pass  # api_client.close() is only required when using httpx.AsyncClient

def create_server() -> Starlette:
    """Create the main Starlette application with MCP and optional OAuth"""
    global oauth_manager

    host = os.environ.get("CMS_MCP_SERVER_HOST", "127.0.0.1")
    port = int(os.environ.get("CMS_MCP_SERVER_PORT", "8080"))

    mcp_server = FastMCP(
        "cms_mcp_server",
        prompts.COGSTACK_MODELSERVE_INSTRUCTIONS,
        lifespan=app_lifespan,
        host=host,
        port=port,
    )

    resources.register_module(mcp_server)
    annotation.register_module(mcp_server)
    train_eval.register_module(mcp_server)
    prompts.register_module(mcp_server)

    routes = []
    middleware = []
    oauth_enabled = os.environ.get("CMS_MCP_OAUTH_PROVIDER", "") != ""

    if oauth_enabled:
        try:
            base_url = f"http://{host}:{port}"
            oauth_manager = OAuthManager(base_url)
            oauth_routes = oauth_manager.create_oauth_routes()
            for route in oauth_routes:
                route_path = getattr(route, "path", str(route))
                route_methods = getattr(route, "methods", None)
                if route_methods:
                    logger.debug(f"Mounted OAuth route: {route_path} [{', '.join(sorted(route_methods))}]")
                else:
                    logger.debug(f"Mounted OAuth route: {route_path}")
            routes.extend(oauth_routes)

            middleware.append(
                Middleware(
                    OAuthMiddleware,
                    oauth_manager=oauth_manager,
                    public_paths=[
                        "/authorize",
                        "/favicon.png",
                        "/oauth/",
                        "/.well-known",
                        "/.well-known/",
                    ]
                )
            )

            logger.info("OAuth authentication enabled")
        except Exception as e:
            logger.error(f"Failed to setup OAuth: {e}")
            logger.warning("Server will run without OAuth authentication")

    if os.environ.get("CMS_MCP_TRANSPORT") == TransportType.SSE.value:
        routes.append(Mount("/", app=mcp_server.sse_app("")))
        logger.info(f"MCP SSE endpoint mounted at http://{host}:{port}/sse")
    elif os.environ.get("CMS_MCP_TRANSPORT") == TransportType.STREAMABLE_HTTP.value:
        # OAuth is not supported yet for HTTP transport
        logger.warning("OAuth disabled for HTTP transport due to FastMCP limitations")
        logger.info(f"MCP HTTP endpoint mounted at http://{host}:{port}/mcp")
        return mcp_server.streamable_http_app()
    elif os.environ.get("CMS_MCP_TRANSPORT") == TransportType.STDIO.value:
        logger.info("MCP running in STDIO mode")
        mcp_server.run(transport=TransportType.STDIO.value)
    else:
        raise ValueError(f"Unsupported transport type: {os.environ.get('CMS_MCP_TRANSPORT')}")

    app = Starlette(
        routes=routes,
        middleware=middleware,
    )

    return app

def main() -> None:
    host = os.environ.get("CMS_MCP_SERVER_HOST", "127.0.0.1")
    port = int(os.environ.get("CMS_MCP_SERVER_PORT", "8080"))

    app = create_server()

    if all([
        os.environ.get("CMS_MCP_OAUTH_PROVIDER", "") != "",
        os.environ.get("CMS_MCP_TRANSPORT") != TransportType.STREAMABLE_HTTP.value
    ]):
        logger.info(f"Please log in via OAuth: http://{host}:{port}/oauth/login")

    uvicorn.run(
        app,
        host=host,
        port=port,
        log_level=os.environ.get("FASTMCP_LOG_LEVEL", "info").lower(),
    )

server: FastMCP | None = None

if os.environ.get("CMS_MCP_DEV", "0") == "1":
    server = FastMCP(
        "cms_mcp_server",
        prompts.COGSTACK_MODELSERVE_INSTRUCTIONS,
        lifespan=app_lifespan,
        host=os.environ.get("CMS_MCP_SERVER_HOST", "127.0.0.1"),
        port=int(os.environ.get("CMS_MCP_SERVER_PORT", "8080")),
    )
    prompts.register_module(server)
    resources.register_module(server)
    annotation.register_module(server)
    train_eval.register_module(server)

if __name__ == "__main__":
    main()
