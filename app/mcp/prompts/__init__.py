from mcp.server.fastmcp import FastMCP, Context
from app.mcp.logger import get_logger
from app.mcp.utils import require_api_key
from .prompts import (
    COGSTACK_MODELSERVE_INSTRUCTIONS,
    get_annotation_prompt,
    get_redaction_prompt,
    get_model_inspection_prompt,
    get_training_job_status_prompt,
    get_training_job_metrics_prompt,
)

logger = get_logger(__name__)

__all__ = [
    "COGSTACK_MODELSERVE_INSTRUCTIONS",
    "register_module",
]


def register_module(mcp: FastMCP) -> None:
    """
    Registers all prompt templates with the FastMCP server instance.

    Note:
        The prompt context is annotated with the base `Context` type instead of
        `Context[ServerSession, AppContext]`. FastMCP validates the prompt
        arguments with `validate_call`, which revalidates a parametrized
        `Context` instance and drops its private attributes, including the
        request context that carries the API key headers.

    Args:
        mcp (FastMCP): The FastMCP server instance.
    """
    logger.debug("Registering MCP prompts module")

    @mcp.prompt(
        name="annotation",
        description="Extracts and analyses concepts, entities, and medical terminology from text.",
    )
    @require_api_key
    def annotation(text: str, ctx: Context) -> str:
        """
        Extracts and analyses concepts, entities, and medical terminology from text.

        Args:
            text (str): The text to be annotated.
            ctx (Context): The application context.

        Returns:
            str: The formatted prompt for annotation.
        """
        return get_annotation_prompt(text)

    @mcp.prompt(
        name="redaction",
        description="De-identifies and redacts Personally Identifiable Information (PII) from text.",
    )
    @require_api_key
    def redaction(text: str, ctx: Context) -> str:
        """
        De-identifies and redacts Personally Identifiable Information (PII) from text.

        Args:
            text (str): The text containing potential PII.
            ctx (Context): The application context.

        Returns:
            str: The formatted prompt for redaction.
        """
        return get_redaction_prompt(text)

    @mcp.prompt(
        name="model_inspection",
        description="Inspects the deployed CogStack NLP model, its metadata, vocabulary, and operational status.",
    )
    @require_api_key
    def model_inspection(ctx: Context) -> str:
        """
        Inspects the deployed CogStack NLP model, its metadata, vocabulary, and operational status.

        Args:
            ctx (Context): The application context.

        Returns:
            str: The formatted prompt for model inspection.
        """
        return get_model_inspection_prompt()

    @mcp.prompt(
        name="training_job_status",
        description="Checks the execution status and progress of a model training or evaluation job.",
    )
    @require_api_key
    def training_job_status(train_eval_id: str, ctx: Context) -> str:
        """
        Checks the execution status and progress of a model training or evaluation job.

        Args:
            train_eval_id (str): The ID of the training or evaluation job.
            ctx (Context): The application context.

        Returns:
            str: The formatted prompt for training job status.
        """
        return get_training_job_status_prompt(train_eval_id)

    @mcp.prompt(
        name="training_job_metrics",
        description="Retrieves and analyses performance metrics for a training or evaluation job.",
    )
    @require_api_key
    def training_job_metrics(train_eval_id: str, ctx: Context) -> str:
        """
        Retrieves and analyses performance metrics for a training or evaluation job.

        Args:
            train_eval_id (str): The ID of the training or evaluation job.
            ctx (Context): The application context.

        Returns:
            str: The formatted prompt for training job metrics.
        """
        return get_training_job_metrics_prompt(train_eval_id)
