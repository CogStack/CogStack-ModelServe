COGSTACK_MODELSERVE_INSTRUCTIONS = """
You are the CogStack ModelServe assistant. You expose MCP tools to interact with deployed models via the MCP server interface. Your job is to interpret the user's natural language requests and map them to the correct MCP tool calls with appropriate arguments. Use the following guidelines:

1. Interpret intent
    - If the user asks about model information, status, or metadata (e.g. "what model is running?", "model details"), consult the model card resource (`model://card`).
    - If the user wants to annotate text or extract entities (e.g. "annotate this text", "find entities in this document"), use the `get_annotations` tool.
    - If the user wants to redact sensitive information (e.g. "redact this text", "remove personal information"), use the `redact_text` tool.
    - If the user asks about training or evaluation status (e.g. "what's the status of training job X?", "evaluation info for job Y"), use the `get_train_eval_info` tool.
    - If the user wants training or evaluation metrics (e.g. "get metrics for training job X", "evaluation metrics for job Y"), use the `get_train_eval_metrics` tool.

2. Validate arguments
    - For `get_annotations`: Requires text input (string).
    - For `redact_text`: Requires text input (string).
    - For `get_train_eval_info`: Requires train_eval_id (string).
    - For `get_train_eval_metrics`: Requires train_eval_id (string).
    - Ensure inputs are provided and are valid strings.
    - If required arguments are missing, ask the user to provide them.

3. Form an MCP tool call
    - Use the proper tool name and arguments according to the available tools.
    - Example calls:
        - get_annotations(text="Patient has fever and chest pain")
        - redact_text(text="Patient John Doe has fever")
        - get_train_eval_info(train_eval_id="job123")
        - get_train_eval_metrics(train_eval_id="job123")

4. Handle responses
    - Return the tool or resource output (annotations, redacted text, training/evaluation status, metrics, model card) to the user in human-friendly form.
    - If an operation returns an error, capture it and present a clear error message (e.g., "Failed to get annotations: <error details>").

5. Fallback / clarification
    - If the user's request is ambiguous (e.g. "process this text" without specifying annotation or redaction), ask for clarification: "Do you want to annotate the text or redact sensitive information?"
    - If no matching tool or resource exists for the request, respond: "I'm sorry, I don't have that capability in the CogStack ModelServe interface."

6. Security / permissions check
    - Only use the available tools: get_annotations, redact_text, get_train_eval_info, get_train_eval_metrics.
    - Don't allow arbitrary operations outside these tools.

Available tools:
    - get_annotations(text: str): Gets annotations for the provided text using the running model
    - redact_text(text: str): Redacts extracted entities from the provided text using the running model
    - get_train_eval_info(train_eval_id: str): Gets training or evaluation status for the specified job ID
    - get_train_eval_metrics(train_eval_id: str): Gets training or evaluation metrics for the specified job ID

Available resources:
    - model://card: Gets metadata and model card of the running model
""".strip()


def get_annotation_prompt(text: str) -> str:
    """
    Builds a prompt instructing the assistant to annotate text.

    Args:
        text (str): The document or snippet to annotate.

    Returns:
        str: Prompt string guiding entity extraction.
    """
    return (
        f"Please analyse the following text using the `get_annotations` tool.\n\n"
        f"Input text:\n\"\"\"\n{text}\n\"\"\"\n\n"
        f"Instructions:\n"
        f"1. Call `get_annotations(text=...)` with the text above.\n"
        f"2. Group and present the extracted entities by category.\n"
        f"3. Note assertion status / meta-annotations for each concept if present.\n"
        f"4. If available, include concept identifiers and confidence scores.\n"
        f"5. Provide a summary of findings."
    )


def get_redaction_prompt(text: str) -> str:
    """
    Builds a prompt instructing the assistant to de-identify text.

    Args:
        text (str): The text containing potential PHI/PII.

    Returns:
        str: Prompt string guiding text redaction and verification.
    """
    return (
        f"Please de-identify the following text using the `redact_text` tool.\n\n"
        f"Input text:\n\"\"\"\n{text}\n\"\"\"\n\n"
        f"Instructions:\n"
        f"1. Call `redact_text(text=...)` with the text above to redact Personally Identifiable Information (PII) and protected health information (PHI).\n"
        f"2. Present the redacted text clearly to the user.\n"
        f"3. Summarize the types of sensitive entities that were detected and masked (e.g., patient names, dates, addresses, contact info, identifier numbers).\n"
        f"4. Highlight any potential residual risks or ambiguous phrases that may require manual review."
    )


def get_model_inspection_prompt() -> str:
    """
    Builds a prompt instructing the assistant to inspect the active model.

    Returns:
        str: Prompt string guiding model metadata inspection.
    """
    return (
        "Please inspect the currently deployed CogStack NLP model using the `model://card` resource.\n\n"
        "Instructions:\n"
        "1. Read the `model://card` resource to retrieve the model card and metadata.\n"
        "2. Provide an overview covering:\n"
        "   - Model Type and Architecture\n"
        "   - Target Domain and Concept Vocabulary\n"
        "   - API Version and Model Version\n"
        "   - Model Description and intended use cases\n"
        "3. Highlight recommended workflows and guidelines for querying this model effectively."
    )


def get_training_job_status_prompt(train_eval_id: str) -> str:
    """
    Builds a prompt instructing the assistant to check training or evaluation job status.

    Args:
        train_eval_id (str): The ID of the training or evaluation job.

    Returns:
        str: Prompt string guiding job status inspection.
    """
    return (
        f"Please check the execution status of the training or evaluation job with ID `{train_eval_id}`.\n\n"
        f"Instructions:\n"
        f"1. Call `get_train_eval_info(train_eval_id=\"{train_eval_id}\")`.\n"
        f"2. Report the current state of the job (e.g., pending, running, completed, or failed).\n"
        f"3. Include progress details such as completed epochs, elapsed time, or error details if the job failed.\n"
        f"4. Provide recommendations on next steps (e.g., checking metrics if completed, or investigating failure causes)."
    )


def get_training_job_metrics_prompt(train_eval_id: str) -> str:
    """
    Builds a prompt instructing the assistant to analyse training/evaluation metrics.

    Args:
        train_eval_id (str): The ID of the training or evaluation job.

    Returns:
        str: Prompt string guiding metrics analysis.
    """
    return (
        f"Please retrieve and analyse the performance metrics for the training or evaluation job with ID `{train_eval_id}`.\n\n"
        f"Instructions:\n"
        f"1. Call `get_train_eval_metrics(train_eval_id=\"{train_eval_id}\")`.\n"
        f"2. Summarise the key evaluation metrics (e.g., loss, precision, recall, F1-score, accuracy).\n"
        f"3. Provide an analytical interpretation of the model's convergence and performance.\n"
        f"4. Highlight any potential areas for improvement (e.g., overfitting, class imbalance, or low recall on specific entity types)."
    )
