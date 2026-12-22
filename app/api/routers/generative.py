import json
import logging
import time
import uuid
import app.api.globals as cms_globals

from typing import Union, Iterable, AsyncGenerator, List, Optional, Dict, Any, cast, Callable
from typing_extensions import Annotated
from fastapi import APIRouter, Depends, Request, Body, Query
from fastapi.encoders import jsonable_encoder
from fastapi.responses import PlainTextResponse, StreamingResponse, JSONResponse, Response
from starlette.status import (
    HTTP_200_OK,
    HTTP_400_BAD_REQUEST,
    HTTP_500_INTERNAL_SERVER_ERROR,
    HTTP_404_NOT_FOUND,
)
from app.domain import (
    Tags,
    TagsGenerative,
    GenerationResult,
    OpenAIChatCompletionsRequest,
    OpenAIChatCompletionsResponse,
    OpenAICompletionsRequest,
    OpenAICompletionsResponse,
    OpenAIEmbeddingsRequest,
    OpenAIEmbeddingsResponse,
    OpenAIResponsesRequest,
    OpenAIResponsesResponse,
    OpenAIFunctionTool,
    OpenAIResponseFormat,
    OpenAIJsonSchemaWrapper,
    OpenAIExtraBody,
    PromptMessage,
    PromptRole,
    OllamaChatRequest,
    OllamaGenerateRequest,
    OllamaShowRequest,
    OllamaEmbedRequest,
    TokenizeRequest,
    OpenAIToolChoice,
)
from app.model_services.base import AbstractModelService
from app.utils import (
    get_settings,
    get_prompt_from_messages,
    get_default_chat_template,
    utilise_local_chat_template,
    dump_pydantic_object_to_dict,
    validate_json_mode_context,
    normalise_json_mode_output,
)
from app.api.utils import get_rate_limiter
from app.api.dependencies import validate_tracking_id
from app.management.prometheus_metrics import (
    cms_prompt_tokens,
    cms_completion_tokens,
    cms_total_tokens,
    cms_ttft_milliseconds,
    cms_tpot_milliseconds,
    cms_num_of_valid_tool_calls,
    cms_num_of_missing_tool_calls,
)
from app.exception import GenerationException, ClientException
from app.processors.constrained_decoder import ConstrainedDecoder
from app.processors.tool_parser import ToolParser
try:
    import xgrammar as xgr
except ImportError:
    xgr = None  # type: ignore[assignment]

try:
    from llguidance import LLMatcher
except ImportError:
    LLMatcher = None  # type: ignore[assignment,misc]


PATH_GENERATE = "/generate"
PATH_GENERATE_ASYNC = "/stream/generate"
PATH_TOKENIZE_TEXTS = "/tokenize"

# OpenAI-compatible endpoints
PATH_CHAT_COMPLETIONS = "/openai/v1/chat/completions"
PATH_COMPLETIONS = "/openai/v1/completions"
PATH_EMBEDDINGS = "/openai/v1/embeddings"
PATH_MODELS = "/openai/v1/models"
PATH_RESPONSES = "/openai/v1/responses"

# Ollama-compatible endpoints
PATH_OLLAMA_ROOT = "/ollama/"
PATH_OLLAMA_TAGS = "/ollama/api/tags"
PATH_OLLAMA_CHAT = "/ollama/api/chat"
PATH_OLLAMA_GENERATE = "/ollama/api/generate"
PATH_OLLAMA_SHOW = "/ollama/api/show"
PATH_OLLAMA_VERSION = "/ollama/api/version"
PATH_OLLAMA_EMBED = "/ollama/api/embed"

router = APIRouter()
tool_parser = ToolParser()
config = get_settings()
limiter = get_rate_limiter(config)
logger = logging.getLogger("cms")

assert cms_globals.props is not None, "Current active user dependency not injected"
assert cms_globals.model_service_dep is not None, "Model service dependency not injected"

@router.post(
    PATH_GENERATE,
    tags=[TagsGenerative.Generative],
    response_class=PlainTextResponse,
    dependencies=[Depends(cms_globals.props.current_active_user)],
    description="Generate text",
)
@limiter.limit(config.GENERATION_RATE_LIMIT)
def generate_text(
    request: Request,
    prompt: Annotated[str, Body(description="The prompt to be sent to the model", media_type="text/plain")],
    max_tokens: Annotated[int, Query(description="The maximum number of tokens to generate", gt=0)] = 2048,
    temperature: Annotated[float, Query(description="The temperature of the generated text", ge=0.0)] = 0.7,
    top_p: Annotated[float, Query(description="The Top-P value for nucleus sampling", ge=0.0, le=1.0)] = 0.9,
    stop_sequences: Annotated[List[str], Query(description="The list of sequences used to stop the generation")] = [],
    include_usage: Annotated[bool, Query(description="Whether to include token usage in the response")] = False,
    ensure_full_sentences: Annotated[bool, Query(description="Whether to generate full sentences only")] = False,
    chat_template: Annotated[Optional[str], Query(description="Override chat template for prompt formatting")] = None,
    tracking_id: Union[str, None] = Depends(validate_tracking_id),
    model_service: AbstractModelService = Depends(cms_globals.model_service_dep)
) -> PlainTextResponse:
    """
    Generates text based on the prompt provided.

    Args:
        request (Request): The request object.
        prompt (str): The prompt to be sent to the model.
        max_tokens (int): The maximum number of tokens to generate.
        temperature (float): The temperature of the generated text.
        top_p (float): The Top-P value for nucleus sampling.
        stop_sequences (List[str]): The list of sequences used to stop the generation.
        include_usage (bool): Whether to include token usage in the response.
        ensure_full_sentences (bool): Whether to generate full sentences only.
        chat_template  (Optional[str]): Override chat template name for prompt formatting.
        tracking_id (Union[str, None]): An optional tracking ID of the requested task.
        model_service (AbstractModelService): The model service dependency.

    Returns:
        PlainTextResponse: A response containing the generated text.
    """

    tracking_id = tracking_id or str(uuid.uuid4())

    if prompt:
        generation_result: GenerationResult = model_service.generate(
            _build_prompt_text(
                model_service,
                prompt,
                override_template=chat_template if chat_template else None,
            ),
            max_tokens=max_tokens,
            num_beams=config.DECODING_NUM_BEAMS,
            temperature=temperature,
            top_p=top_p,
            stop_sequences=stop_sequences,
            report_tokens=_build_report_tokens(PATH_GENERATE),
            ensure_full_sentences=ensure_full_sentences,
        )

        return PlainTextResponse(
            generation_result.text,
            headers={
                "x-cms-tracking-id": tracking_id,
                "x-cms-gen-prompt-token-num": str(generation_result.prompt_token_num),
                "x-cms-gen-completion-token-num": str(generation_result.completion_token_num),
                "x-cms-gen-total-token-num": (
                    str(generation_result.prompt_token_num + generation_result.completion_token_num)
                ),
                "x-cms-gen-tpot-ms": str(generation_result.tpot_ms),
            } if include_usage else {"x-cms-tracking-id": tracking_id},
            status_code=HTTP_200_OK,
        )
    else:
        return PlainTextResponse(
            _empty_prompt_error(),
            headers={"x-cms-tracking-id": tracking_id},
            status_code=HTTP_400_BAD_REQUEST,
        )


@router.post(
    PATH_TOKENIZE_TEXTS,
    tags=[Tags.Generative],
    dependencies=[Depends(cms_globals.props.current_active_user)],
    description="Tokenize text(s) into token IDs",
)
def tokenize_texts(
    request: Request,
    request_data: Annotated[TokenizeRequest, Body(description="Text(s) to tokenize", media_type="application/json")],
    tracking_id: Union[str, None] = Depends(validate_tracking_id),
    model_service: AbstractModelService = Depends(cms_globals.model_service_dep)
) -> JSONResponse:
    """
    Tokenizes text(s) into token IDs.

    Args:
        request (Request): The request object.
        request_data (TokenizeRequest): The request data containing text to tokenize.
        tracking_id (Union[str, None]): An optional tracking ID of the requested task.
        model_service (AbstractModelService): The model service dependency.

    Returns:
        JSONResponse: A response containing the token IDs.
    """

    tracking_id = tracking_id or str(uuid.uuid4())

    if not hasattr(model_service, "tokenize"):
        error_response = {
            "error": {
                "message": "Model does not support tokenization",
                "type": "invalid_request_error",
                "param": "model",
                "code": "operation_not_supported",
            }
        }
        return JSONResponse(
            content=error_response,
            status_code=HTTP_500_INTERNAL_SERVER_ERROR,
            headers={"x-cms-tracking-id": tracking_id},
        )

    try:
        tokens = model_service.tokenize(
            request_data.text,
            add_special_tokens=request_data.add_special_tokens,
            padding=request_data.padding,
        )
        return JSONResponse(
            content={"tokens": tokens},
            headers={"x-cms-tracking-id": tracking_id},
        )
    except Exception as e:
        logger.error("Failed to tokenize text", exc_info=e)
        error_response = {
            "error": {
                "message": f"Failed to tokenize text: {str(e)}",
                "type": "server_error",
                "code": "internal_error",
            }
        }
        return JSONResponse(
            content=error_response,
            status_code=HTTP_500_INTERNAL_SERVER_ERROR,
            headers={"x-cms-tracking-id": tracking_id},
        )

@router.post(
    PATH_GENERATE_ASYNC,
    tags=[TagsGenerative.Generative],
    response_class=StreamingResponse,
    dependencies=[Depends(cms_globals.props.current_active_user)],
    description="Generate a stream of texts",
)
@limiter.limit(config.GENERATION_RATE_LIMIT)
async def generate_text_stream(
    request: Request,
    prompt: Annotated[str, Body(description="The prompt to be sent to the model", media_type="text/plain")],
    max_tokens: Annotated[int, Query(description="The maximum number of tokens to generate", gt=0)] = 2048,
    temperature: Annotated[float, Query(description="The temperature of the generated text", ge=0.0)] = 0.7,
    top_p: Annotated[float, Query(description="The Top-P value for nucleus sampling", ge=0.0, le=1.0)] = 0.9,
    stop_sequences: Annotated[List[str], Query(description="The list of sequences used to stop the generation")] = [],
    include_usage: Annotated[bool, Query(description="Whether to include token usage in the response")] = False,
    ensure_full_sentences: Annotated[bool, Query(description="Whether to generate full sentences only")] = False,
    chat_template: Annotated[Optional[str], Query(description="Override chat template for prompt formatting")] = None,
    tracking_id: Union[str, None] = Depends(validate_tracking_id),
    model_service: AbstractModelService = Depends(cms_globals.model_service_dep)
) -> StreamingResponse:
    """
    Generates a stream of texts in near real-time.

    Args:
        request (Request): The request object.
        prompt (str): The prompt to be sent to the model.
        max_tokens (int): The maximum number of tokens to generate.
        temperature (float): The temperature of the generated text.
        top_p (float): The Top-P value for nucleus sampling.
        stop_sequences (List[str]): The list of sequences used to stop the generation.
        include_usage (bool): Whether to include token usage in the response.
        ensure_full_sentences (bool): Whether to generate full sentences only.
        chat_template (Optional[str]): Override chat template for prompt formatting.
        tracking_id (Union[str, None]): An optional tracking ID of the requested task.
        model_service (AbstractModelService): The model service dependency.

    Returns:
        StreamingResponse: A streaming response containing the text generated in near real-time.
    """

    tracking_id = tracking_id or str(uuid.uuid4())
    prompt = _build_prompt_text(
        model_service,
        prompt,
        override_template=chat_template if chat_template else None,
    )

    async def _stream(prompt: str) -> AsyncGenerator:
        async for generated in model_service.generate_async(
            prompt=prompt,
            max_tokens=max_tokens,
            num_beams=config.DECODING_NUM_BEAMS,
            temperature=temperature,
            top_p=top_p,
            stop_sequences=stop_sequences,
            report_tokens=_build_report_tokens(PATH_GENERATE_ASYNC),
            ensure_full_sentences=ensure_full_sentences,
        ):
            if isinstance(generated, GenerationResult):
                if include_usage:
                    yield (
                       "\n\n<cms_token_usage>"
                       f"Prompt tokens: {str(generated.prompt_token_num)}; "
                       f"Completion tokens: {str(generated.completion_token_num)}; "
                       f"Total tokens: {str(generated.prompt_token_num + generated.completion_token_num)}; "
                       f"TTFT in milliseconds: {str(generated.ttft_ms)}; "
                       f"TPOT in milliseconds: {str(generated.tpot_ms)}"
                       "</cms_token_usage>"
                    )
                if generated.timed_out:
                    yield (
                        "\n\n<cms_generation_timed_out>"
                        "Generation timed out before completion so the returned content may be partial."
                        "</cms_generation_timed_out>"
                    )
                continue
            yield generated

    if prompt:
        return StreamingResponse(
            _stream(prompt),
            media_type="text/event-stream",
            headers={"x-cms-tracking-id": tracking_id},
            status_code=HTTP_200_OK,
        )
    else:
        return StreamingResponse(
            _empty_prompt_error(),
            media_type="text/event-stream",
            headers={"x-cms-tracking-id": tracking_id},
            status_code=HTTP_400_BAD_REQUEST,
        )


@router.post(
    PATH_CHAT_COMPLETIONS,
    tags=[Tags.OpenAICompatible],
    response_model=None,
    dependencies=[Depends(cms_globals.props.current_active_user)],
    description="Generate chat response based on messages, similar to OpenAI's /v1/chat/completions",
)
@limiter.limit(config.GENERATION_RATE_LIMIT)
def generate_chat_completions(
    request: Request,
    request_data: Annotated[OpenAIChatCompletionsRequest, Body(
        description="OpenAI-like completion request", media_type="application/json"
    )],
    ensure_full_sentences: Annotated[bool, Query(description="Whether to generate full sentences only")] = False,
    chat_template: Annotated[Optional[str], Query(description="Override chat template for prompt formatting")] = None,
    tracking_id: Union[str, None] = Depends(validate_tracking_id),
    model_service: AbstractModelService = Depends(cms_globals.model_service_dep)
) -> Union[StreamingResponse, JSONResponse]:
    """
    Generates chat response based on messages, mimicking OpenAI's /v1/chat/completions endpoint.

    Args:
        request (Request): The request object.
        request_data (OpenAIChatRequest): The request data containing model, messages, stream, temperature, top_p, and stop_sequences.
        ensure_full_sentences (bool): Whether to generate full sentences only.
        chat_template (Optional[str]): Override chat template for prompt formatting.
        tracking_id (Union[str, None]): An optional tracking ID of the requested task.
        model_service (AbstractModelService): The model service dependency.

    Returns:
        StreamingResponse: A OpenAI-like response containing the text generated in near real-time.
        JSONResponse: A response containing an error message if the prompt messages are empty.
    """

    messages = _merge_adjacent_messages(_normalise_message_content(request_data.messages))

    if request_data.tool_choice == "none":
        tools_for_prompt = None
    else:
        tools = [dump_pydantic_object_to_dict(tool) for tool in request_data.tools] if request_data.tools else None
        tools_for_prompt = cast(Optional[List[Union[OpenAIFunctionTool, Dict[Any, Any]]]], tools)

    model = model_service.model_name if request_data.model != model_service.model_name else request_data.model
    stream = request_data.stream
    include_usage = request_data.stream_options.include_usage if request_data.stream_options else True
    max_tokens = request_data.max_tokens
    temperature = request_data.temperature
    top_p = request_data.top_p
    constraint_parser = _get_parser_for_openai_compatible(
        request_data.response_format,
        structured_outputs_regex=_extract_structured_outputs_regex(extra_body=request_data.extra_body),
        structured_outputs_choice=_extract_structured_outputs_choice(extra_body=request_data.extra_body),
        structured_outputs_grammar=_extract_structured_outputs_grammar(extra_body=request_data.extra_body),
        model_service=model_service,
    )
    validate_json_mode_context(
        response_format=request_data.response_format,
        messages=messages,
    )

    stop_sequences = _resolve_stop_sequences(request_data.stop)
    tracking_id = tracking_id or str(uuid.uuid4())
    _ensures_chat_template(model_service, chat_template)

    if not messages:
        error_response = {
            "error": {
                "message": "No prompt messages provided",
                "type": "invalid_request_error",
                "param": "messages",
                "code": "missing_field",
            }
        }
        return JSONResponse(
            content=error_response,
            status_code=HTTP_400_BAD_REQUEST,
            headers={"x-cms-tracking-id": tracking_id},
        )

    async def _stream(
        prompt: str,
        max_tokens: int,
        temperature: float,
        top_p: float,
        stop_sequences: List[str],
        ensure_full_sentences: bool,
        prefix_prompt: Optional[str],
    ) -> AsyncGenerator:
        content_chunk: Dict[str, Any] = {
            "id": tracking_id,
            "object": "chat.completion.chunk",
            "choices": [{"delta": {"role": PromptRole.ASSISTANT.value}}],
        }
        yield f"data: {json.dumps(content_chunk)}\n\n"
        assert hasattr(model_service, "tokenizer"), "Model service doesn't have a tokenizer"
        has_sent_finish_reason = False
        usage_data = None
        text_buffer = ""
        emitted_tool_call_count = 0
        tool_call_emitted = False
        try:
            async for generated in model_service.generate_async(
                prompt,
                max_tokens=max_tokens,
                num_beams=config.DECODING_NUM_BEAMS,
                temperature=temperature,
                top_p=top_p,
                stop_sequences=stop_sequences,
                report_tokens=_build_report_tokens(PATH_CHAT_COMPLETIONS),
                ensure_full_sentences=ensure_full_sentences,
                constraint_parser=constraint_parser,
                prefix_prompt=prefix_prompt,
            ):
                if isinstance(generated, GenerationResult):
                    if include_usage:
                        usage_data = {
                            "prompt_tokens": generated.prompt_token_num,
                            "completion_tokens": generated.completion_token_num,
                            "total_tokens": generated.prompt_token_num + generated.completion_token_num,
                            "prompt_tokens_details": {"cached_tokens": generated.reused_token_num},
                        }
                    if generated.timed_out:
                        finish_chunk = {
                            "id": tracking_id,
                            "object": "chat.completion.chunk",
                            "choices": [{"index": 0, "delta": {}, "finish_reason": "length"}]
                        }
                        yield f"data: {json.dumps(finish_chunk)}\n\n"
                        error_data = {
                            "error": {
                                "message": "Generation timed out before completion and the returned content may be partial.",
                                "type": "generation_error",
                            }
                        }
                        yield f"data: {json.dumps(error_data)}\n\n"
                        has_sent_finish_reason = True
                    continue
                if tools_for_prompt:
                    text_buffer += generated
                    new_tool_calls, emitted_tool_call_count = tool_parser.extract_tool_calls_streaming(
                        text_buffer,
                        emitted_count=emitted_tool_call_count,
                        eos_token=model_service.tokenizer.eos_token,
                    )
                    first_tool_call_index = emitted_tool_call_count - len(new_tool_calls)
                    for tool_call_index, tool_call in enumerate(new_tool_calls, start=first_tool_call_index):
                        tool_call_emitted = True
                        cms_num_of_valid_tool_calls.labels(handler=PATH_CHAT_COMPLETIONS).inc()
                        tool_call_chunk = {
                            "id": tracking_id,
                            "object": "chat.completion.chunk",
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": {
                                        "tool_calls": [
                                            {
                                                "index": tool_call_index,
                                                **tool_call,
                                            }
                                        ]
                                    },
                                }
                            ],
                        }
                        yield f"data: {json.dumps(tool_call_chunk)}\n\n"
                    continue
                content_chunk = {
                    "id": tracking_id,
                    "object": "chat.completion.chunk",
                    "choices": [
                        {
                            "delta": {"content": generated}
                        }
                    ],
                }
                yield f"data: {json.dumps(content_chunk)}\n\n"
            if not has_sent_finish_reason:
                if tool_call_emitted:
                    finish_reason = "tool_calls"
                else:
                    if tools_for_prompt:
                        cms_num_of_missing_tool_calls.labels(handler=PATH_CHAT_COMPLETIONS).inc()
                        content_chunk = {
                            "id": tracking_id,
                            "object": "chat.completion.chunk",
                            "choices": [
                                {
                                    "delta": {"content": text_buffer}
                                }
                            ],
                        }
                        yield f"data: {json.dumps(content_chunk)}\n\n"
                    finish_reason = "stop"
                finish_chunk = {
                    "id": tracking_id,
                    "object": "chat.completion.chunk",
                    "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}]
                }
                yield f"data: {json.dumps(finish_chunk)}\n\n"
            if include_usage and usage_data:
                usage_chunk: Dict[str, Any] = {
                    "id": tracking_id,
                    "object": "chat.completion.chunk",
                    "choices": [],
                    "usage": usage_data
                }
                yield f"data: {json.dumps(usage_chunk)}\n\n"
        except GenerationException as e:
            logger.error("Streaming chat generation failed for tracking_id=%s", tracking_id, exc_info=e)
            error_data = {
                "error": {
                    "message": str(e),
                    "type": "generation_error",
                }
            }
            yield f"data: {json.dumps(error_data)}\n\n"
        yield "data: [DONE]\n\n"

    assert hasattr(model_service, "tokenizer"), "Model service doesn't have a tokenizer"
    prompt = get_prompt_from_messages(
        tokenizer=model_service.tokenizer,
        messages=messages,
        tools=tools_for_prompt,
    )
    prefix_prompt = None
    if messages and messages[0].role == PromptRole.SYSTEM:
        prefix_prompt = get_prompt_from_messages(
            tokenizer=model_service.tokenizer,
            messages=[messages[0]],
            tools=tools_for_prompt,
            add_generation_prompt=False,
        )
    if stream:
        return StreamingResponse(
            _stream(
                prompt=prompt,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                stop_sequences=stop_sequences or [],
                ensure_full_sentences=ensure_full_sentences,
                prefix_prompt=prefix_prompt,
            ),
            media_type="text/event-stream",
            headers={"x-cms-tracking-id": tracking_id},
        )
    else:
        generation_result = model_service.generate(
            prompt,
            max_tokens=max_tokens,
            num_beams=config.DECODING_NUM_BEAMS,
            temperature=temperature,
            top_p=top_p,
            stop_sequences=stop_sequences or [],
            report_tokens=_build_report_tokens(PATH_CHAT_COMPLETIONS),
            ensure_full_sentences=ensure_full_sentences,
            constraint_parser=constraint_parser,
            prefix_prompt=prefix_prompt,
        )
        tool_calls = tool_parser.extract_tool_calls(
            generation_result.text_raw, eos_token=model_service.tokenizer.eos_token
        ) if tools_for_prompt else []
        if tool_calls:
            cms_num_of_valid_tool_calls.labels(handler=PATH_CHAT_COMPLETIONS).inc()
            choices = [
                {
                    "index": 0,
                    "message": {
                        "role": PromptRole.ASSISTANT.value,
                        "content": "",
                        "tool_calls": tool_calls,
                    },
                    "finish_reason": "tool_calls",
                }
            ]
        else:
            if tools_for_prompt:
                cms_num_of_missing_tool_calls.labels(handler=PATH_CHAT_COMPLETIONS).inc()
            content_text = normalise_json_mode_output(
                text=generation_result.text,
                response_format=request_data.response_format,
            )
            choices = [
                {
                    "index": 0,
                    "message": PromptMessage(
                        role=PromptRole.ASSISTANT,
                        content=content_text,
                    ),
                    "finish_reason": "stop",
                }
            ]

        completion = OpenAIChatCompletionsResponse(
            id=tracking_id,
            object="chat.completion",
            created=int(time.time()),
            model=model,
            choices=choices,
            usage={
                "prompt_tokens": generation_result.prompt_token_num,
                "completion_tokens": generation_result.completion_token_num,
                "total_tokens": generation_result.prompt_token_num + generation_result.completion_token_num,
                "prompt_tokens_details": {"cached_tokens": generation_result.reused_token_num},
            } if include_usage else None,
        )
        return JSONResponse(content=jsonable_encoder(completion), headers={"x-cms-tracking-id": tracking_id})


@router.post(
    PATH_COMPLETIONS,
    tags=[Tags.OpenAICompatible],
    response_model=None,
    dependencies=[Depends(cms_globals.props.current_active_user)],
    description="Generate completion based on prompt, similar to OpenAI's /v1/completions",
)
@limiter.limit(config.GENERATION_RATE_LIMIT)
def generate_text_completions(
    request: Request,
    request_data: Annotated[OpenAICompletionsRequest, Body(
        description="OpenAI-like completion request", media_type="application/json"
    )],
    ensure_full_sentences: Annotated[bool, Query(description="Whether to generate full sentences only")] = False,
    chat_template: Annotated[Optional[str], Query(description="Override chat template for prompt formatting")] = None,
    tracking_id: Union[str, None] = Depends(validate_tracking_id),
    model_service: AbstractModelService = Depends(cms_globals.model_service_dep)
) -> Union[StreamingResponse, JSONResponse]:
    """
    Generates completion response based on prompt, mimicking OpenAI's /v1/completions endpoint.

    Args:
        request (Request): The request object.
        request_data (OpenAICompletionsRequest): The request data containing model, prompt, stream, temperature, top_p, and stop.
        ensure_full_sentences (bool): Whether to generate full sentences only.
        chat_template (Optional[str]): Override chat template for prompt formatting
        tracking_id (Union[str, None]): An optional tracking ID of the requested task.
        model_service (AbstractModelService): The model service dependency.

    Returns:
        StreamingResponse: An OpenAI-like streaming response.
        JSONResponse: A response containing the generated text or an error message.
    """

    tracking_id = tracking_id or str(uuid.uuid4())
    model = model_service.model_name if request_data.model != model_service.model_name else request_data.model
    stream = request_data.stream
    include_usage = request_data.stream_options.include_usage if request_data.stream_options else True
    max_tokens = request_data.max_tokens
    temperature = request_data.temperature
    top_p = request_data.top_p

    stop_sequences = _resolve_stop_sequences(request_data.stop)

    if isinstance(request_data.prompt, str):
        prompt = request_data.prompt
    else:
        prompt = "\n".join(request_data.prompt)

    if not prompt:
        error_response = {
            "error": {
                "message": "No prompt provided",
                "type": "invalid_request_error",
                "param": "prompt",
                "code": "missing_field",
            }
        }
        return JSONResponse(
            content=error_response,
            status_code=HTTP_400_BAD_REQUEST,
            headers={"x-cms-tracking-id": tracking_id},
        )

    async def _stream(
        prompt: str,
        max_tokens: int,
        temperature: float,
        top_p: float,
        stop_sequences: List[str],
        ensure_full_sentences: bool,
    ) -> AsyncGenerator:
        data: Dict[str, Any] = {
            "id": tracking_id,
            "object": "text_completion",
            "choices": [{"text": "", "index": 0, "logprobs": None, "finish_reason": None}],
        }
        yield f"data: {json.dumps(data)}\n\n"
        try:
            async for generated in model_service.generate_async(
                prompt,
                max_tokens=max_tokens,
                num_beams=config.DECODING_NUM_BEAMS,
                temperature=temperature,
                top_p=top_p,
                stop_sequences=stop_sequences,
                report_tokens=_build_report_tokens(PATH_COMPLETIONS),
                ensure_full_sentences=ensure_full_sentences,
            ):
                if isinstance(generated, GenerationResult):
                    if include_usage:
                        usage_data = {
                            "usage": {
                                "prompt_tokens": generated.prompt_token_num,
                                "completion_tokens": generated.completion_token_num,
                                "total_tokens": generated.prompt_token_num + generated.completion_token_num,
                            }
                        }
                        yield f"data: {json.dumps(usage_data)}\n\n"
                    continue
                completion_data = {
                    "object": "text_completion",
                    "choices": [
                        {
                            "text": generated,
                            "index": 0,
                            "logprobs": None,
                            "finish_reason": None,
                        }
                    ],
                }
                yield f"data: {json.dumps(completion_data)}\n\n"
        except GenerationException as e:
            logger.error("Streaming completion generation failed for tracking_id=%s", tracking_id, exc_info=e)
            error_data = {
                "error": {
                    "message": str(e),
                    "type": "generation_error",
                }
            }
            yield f"data: {json.dumps(error_data)}\n\n"
        yield "data: [DONE]\n\n"

    prompt = _build_prompt_text(
        model_service,
        prompt,
        override_template=chat_template if chat_template else None,
    )
    if stream:
        return StreamingResponse(
            _stream(prompt, max_tokens, temperature, top_p, stop_sequences, ensure_full_sentences),
            media_type="text/event-stream",
            headers={"x-cms-tracking-id": tracking_id},
        )
    else:
        generation_result = model_service.generate(
            prompt,
            max_tokens=max_tokens,
            num_beams=config.DECODING_NUM_BEAMS,
            temperature=temperature,
            top_p=top_p,
            stop_sequences=stop_sequences,
            report_tokens=_build_report_tokens(PATH_COMPLETIONS),
            ensure_full_sentences=ensure_full_sentences,
        )

        completion = OpenAICompletionsResponse(
            id=tracking_id,
            object="text_completion",
            created=int(time.time()),
            model=model,
            choices=[
                {
                    "index": 0,
                    "text": generation_result.text,
                    "logprobs": None,
                    "finish_reason": "stop",
                }
            ],
            usage={
                "prompt_tokens": generation_result.prompt_token_num,
                "completion_tokens": generation_result.completion_token_num,
                "total_tokens": generation_result.prompt_token_num + generation_result.completion_token_num,
            } if include_usage else None,
        )
        return JSONResponse(content=jsonable_encoder(completion), headers={"x-cms-tracking-id": tracking_id})

@router.post(
    PATH_RESPONSES,
    tags=[Tags.OpenAICompatible],
    response_model=None,
    dependencies=[Depends(cms_globals.props.current_active_user)],
    description="Generate response based on input and instructions, mimicking OpenAI's /v1/responses",
)
@limiter.limit(config.GENERATION_RATE_LIMIT)
def generate_responses(
    request: Request,
    request_data: Annotated[OpenAIResponsesRequest, Body(
        description="OpenAI Responses request", media_type="application/json"
    )],
    ensure_full_sentences: Annotated[bool, Query(description="Whether to generate full sentences only")] = False,
    chat_template: Annotated[Optional[str], Query(description="Override chat template for prompt formatting")] = None,
    tracking_id: Union[str, None] = Depends(validate_tracking_id),
    model_service: AbstractModelService = Depends(cms_globals.model_service_dep)
) -> Union[StreamingResponse, JSONResponse]:
    """
    Generates response based on input, mimicking OpenAI's /v1/responses endpoint.
    """

    if isinstance(request_data.input, str):
        messages = [PromptMessage(role=PromptRole.USER, content=request_data.input)]
    else:
        messages = request_data.input

    if request_data.instructions:
        messages.insert(0, PromptMessage(role=PromptRole.SYSTEM, content=request_data.instructions))

    messages = _merge_adjacent_messages(_normalise_message_content(messages))
    if request_data.tool_choice == "none":
        tools_for_prompt = None
    elif request_data.tools:
        tools_for_prompt = [
            {
                "type": tool.type,
                "function": {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.parameters
                }
            }
            for tool in request_data.tools
        ]
    else:
        tools_for_prompt = None

    model = model_service.model_name if request_data.model != model_service.model_name else request_data.model
    stream = request_data.stream
    include_usage = request_data.stream_options.include_usage if request_data.stream_options else True
    max_tokens = request_data.max_tokens
    temperature = request_data.temperature
    top_p = request_data.top_p
    response_format = None
    if hasattr(request_data, "text") and request_data.text and request_data.text.format:
        text_format = request_data.text.format
        if text_format.type == "json_schema":
            response_format = OpenAIResponseFormat(
                type="json_schema",
                json_schema=OpenAIJsonSchemaWrapper(
                    name=text_format.name,
                    schema=text_format.schema_  # type: ignore
                )
            )
        elif text_format.type == "json_object":
            response_format = OpenAIResponseFormat(type="json_object")
        else:
            raise ClientException(
                "Unsupported response_format type; only 'json_object' and 'json_schema' are supported"
            )

    constraint_parser = _get_parser_for_openai_compatible(
        response_format,
        structured_outputs_regex=_extract_structured_outputs_regex(extra_body=request_data.extra_body),
        structured_outputs_grammar=_extract_structured_outputs_grammar(extra_body=request_data.extra_body),
        structured_outputs_choice=_extract_structured_outputs_choice(extra_body=request_data.extra_body),
        model_service=model_service,
    )

    stop_sequences = _resolve_stop_sequences(request_data.stop)
    tracking_id = tracking_id or str(uuid.uuid4())
    _ensures_chat_template(model_service, chat_template)

    if not messages:
        error_response = {
            "error": {
                "message": "No prompt messages provided",
                "type": "invalid_request_error",
                "param": "input",
                "code": "missing_field",
            }
        }
        return JSONResponse(
            content=error_response,
            status_code=HTTP_400_BAD_REQUEST,
            headers={"x-cms-tracking-id": tracking_id},
        )

    async def _stream(
        prompt: str,
        max_tokens: int,
        temperature: float,
        top_p: float,
        stop_sequences: List[str],
        ensure_full_sentences: bool,
        prefix_prompt: Optional[str],
    ) -> AsyncGenerator:
        response_obj: Dict[str, Any] = {
            "id": tracking_id,
            "object": "response",
            "created_at": int(time.time()),
            "model": model,
            "output": [
                {
                    "type": "message",
                    "id": tracking_id,
                    "role": PromptRole.ASSISTANT.value,
                    "content": [{"type": "text", "text": ""}],
                    "status": "in_progress",
                }
            ],
            "parallel_tool_calls": False,
            "tool_choice": (
                request_data.tool_choice.model_dump()
                if isinstance(request_data.tool_choice, OpenAIToolChoice) else request_data.tool_choice
            ),
            "tools": tools_for_prompt or [],
        }

        sequence_number = 0

        created_data = {
            "type": "response.created",
            "response": response_obj,
            "sequence_number": sequence_number,
        }
        yield (
            f"event: response.created\n"
            f"data: {json.dumps(created_data)}\n\n"
        )
        sequence_number += 1

        in_progress_data = {
            "type": "response.in_progress",
            "response": response_obj,
            "sequence_number": sequence_number,
        }
        yield (
            f"event: response.in_progress\n"
            f"data: {json.dumps(in_progress_data)}\n\n"
        )
        sequence_number += 1

        text_buffer = ""
        emitted_tool_call_count = 0
        emitted_tool_calls: List[Dict[str, Any]] = []
        tool_call_emitted = False
        has_sent_finish_reason = False
        usage_data = None
        timed_out = False
        try:
            async for generated in model_service.generate_async(
                prompt,
                max_tokens=max_tokens,
                num_beams=config.DECODING_NUM_BEAMS,
                temperature=temperature,
                top_p=top_p,
                stop_sequences=stop_sequences,
                report_tokens=_build_report_tokens(PATH_RESPONSES),
                ensure_full_sentences=ensure_full_sentences,
                constraint_parser=constraint_parser,
                prefix_prompt=prefix_prompt,
            ):
                if isinstance(generated, GenerationResult):
                    if include_usage:
                        usage_data = {
                            "input_tokens": generated.prompt_token_num,
                            "output_tokens": generated.completion_token_num,
                            "total_tokens": generated.prompt_token_num + generated.completion_token_num,
                            "cached_tokens": generated.reused_token_num,
                        }
                    if generated.timed_out:
                        timed_out = True
                    continue
                text_buffer += generated
                if tools_for_prompt:
                    new_tool_calls, emitted_tool_call_count = tool_parser.extract_tool_calls_streaming(
                        text_buffer,
                        emitted_count=emitted_tool_call_count,
                        eos_token=model_service.tokenizer.eos_token,    # type: ignore
                    )
                    first_tool_call_index = emitted_tool_call_count - len(new_tool_calls)
                    for tool_call_index, tool_call in enumerate(new_tool_calls, start=first_tool_call_index):
                        tool_call_emitted = True
                        cms_num_of_valid_tool_calls.labels(handler=PATH_RESPONSES).inc()
                        response_tool_call = {
                            "id": tool_call["id"],
                            "type": "function_call",
                            "call_id": tool_call["id"],
                            "name": tool_call["function"]["name"],
                            "arguments": tool_call["function"]["arguments"],
                            "status": "completed",
                        }
                        emitted_tool_calls.append(response_tool_call)
                        output_item_done_data = {
                            "type": "response.output_item.done",
                            "output_index": tool_call_index,
                            "item": response_tool_call,
                            "sequence_number": sequence_number,
                        }
                        yield (
                            f"event: response.output_item.done\n"
                            f"data: {json.dumps(output_item_done_data)}\n\n"
                        )
                        sequence_number += 1
                    continue
                output_text_delta_data = {
                    "type": "response.output_text.delta",
                    "delta": generated,
                    "output_index": 0,
                    "content_index": 0,
                    "item_id": tracking_id,
                    "sequence_number": sequence_number,
                    "logprobs": []
                }
                yield (
                    f"event: response.output_text.delta\n"
                    f"data: {json.dumps(output_text_delta_data)}\n\n"
                )
                sequence_number += 1
            if not has_sent_finish_reason:
                if tool_call_emitted:
                    final_output = emitted_tool_calls
                else:
                    if tools_for_prompt:
                        cms_num_of_missing_tool_calls.labels(handler=PATH_RESPONSES).inc()
                    final_output = [
                        {
                            "type": "message",
                            "id": tracking_id,
                            "role": PromptRole.ASSISTANT.value,
                            "content": [{"type": "text", "text": text_buffer, "annotations": []}],    # type: ignore
                            "status": "completed",
                        }
                    ]
                    output_text_done_data = {
                        "type": "response.output_text.done",
                        "text": text_buffer,
                        "output_index": 0,
                        "content_index": 0,
                        "item_id": tracking_id,
                        "sequence_number": sequence_number,
                        "logprobs": [],
                    }

                    yield (
                        f"event: response.output_text.done\n"
                        f"data: {json.dumps(output_text_done_data)}\n\n"
                    )
                    sequence_number += 1

                response_obj["output"] = final_output
                if timed_out:
                    if tool_call_emitted:
                        pass
                    else:
                        response_obj["output"][0]["status"] = "incomplete"
                        response_obj["output"][0]["content"][0]["text"] = text_buffer
                    error_data = {
                        "error": {
                            "message": "Generation timed out before completion and the returned content may be partial.",
                            "type": "generation_error",
                        }
                    }
                    failed_data = {
                        "type": "response.failed",
                        "response": response_obj,
                        "sequence_number": sequence_number,
                    }
                    yield (
                        f"event: response.failed\n"
                        f"data: {json.dumps(failed_data)}\n\n"
                    )
                    sequence_number += 1
                    response_obj["error"] = error_data["error"]
                    if include_usage and usage_data:
                        response_obj["usage"] = {
                            "input_tokens": usage_data["input_tokens"],
                            "output_tokens": usage_data["output_tokens"],
                            "total_tokens": usage_data["total_tokens"],
                            "input_tokens_details": {"cached_tokens": usage_data["cached_tokens"]},
                            "output_tokens_details": {"reasoning_tokens": 0},
                        }

                completed_data = {
                    "type": "response.completed",
                    "response": response_obj,
                    "sequence_number": sequence_number,
                }
                yield (
                    f"event: response.completed\n"
                    f"data: {json.dumps(completed_data)}\n\n"
                )
                sequence_number += 1
        except GenerationException as e:
            logger.error("Streaming response generation failed for tracking_id=%s", tracking_id, exc_info=e)
            error_response_obj = dict(response_obj)
            error_response_obj["output"] = [
                {
                    "type": "message",
                    "id": tracking_id,
                    "role": PromptRole.ASSISTANT.value,
                    "content": "",
                    "status": "incomplete",
                }
            ]
            failed_data = {
                "type": "response.failed",
                "response": error_response_obj,
                "sequence_number": sequence_number,
            }
            yield (
                f"event: response.failed\n"
                f"data: {json.dumps(failed_data)}\n\n"
            )
            sequence_number += 1
            completed_data = {
                "type": "response.completed",
                "response": error_response_obj,
                "sequence_number": sequence_number,
            }
            yield (
                f"event: response.completed\n"
                f"data: {json.dumps(completed_data)}\n\n"
            )
            sequence_number += 1
        yield "data: [DONE]\n\n"

    assert hasattr(model_service, "tokenizer"), "Model service doesn't have a tokenizer"
    prompt = get_prompt_from_messages(
        tokenizer=model_service.tokenizer,
        messages=messages,
        tools=tools_for_prompt, # type: ignore
    )
    prefix_prompt = None
    if messages and messages[0].role == PromptRole.SYSTEM:
        prefix_prompt = get_prompt_from_messages(
            tokenizer=model_service.tokenizer,
            messages=[messages[0]],
            tools=tools_for_prompt, # type: ignore
            add_generation_prompt=False,
        )
    if stream:
        return StreamingResponse(
            _stream(
                prompt=prompt,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                stop_sequences=stop_sequences or [],
                ensure_full_sentences=ensure_full_sentences,
                prefix_prompt=prefix_prompt,
            ),
            media_type="text/event-stream",
            headers={"x-cms-tracking-id": tracking_id},
        )
    else:
        generation_result = model_service.generate(
            prompt,
            max_tokens=max_tokens,
            num_beams=config.DECODING_NUM_BEAMS,
            temperature=temperature,
            top_p=top_p,
            stop_sequences=stop_sequences or [],
            report_tokens=_build_report_tokens(PATH_RESPONSES),
            ensure_full_sentences=ensure_full_sentences,
            constraint_parser=constraint_parser,
            prefix_prompt=prefix_prompt,
        )
        tool_calls = tool_parser.extract_tool_calls(
            generation_result.text_raw, eos_token=model_service.tokenizer.eos_token
        ) if tools_for_prompt else []
        if tool_calls:
            cms_num_of_valid_tool_calls.labels(handler=PATH_RESPONSES).inc()
            responses_tool_calls = [
                {
                    "id": tool_call["id"],
                    "type": "function",
                    "name": tool_call["function"]["name"],
                    "arguments": tool_call["function"]["arguments"],
                }
                for tool_call in tool_calls
            ]
            output = [
                {
                    "type": "message",
                    "role": PromptRole.ASSISTANT.value,
                    "content": "",
                    "tool_calls": responses_tool_calls,
                    "finish_reason": "tool_calls",
                }
            ]
        else:
            if tools_for_prompt:
                cms_num_of_missing_tool_calls.labels(handler=PATH_RESPONSES).inc()
            output = [
                {
                    "type": "message",
                    "role": PromptRole.ASSISTANT.value,
                    "content": [{"type": "text", "text": generation_result.text}],
                    "finish_reason": "stop",
                }
            ]

        completion = OpenAIResponsesResponse(
            id=tracking_id,
            object="response",
            created=int(time.time()),
            model=model,
            output=output,
            usage={
                "input_tokens": generation_result.prompt_token_num,
                "output_tokens": generation_result.completion_token_num,
                "total_tokens": generation_result.prompt_token_num + generation_result.completion_token_num,
                "input_tokens_details": {"cached_tokens": generation_result.reused_token_num},
                "output_tokens_details": {"reasoning_tokens": 0},
            } if include_usage else None,
        )
        return JSONResponse(content=jsonable_encoder(completion), headers={"x-cms-tracking-id": tracking_id})


@router.post(
    PATH_EMBEDDINGS,
    tags=[Tags.OpenAICompatible],
    response_model=None,
    dependencies=[Depends(cms_globals.props.current_active_user)],
    description="Create embeddings based on text(s), similar to OpenAI's /v1/embeddings endpoint",
)
def embed_texts(
    request: Request,
    request_data: Annotated[OpenAIEmbeddingsRequest, Body(
        description="Text(s) or token IDs to be embedded", media_type="application/json"
    )],
    tracking_id: Union[str, None] = Depends(validate_tracking_id),
    model_service: AbstractModelService = Depends(cms_globals.model_service_dep)
) -> JSONResponse:
    """
    Embeds text or a list of texts or token IDs or a list of token IDs, mimicking OpenAI's /v1/embeddings endpoint.

    Args:
        request (Request): The request object.
        request_data (OpenAIEmbeddingsRequest): The request data containing model and input text(s) or token IDs.
        tracking_id (Union[str, None]): An optional tracking ID of the requested task.
        model_service (AbstractModelService): The model service dependency.

    Returns:
        JSONResponse: A response containing the embeddings of the text(s) or token IDs.
    """
    tracking_id = tracking_id or str(uuid.uuid4())

    if not hasattr(model_service, "create_embeddings"):
        error_response = {
            "error": {
                "message": "Model does not support embeddings",
                "type": "invalid_request_error",
                "param": "model",
                "code": "operation_not_supported",
            }
        }
        return JSONResponse(
            content=error_response,
            status_code=HTTP_500_INTERNAL_SERVER_ERROR,
            headers={"x-cms-tracking-id": tracking_id},
        )

    input_text = request_data.input
    model = model_service.model_name if request_data.model != model_service.model_name else request_data.model

    if isinstance(input_text, str):
        input_texts = [input_text]
    elif isinstance(input_text, list) and input_text and all(isinstance(t, int) for t in input_text):
        input_texts = [input_text]  # type: ignore
    else:
        input_texts = input_text    # type: ignore

    try:
        embeddings_data = []

        for i, embedding in enumerate(model_service.create_embeddings(input_texts)):
            embeddings_data.append({
                "object": "embedding",
                "embedding": embedding,
                "index": i,
            })

        response = OpenAIEmbeddingsResponse(object="list", data=embeddings_data, model=model)

        return JSONResponse(
            content=jsonable_encoder(response),
            headers={"x-cms-tracking-id": tracking_id},
        )

    except Exception as e:
        logger.error("Failed to create embeddings")
        logger.exception(e)
        error_response = {
            "error": {
                "message": f"Failed to create embeddings: {str(e)}",
                "type": "server_error",
                "code": "internal_error",
            }
        }
        return JSONResponse(
            content=error_response,
            status_code=HTTP_500_INTERNAL_SERVER_ERROR,
            headers={"x-cms-tracking-id": tracking_id},
        )


@router.get(
    PATH_MODELS,
    tags=[Tags.OpenAICompatible],
    dependencies=[Depends(cms_globals.props.current_active_user)],
    description="List available models, similar to OpenAI's /v1/models endpoint",
)
async def list_models(
    request: Request,
    model_service: AbstractModelService = Depends(cms_globals.model_service_dep)
) -> JSONResponse:
    """
    Lists all available models, mimicking OpenAI's /v1/models endpoint.

    Args:
        model_service (AbstractModelService): The model service dependency.

    Returns:
        JSONResponse: A response containing the list of models.
    """
    response = {
        "object": "list",
        "data": [
            {
                "id": model_service.model_name.replace(" ", "_"),
                "object": "model",
                "created": 0,
                "owned_by": "cms",
            }
        ],
    }
    return JSONResponse(content=response)


@router.get(
    PATH_MODELS + "/{model_name}",
    tags=[Tags.OpenAICompatible],
    dependencies=[Depends(cms_globals.props.current_active_user)],
    description="Get a specific model, similar to OpenAI's /v1/models/{model_id} endpoint",
)
async def get_model(
    request: Request,
    model_name: str,
    model_service: AbstractModelService = Depends(cms_globals.model_service_dep)
) -> JSONResponse:
    """
    Gets a specific model by ID, mimicking OpenAI's /v1/models/{model_id} endpoint.

    Args:
        model_name (str): The model name to retrieve.
        model_service (AbstractModelService): The model service dependency.

    Returns:
        JSONResponse: A response containing the model details.
    """
    if model_name != model_service.model_name.replace(" ", "_"):
        error_response = {
            "error": {
                "message": f"The model `{model_name}` does not exist",
                "type": "invalid_request_error",
                "param": None,
                "code": "model_not_found",
            }
        }
        return JSONResponse(content=error_response, status_code=HTTP_404_NOT_FOUND
)
    response = {
        "id": model_name,
        "object": "model",
        "created": 0,
        "owned_by": "cms",
        "permission": [],
        "root": model_name,
        "parent": None,
    }
    return JSONResponse(content=response)


@router.get(
    PATH_OLLAMA_ROOT,
    tags=[Tags.OllamaCompatible],
    dependencies=[Depends(cms_globals.props.current_active_user)],
    description="Health check, similar to Ollama's / endpoint (GET)",
)
async def ollama_health_get(request: Request) -> JSONResponse:
    return JSONResponse(content={"status": "ok"}, status_code=HTTP_200_OK)


@router.head(
    PATH_OLLAMA_ROOT,
    tags=[Tags.OllamaCompatible],
    dependencies=[Depends(cms_globals.props.current_active_user)],
    description="Health check, similar to Ollama's / endpoint (HEAD)",
)
async def ollama_health_head(request: Request) -> Response:
    return Response(status_code=HTTP_200_OK)


@router.get(
    PATH_OLLAMA_VERSION,
    tags=[Tags.OllamaCompatible],
    dependencies=[Depends(cms_globals.props.current_active_user)],
    description="Get the API version, similar to Ollama's /api/version endpoint",
)
async def ollama_version(
    request: Request,
    model_service: AbstractModelService = Depends(cms_globals.model_service_dep),
) -> JSONResponse:
    return JSONResponse(content={"version": model_service.api_version}) # type: ignore


@router.get(
    PATH_OLLAMA_TAGS,
    tags=[Tags.OllamaCompatible],
    dependencies=[Depends(cms_globals.props.current_active_user)],
    description="List available models, similar to Ollama's /api/tags endpoint",
)
async def ollama_list_tags(
    request: Request,
    model_service: AbstractModelService = Depends(cms_globals.model_service_dep),
) -> JSONResponse:
    model_name = model_service.model_name.replace(" ", "_")
    response = {
        "models": [
            {
                "name": model_name,
                "model": model_name,
                "digest": model_service.digest, # type: ignore
                "details": {
                    "format": "cmsmp",
                    "family": model_service.model.config.model_type,    # type: ignore
                    "families": [model_service.model.config.model_type],    # type: ignore
                },
            }
        ]
    }
    return JSONResponse(content=response)


@router.post(
    PATH_OLLAMA_SHOW,
    tags=[Tags.OllamaCompatible],
    dependencies=[Depends(cms_globals.props.current_active_user)],
    description="Show model information, similar to Ollama's /api/show endpoint",
)
async def ollama_show_model(
    request: Request,
    request_data: Annotated[OllamaShowRequest, Body(description="Ollama show request", media_type="application/json")],
    model_service: AbstractModelService = Depends(cms_globals.model_service_dep),
) -> JSONResponse:
    requested_model_name = request_data.model
    model_name = model_service.model_name.replace(" ", "_")
    if requested_model_name and requested_model_name != model_name:
        return JSONResponse(
            content={"error": f"model '{requested_model_name}' not found"},
            status_code=HTTP_404_NOT_FOUND,
        )

    model_card = model_service.info().model_card

    response = {
        "modelfile": model_service.info().model_card.get(   # type: ignore
            "_name_or_path", model_service.model_name
        ),
        "template": model_service.tokenizer.chat_template,  # type: ignore
        "details": {
            "family": model_service.model.config.model_type,    # type: ignore
        },
        "model_info": model_card,
        "capabilities": ["completion", "chat", "create_embeddings"]
    }
    return JSONResponse(content=response)


@router.post(
    PATH_OLLAMA_GENERATE,
    tags=[Tags.OllamaCompatible],
    response_model=None,
    dependencies=[Depends(cms_globals.props.current_active_user)],
    description="Generate a completion, similar to Ollama's /api/generate endpoint",
)
@limiter.limit(config.GENERATION_RATE_LIMIT)
async def ollama_generate(
    request: Request,
    request_data: Annotated[
        OllamaGenerateRequest, Body(description="Ollama generate request", media_type="application/json")
    ],
    ensure_full_sentences: Annotated[bool, Query(description="Whether to generate full sentences only")] = False,
    chat_template: Annotated[Optional[str], Query(description="Override chat template for prompt formatting")] = None,
    model_service: AbstractModelService = Depends(cms_globals.model_service_dep),
) -> Union[StreamingResponse, JSONResponse]:
    prompt = request_data.prompt
    if not prompt:
        return JSONResponse(content={"error": "prompt is required"}, status_code=HTTP_400_BAD_REQUEST)

    stream = request_data.stream
    model_name = model_service.model_name.replace(" ", "_")
    options = request_data.options.model_dump(exclude_none=True) if request_data.options else {}
    max_tokens = options.get("num_predict", 2048)
    temperature = options.get("temperature", 0.7)
    top_p = options.get("top_p", 0.9)
    stop_sequences = _normalise_stop_sequences(options.get("stop", None))
    constraint_parser = _get_parser_for_ollama_compatible(request_data.format, model_service=model_service)

    prompt = _build_prompt_text(
        model_service,
        prompt,
        override_template=chat_template if chat_template else None,
    )
    if stream:
        async def _stream() -> AsyncGenerator[str, None]:
            start = time.perf_counter_ns()
            generation_result: Optional[GenerationResult] = None
            try:
                async for generated in model_service.generate_async(
                    prompt,
                    max_tokens=max_tokens,
                    num_beams=config.DECODING_NUM_BEAMS,
                    temperature=temperature,
                    top_p=top_p,
                    stop_sequences=stop_sequences,
                    report_tokens=_build_report_tokens(PATH_OLLAMA_GENERATE),
                    ensure_full_sentences=ensure_full_sentences,
                    constraint_parser=constraint_parser,
                ):
                    if isinstance(generated, GenerationResult):
                        generation_result = generated
                    else:
                        yield json.dumps({
                            "model": model_name,
                            "created_at": _iso_utc_now(),
                            "response": generated,
                            "done": False,
                        }) + "\n"
            except GenerationException as e:
                logger.error("Ollama stream generation failed", exc_info=e)
                yield json.dumps({
                    "model": model_name,
                    "created_at": _iso_utc_now(),
                    "response": "",
                    "done": True,
                    "done_reason": "error",
                    "error": str(e),
                    "total_duration": time.perf_counter_ns() - start,
                }) + "\n"
                return
            yield json.dumps({
                "model": model_name,
                "created_at": _iso_utc_now(),
                "response": "",
                "done": True,
                "done_reason": "timed_out" if generation_result is not None and generation_result.timed_out else "stop",
                "prompt_eval_count": generation_result.prompt_token_num if generation_result is not None else 0,
                "eval_count": generation_result.completion_token_num if generation_result is not None else 0,
                "ttft_in_milliseconds": generation_result.ttft_ms if generation_result is not None else -1,
                "tpot_in_milliseconds": generation_result.tpot_ms if generation_result is not None else -1,
                "total_duration": time.perf_counter_ns() - start,
            }) + "\n"

        return StreamingResponse(_stream(), media_type="application/x-ndjson")
    else:
        start = time.perf_counter_ns()
        generation_result = model_service.generate(
            prompt,
            max_tokens=max_tokens,
            num_beams=config.DECODING_NUM_BEAMS,
            temperature=temperature,
            top_p=top_p,
            stop_sequences=stop_sequences,
            report_tokens=_build_report_tokens(PATH_OLLAMA_GENERATE),
            ensure_full_sentences=ensure_full_sentences,
            constraint_parser=constraint_parser,
        )

        return JSONResponse(content={
            "model": model_name,
            "created_at": _iso_utc_now(),
            "response": generation_result.text,
            "done": True,
            "done_reason": "stop",
            "prompt_eval_count": generation_result.prompt_token_num,
            "eval_count": generation_result.completion_token_num,
            "ttft_in_milliseconds": generation_result.ttft_ms,
            "tpot_in_milliseconds": generation_result.tpot_ms,
            "total_duration": time.perf_counter_ns() - start,
        })


@router.post(
    PATH_OLLAMA_CHAT,
    tags=[Tags.OllamaCompatible],
    response_model=None,
    dependencies=[Depends(cms_globals.props.current_active_user)],
    description="Generate a chat completion, similar to Ollama's /api/chat endpoint",
)
@limiter.limit(config.GENERATION_RATE_LIMIT)
async def ollama_chat(
    request: Request,
    request_data: Annotated[OllamaChatRequest, Body(description="Ollama chat request", media_type="application/json")],
    ensure_full_sentences: Annotated[bool, Query(description="Whether to generate full sentences only")] = False,
    chat_template: Annotated[Optional[str], Query(description="Override chat template for prompt formatting")] = None,
    model_service: AbstractModelService = Depends(cms_globals.model_service_dep),
) -> Union[StreamingResponse, JSONResponse]:
    raw_messages = request_data.messages
    if not raw_messages:
        return JSONResponse(content={"error": "messages are required"}, status_code=HTTP_400_BAD_REQUEST)

    stream = request_data.stream
    model_name = model_service.model_name.replace(" ", "_")
    options = request_data.options.model_dump(exclude_none=True) if request_data.options else {}
    max_tokens = options.get("num_predict", 2048)
    temperature = options.get("temperature", 0.7)
    top_p = options.get("top_p", 0.9)
    stop_sequences = _normalise_stop_sequences(options.get("stop", None))
    constraint_parser = _get_parser_for_ollama_compatible(request_data.format, model_service=model_service)
    _ensures_chat_template(model_service, chat_template)

    prompt_messages: List[PromptMessage] = []
    for message in raw_messages:
        role_text = message.role
        try:
            role = PromptRole(role_text)
        except ValueError:
            role = PromptRole.USER
        prompt_messages.append(PromptMessage(role=role, content=str(message.content)))
    prompt_messages = _merge_adjacent_messages(prompt_messages)
    prompt = get_prompt_from_messages(
        tokenizer=model_service.tokenizer,  # type: ignore
        messages=prompt_messages,
    )
    prefix_prompt = None
    if prompt_messages and prompt_messages[0].role == PromptRole.SYSTEM:
        prefix_prompt = get_prompt_from_messages(
            tokenizer=model_service.tokenizer,  # type: ignore
            messages=[prompt_messages[0]],
            add_generation_prompt=False,
        )

    if stream:
        start = time.perf_counter_ns()

        async def _stream() -> AsyncGenerator[str, None]:
            generated_result: Optional[GenerationResult] = None
            try:
                async for generated in model_service.generate_async(
                    prompt,
                    max_tokens=max_tokens,
                    num_beams=config.DECODING_NUM_BEAMS,
                    temperature=temperature,
                    top_p=top_p,
                    stop_sequences=stop_sequences,
                    report_tokens=_build_report_tokens(PATH_OLLAMA_CHAT),
                    ensure_full_sentences=ensure_full_sentences,
                    constraint_parser=constraint_parser,
                    prefix_prompt=prefix_prompt,
                ):
                    if isinstance(generated, GenerationResult):
                        generated_result = generated
                    else:
                        yield json.dumps({
                            "model": model_name,
                            "created_at": _iso_utc_now(),
                            "message": {"role": PromptRole.ASSISTANT.value, "content": generated},
                            "done": False,
                        }) + "\n"
            except GenerationException as e:
                logger.error("Ollama chat stream generation failed", exc_info=e)
                yield json.dumps({
                    "model": model_name,
                    "created_at": _iso_utc_now(),
                    "message": {"role": PromptRole.ASSISTANT.value, "content": ""},
                    "done": True,
                    "done_reason": "error",
                    "error": str(e),
                    "total_duration": time.perf_counter_ns() - start,
                }) + "\n"
                return
            yield json.dumps({
                "model": model_name,
                "created_at": _iso_utc_now(),
                "message": {"role": PromptRole.ASSISTANT.value, "content": ""},
                "done": True,
                "done_reason": "timed_out" if generated_result is not None and generated_result.timed_out else "stop",
                "prompt_eval_count": generated_result.prompt_token_num if generated_result is not None else 0,
                "eval_count": generated_result.completion_token_num if generated_result is not None else 0,
                "ttft_in_milliseconds": generated_result.ttft_ms if generated_result is not None else -1,
                "tpot_in_milliseconds": generated_result.tpot_ms if generated_result is not None else -1,
                "total_duration": time.perf_counter_ns() - start,
            }) + "\n"

        return StreamingResponse(_stream(), media_type="application/x-ndjson")
    else:
        start = time.perf_counter_ns()
        generated_result = model_service.generate(
            prompt,
            max_tokens=max_tokens,
            num_beams=config.DECODING_NUM_BEAMS,
            temperature=temperature,
            top_p=top_p,
            stop_sequences=stop_sequences,
            report_tokens=_build_report_tokens(PATH_OLLAMA_CHAT),
            ensure_full_sentences=ensure_full_sentences,
            constraint_parser=constraint_parser,
            prefix_prompt=prefix_prompt,
        )

        return JSONResponse(content={
            "model": model_name,
            "created_at": _iso_utc_now(),
            "message": {"role": PromptRole.ASSISTANT.value, "content": generated_result.text},
            "done": True,
            "done_reason": "stop",
            "prompt_eval_count": generated_result.prompt_token_num,
            "eval_count": generated_result.completion_token_num,
            "ttft_in_milliseconds": generated_result.ttft_ms,
            "tpot_in_milliseconds": generated_result.tpot_ms,
            "total_duration": time.perf_counter_ns() - start,
        })


@router.post(
    PATH_OLLAMA_EMBED,
    tags=[Tags.OllamaCompatible],
    response_model=None,
    dependencies=[Depends(cms_globals.props.current_active_user)],
    description="Create embeddings, similar to Ollama's /api/embed endpoint",
)
def ollama_embed(
    request: Request,
    request_data: Annotated[OllamaEmbedRequest, Body(description="Ollama embed request", media_type="application/json")],
    model_service: AbstractModelService = Depends(cms_globals.model_service_dep),
) -> JSONResponse:
    inputs = [request_data.input] if isinstance(request_data.input, str) else request_data.input
    start = time.perf_counter_ns()
    embeddings = model_service.create_embeddings(inputs)
    return JSONResponse(content={
        "model": model_service.model_name.replace(" ", "_"),
        "embeddings": embeddings,
        "total_duration": time.perf_counter_ns() - start,
    })


def _empty_prompt_error() -> Iterable[str]:
    yield "ERROR: No prompt text provided\n"


def _ensures_chat_template(
    model_service: AbstractModelService,
    override_template: Optional[str],
) -> None:
    assert hasattr(model_service, "tokenizer"), "Model service doesn't have a tokenizer"
    if override_template:
        model_service.tokenizer.chat_template = override_template  # type: ignore
        return
    if hasattr(model_service.tokenizer, "chat_template") and model_service.tokenizer.chat_template is None:  # type: ignore
        model_type = model_service.model.config.model_type  # type: ignore
        used_local_template = utilise_local_chat_template(model_type, model_service.tokenizer)  # type: ignore
        if not used_local_template:
            model_service.tokenizer.chat_template = get_default_chat_template()  # type: ignore


def _normalise_message_content(messages: List[PromptMessage]) -> List[PromptMessage]:
    resolved = []
    for message in messages:
        content = message.content
        if content is None:
            content = ""
        if isinstance(content, list):
            content = "".join(
                item["text"] for item in content if isinstance(item, dict) and "text" in item
            )
        resolved.append(message.model_copy(update={"content": content}))
    return resolved


def _merge_message_contents(message: PromptMessage, another_message: PromptMessage) -> PromptMessage:
    content = message.content if isinstance(message.content, str) else ""
    another_content = another_message.content if isinstance(another_message.content, str) else ""
    content = "\n\n".join(part for part in (content, another_content) if part)
    return message.model_copy(update={"content": content})


def _merge_adjacent_messages(messages: List[PromptMessage]) -> List[PromptMessage]:
    system_messages = [message for message in messages if message.role == PromptRole.SYSTEM]
    conversation = [message for message in messages if message.role != PromptRole.SYSTEM]

    merged: List[PromptMessage] = []
    for message in conversation:
        if merged:
            if merged[-1].role != message.role:
                is_mergeable_message =  False
            elif merged[-1].role not in (PromptRole.USER, PromptRole.ASSISTANT):
                is_mergeable_message =  False
            else:
                is_mergeable_message = not (
                    merged[-1].tool_calls or message.tool_calls or merged[-1].tool_call_id or message.tool_call_id
                )
            if is_mergeable_message:
                merged[-1] = _merge_message_contents(merged[-1], message)
            else:
                merged.append(message)
        else:
            merged.append(message)

    if system_messages:
        system_message = system_messages[0]
        for extra_system_message in system_messages[1:]:
            system_message = _merge_message_contents(system_message, extra_system_message)
        merged.insert(0, system_message)

    return merged


def _build_prompt_text(
    model_service: AbstractModelService,
    prompt: str,
    override_template: Optional[str] = None,
) -> str:
    _ensures_chat_template(model_service, override_template)
    return get_prompt_from_messages(
        tokenizer=model_service.tokenizer,  # type: ignore
        messages=[PromptMessage(role=PromptRole.USER, content=prompt)],
        add_generation_prompt=True,
    )


def _get_parser_for_openai_compatible(
    response_format: Optional[OpenAIResponseFormat],
    structured_outputs_regex: Optional[str] = None,
    structured_outputs_choice: Optional[List[str]] = None,
    structured_outputs_grammar: Optional[str] = None,
    model_service: Optional[AbstractModelService] = None,
) -> Optional[Any]:
    if response_format is not None:
        if response_format.type == "json_schema":
            if response_format.json_schema is None:
                raise ClientException("response_format.json_schema is required when type is 'json_schema'")
            return ConstrainedDecoder.get_parser(
                response_format.json_schema.schema_,
                model_service=model_service,
                source="response_format",
                backend=config.DECODING_BACKEND,
            )
        elif response_format.type == "json_object":
            return ConstrainedDecoder.get_parser(
                {"type": "object"},
                model_service=model_service,
                source="response_format",
                backend=config.DECODING_BACKEND,
            )
        else:
            raise ClientException(
                "Unsupported response_format type; only 'json_object' and 'json_schema' are supported"
            )
    if structured_outputs_regex is not None:
        return ConstrainedDecoder.get_regex_parser(
            structured_outputs_regex,
            model_service=model_service,
            source="structured_outputs.regex",
            backend=config.DECODING_BACKEND,
        )
    if structured_outputs_choice is not None:
        return ConstrainedDecoder.get_regex_parser_from_choices(
            structured_outputs_choice,
            model_service=model_service,
            source="structured_outputs.choice",
            backend=config.DECODING_BACKEND,
        )
    if structured_outputs_grammar is not None:
        return ConstrainedDecoder.get_grammar_parser(
            structured_outputs_grammar,
            model_service=model_service,
            source="structured_outputs.grammar",
            backend=config.DECODING_BACKEND,
        )
    return None


def _get_parser_for_ollama_compatible(
    json_schema: Optional[Dict[str, Any]],
    model_service: Optional[AbstractModelService] = None,
) -> Optional[Any]:
    if json_schema is None:
        return None
    return ConstrainedDecoder.get_parser(
        json_schema,
        model_service=model_service,
        source="json_schema",
        backend=config.DECODING_BACKEND,
    )


def _extract_structured_outputs_regex(extra_body: Optional[OpenAIExtraBody]) -> Optional[str]:
    if extra_body is None or extra_body.structured_outputs is None:
        return None
    regex = extra_body.structured_outputs.regex
    if not isinstance(regex, str) or not regex:
        return None
    return regex


def _extract_structured_outputs_grammar(extra_body: Optional[OpenAIExtraBody]) -> Optional[str]:
    if extra_body is None or extra_body.structured_outputs is None:
        return None
    grammar = extra_body.structured_outputs.grammar
    if not isinstance(grammar, str) or not grammar:
        return None
    return grammar


def _extract_structured_outputs_choice(extra_body: Optional[OpenAIExtraBody]) -> Optional[List[str]]:
    if extra_body is None or extra_body.structured_outputs is None:
        return None
    choice = extra_body.structured_outputs.choice
    if not isinstance(choice, list) or len(choice) == 0:
        return None
    return [str(c) for c in choice]


def _build_report_tokens(handler: str) -> Callable[[int, int, int, int], None]:
    def _report_tokens(
        prompt_token_num: int,
        completion_token_num: int,
        ttft_milliseconds: int = -1,
        tpot_milliseconds: int = -1,
    ) -> None:
        _send_usage_metrics(
            handler=handler,
            prompt_token_num=prompt_token_num,
            completion_token_num=completion_token_num,
            ttft_milliseconds=ttft_milliseconds,
            tpot_milliseconds=tpot_milliseconds,
        )
    return _report_tokens


def _resolve_stop_sequences(stop: Optional[Union[str, List[str]]]) -> List[str]:
    return _normalise_stop_sequences(stop)


def _send_usage_metrics(
    handler: str,
    prompt_token_num: int,
    completion_token_num: int,
    ttft_milliseconds: int = -1,
    tpot_milliseconds: int = -1,
) -> None:
    cms_prompt_tokens.labels(handler=handler).observe(prompt_token_num)
    logger.debug("Sent prompt tokens usage: %s", prompt_token_num)
    cms_completion_tokens.labels(handler=handler).observe(completion_token_num)
    logger.debug("Sent completion tokens usage: %s", completion_token_num)
    cms_total_tokens.labels(handler=handler).observe(prompt_token_num + completion_token_num)
    logger.debug("Sent total tokens usage: %s", prompt_token_num + completion_token_num)
    if ttft_milliseconds != -1:
        cms_ttft_milliseconds.labels(handler=handler).observe(ttft_milliseconds)
        logger.debug("Sent time to first token: %s ms", ttft_milliseconds)
    if tpot_milliseconds != -1:
        cms_tpot_milliseconds.labels(handler=handler).observe(tpot_milliseconds)
        logger.debug("Sent time per output token: %s ms", tpot_milliseconds)


def _iso_utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S.000000Z", time.gmtime())


def _normalise_stop_sequences(raw_stop: Union[None, str, List[str]]) -> List[str]:
    if isinstance(raw_stop, str):
        return [raw_stop]
    if isinstance(raw_stop, list):
        return [str(x) for x in raw_stop]
    return []
