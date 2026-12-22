from enum import Enum
from typing import List, Optional, Dict, Any, Union, Literal

from fastapi import HTTPException
from starlette.status import HTTP_400_BAD_REQUEST
from pydantic import BaseModel, Field, root_validator


class ModelType(str, Enum):
    MEDCAT_SNOMED = "medcat_snomed"
    MEDCAT_UMLS = "medcat_umls"
    MEDCAT_ICD10 = "medcat_icd10"
    MEDCAT_OPCS4 = "medcat_opcs4"
    MEDCAT_DEID = "medcat_deid"
    ANONCAT = "anoncat"
    TRANSFORMERS_DEID = "transformers_deid"
    HUGGINGFACE_NER = "huggingface_ner"
    HUGGINGFACE_LLM = "huggingface_llm"


class Tags(str, Enum):
    Metadata = "Get the model card"
    Annotations = "Retrieve NER entities by running the model"
    Redaction = "Redact the extracted NER entities"
    Rendering = "Preview embeddable annotation snippet in HTML"
    Training = "Trigger model training on input annotations"
    Embeddings = "Generate embeddings for input texts"
    Evaluating = "Evaluate the deployed model with trainer export"
    Authentication = "Authenticate registered users"
    Generative = "Generate text based on the input prompt"
    OpenAICompatible = "Operations compatible with OpenAI APIs"
    OllamaCompatible = "Operations compatible with Ollama APIs"


class TagsStreamable(str, Enum):
    Metadata = "Get the model card"
    Streaming = "Retrieve NER entities as a stream by running the model"


class TagsGenerative(str, Enum):
    Metadata = "Get the model card"
    Generative = "Generate text based on the input prompt"


class CodeType(str, Enum):
    SNOMED = "SNOMED"
    UMLS = "UMLS"
    ICD10 = "ICD-10"
    OPCS4 = "OPCS-4"


class Scope(str, Enum):
    PER_CONCEPT = "per_concept"
    PER_DOCUMENT = "per_document"
    PER_SPAN = "per_span"


class TrainingType(str, Enum):
    SUPERVISED = "supervised"
    UNSUPERVISED = "unsupervised"
    META_SUPERVISED = "meta_supervised"


class BuildBackend(Enum):
    DOCKER = "docker build"
    DOCKER_BUILDX = "docker buildx build"


class DatasetSplit(str, Enum):
    TRAIN = "train"
    VALIDATION = "validation"
    TEST = "test"


class Device(str, Enum):
    DEFAULT = "default"
    CPU = "cpu"
    GPU = "cuda"
    MPS = "mps"


class TaggingScheme(str, Enum):
    FLAT = "flat"
    IOB = "iob"
    IOBES = "iobes"


class HfTransformerBackbone(Enum):
    ALBERT = "albert"
    BIG_BIRD = "bert"
    BERT = "bert"
    DISTILBERT = "distilbert"
    FUNNEL = "funnel"
    LAYOUTLM = "layoutlm"
    LONGFORMER = "longformer"
    DEBERTA = "deberta"
    MOBILEBERT = "mobilebert"
    ROBERTA = "roberta"
    SQUEEZEBERT = "transformer"
    XLM_ROBERTA = "xlm_roberta"


class ArchiveFormat(Enum):
    ZIP = "zip"
    TAR_GZ = "gztar"


class TrainerBackend(Enum):
    MEDCAT = "MedCAT"
    TRANSFORMERS = "Transformers"


class TrackerBackend(Enum):
    MLFLOW = "MLflow"


class LlmEngine(Enum):
    CMS = "cms"
    VLLM = "vllm"
    SGLANG = "sglang"


class LlmRole(Enum):
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"


class LlmTrainerType(Enum):
    GRPO = "grpo"
    PPO = "ppo"


class LlmDatasetType(Enum):
    JSON = "json"
    CSV = "csv"


class LLMDecodingBackend(Enum):
    LM_FORMAT_ENFORCER = "lm_format_enforcer"
    XGRAMMAR = "xgrammar"
    LLGUIDANCE = "llguidance"



class Annotation(BaseModel):
    doc_name: Optional[str] = Field(default=None, description="The name of the document to which the annotation belongs")
    start: int = Field(description="The start index of the annotation span")
    end: int = Field(description="The first index after the annotation span")
    label_name: str = Field(description="The pretty name of the annotation concept")
    label_id: str = Field(description="The code of the annotation concept")
    categories: Optional[List[str]] = Field(default=None, description="The categories to which the annotation concept belongs")
    accuracy: Optional[float] = Field(default=None, description="The confidence score of the annotation")
    text: Optional[str] = Field(default=None, description="The string literal of the annotation span")
    meta_anns: Optional[Dict] = Field(default=None, description="The meta annotations")
    athena_ids: Optional[List[Dict]] = Field(default=None, description="The OHDSI Athena concept IDs")

    @root_validator(pre=True)
    def _validate(cls, values: Dict[str, Any]) -> Dict[str, Any]:
        if values["start"] >= values["end"]:
            raise HTTPException(status_code=HTTP_400_BAD_REQUEST, detail="The start index should be lower than the end index")
        return values


class TextWithAnnotations(BaseModel):
    text: str = Field(description="The text from which the annotations are extracted")
    annotations: List[Annotation] = Field(description="The list of extracted annotations")


class TextWithPublicKey(BaseModel):
    text: str = Field(description="The plain text to be sent to the model for NER and redaction")
    public_key_pem: str = Field(description="The public PEM key used for encrypting detected spans")


class TextStreamItem(BaseModel):
    text: str = Field(description="The text from which the annotations are extracted")
    name: Optional[str] = Field(default=None, description="The name of the document containing the text")

    class Config:
        extra = "forbid"


class ModelCard(BaseModel):
    api_version: str = Field(description="The version of the model serve APIs")
    model_type: ModelType = Field(description="The type of the served model")
    model_description: Optional[str] = Field(default=None, description="The description about the served model")
    model_card: Optional[dict] = Field(default=None, description="The metadata of the served model")
    labels: Optional[Dict[str, str]] = Field(default=None, description="The mapping of CUIs to names")


class Entity(BaseModel):
    start: int = Field(description="The start index of the preview entity")
    end: int = Field(description="The first index after the preview entity")
    label: str = Field(description="The pretty name of the preview entity")
    kb_id: str = Field(description="The knowledge base ID of the preview entity")
    kb_url: str = Field(description="The knowledge base URL of the preview entity")

    @root_validator(pre=True)
    def _validate(cls, values: Dict[str, Any]) -> Dict[str, Any]:
        if values["start"] >= values["end"]:
            raise HTTPException(status_code=HTTP_400_BAD_REQUEST, detail="The start index should be lower than the end index")
        return values


class Doc(BaseModel):
    text: str = Field(description="The text from which the entities are extracted")
    ents: List[Entity] = Field(description="The list of extracted entities")
    title: Optional[str] = Field(default=None, description="The headline of the text")


class PromptRole(Enum):
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"


class PromptMessage(BaseModel):
    role: PromptRole = Field(description="The role who generates the message")
    content: Optional[Union[str, List[Dict[str, Any]]]] = Field(
        default=None, description="The actual content of the message"
    )
    tool_calls: Optional[List[Dict[str, Any]]] = Field(
        default=None, description="The tool calls generated by the model"
    )
    tool_call_id: Optional[str] = Field(default=None, description="The ID of the tool call this message responds to")


class GenerationResult(BaseModel):
    text: str = Field(..., description="The generated text content")
    text_raw: str = Field(default="", description="The raw generated text content before any post-processing")
    prompt_token_num: int = Field(..., description="The number of tokens in the prompt text")
    completion_token_num: int = Field(..., description="The number of tokens in the generated text")
    reused_token_num: int = Field(default=0, description="The number of reused cached tokens from the prefix cache")
    ttft_ms: int = Field(default=-1, description="Time to first token in milliseconds")
    tpot_ms: int = Field(default=-1, description="Average time per output token in milliseconds")
    timed_out: bool = Field(
        default=False,
        description="Whether the generation was stopped by the generation timeout criteria before completing",
    )


class StructuredOutputs(BaseModel):
    regex: Optional[str] = Field(default=None, description="The regex pattern for structured output")
    choice: Optional[List[str]] = Field(
        default=None,
        description="A list of allowed output choices in string format (e.g., ['positive', 'negative']).",
    )
    grammar: Optional[str] = Field(
        default=None,
        description="The grammar definition for structured output (e.g., EBNF for xgrammar, Lark for llguidance)",
    )

    @root_validator(pre=True)
    def _validate(cls, values: Dict[str, Any]) -> Dict[str, Any]:
        if isinstance(values, dict):
            regex = values.get("regex")
            choice = values.get("choice")
            grammar = values.get("grammar")
            has_regex = regex is not None and regex != ""
            has_choice = choice is not None and len(choice) > 0
            has_grammar = grammar is not None and grammar != ""
            specified = sum([has_regex, has_choice, has_grammar])
            if specified > 1:
                raise HTTPException(
                    status_code=HTTP_400_BAD_REQUEST,
                    detail=(
                        "Only one structured output format can be specified at a time: 'regex', 'choice' or 'grammar'"
                    ),
                )
        return values



class OpenAIStreamOptions(BaseModel):
    include_usage: Optional[bool] = Field(
        default=False, description="Whether to include token usage in stream response"
    )

    class Config:
        extra = "allow"


class OpenAIJsonSchemaWrapper(BaseModel):
    name: Optional[str] = Field(default=None, description="The optional schema name")
    schema_: Dict[str, Any] = Field(..., alias="schema", description="The actual JSON schema definition")

    class Config:
        allow_population_by_field_name = True


class OpenAIResponseFormat(BaseModel):
    type: Literal["json_object", "json_schema"] = Field(..., description="The response format type")
    json_schema: Optional[OpenAIJsonSchemaWrapper] = Field(default=None, description="The JSON schema wrapper")


class OpenAIExtraBody(BaseModel):
    structured_outputs: Optional[StructuredOutputs] = Field(
        default=None,
        description="The optional structured outputs configuration",
    )


class OpenAIFunctionTool(BaseModel):
    name: str = Field(..., description="The name of the function tool")
    description: Optional[str] = Field(default=None, description="The description of the function tool")
    parameters: Optional[Dict[str, Any]] = Field(
        default=None,
        description="The JSON schema for the function parameters",
    )


class OpenAITool(BaseModel):
    type: str = Field(default="function", description="The type of the tool")
    function: OpenAIFunctionTool = Field(..., description="The function tool definition")


class OpenAIToolChoiceFunction(BaseModel):
    name: str = Field(..., description="The name of the function to call")


class OpenAIToolChoice(BaseModel):
    type: Literal["function"] = Field(..., description="The type of the tool choice")
    function: OpenAIToolChoiceFunction = Field(..., description="The function choice definition")


class OpenAIChatCompletionsRequest(BaseModel):
    messages: List[PromptMessage] = Field(..., description="A list of messages to be sent to the model")
    tools: Optional[List[OpenAITool]] = Field(default=None, description="A list of tools available to the model")
    tool_choice: Optional[Union[Literal["auto", "none"], OpenAIToolChoice]] = Field(
        default=None, description="The tool choice for the request, and only 'auto' and 'none' are supported"
    )
    stream: Optional[bool] = Field(default=False, description="Whether to stream the response")
    stream_options: Optional[OpenAIStreamOptions] = Field(
        default=None,
        description="The extra options for streaming when it's turned on",
    )
    max_tokens: int = Field(2048, description="The maximum number of tokens to generate", gt=0)
    model: str = Field(..., description="The name of the model used for generating the completion")
    temperature: float = Field(0.7, description="The temperature of the generated text", ge=0.0, le=1.0)
    top_p: float = Field(0.9, description="The top-p value for nucleus sampling", ge=0.0, le=1.0)
    stop: Optional[Union[str, List[str]]] = Field(
        default=None,
        description="The single sequence or the list of sequences used to stop the generation",
    )
    response_format: Optional[OpenAIResponseFormat] = Field(
        default=None,
        description="The optional response format configuration for structured outputs",
    )
    extra_body: Optional[OpenAIExtraBody] = Field(
        default=None,
        description="The optional extra body fields such as structured outputs configuration",
    )


class OpenAIChatCompletionsResponse(BaseModel):
    id: str = Field(..., description="The unique identifier for the chat completion request")
    object: str = Field(..., description="The type of the response")
    created: int = Field(..., description="The timestamp when the completion was generated")
    model: str = Field(..., description="The name of the model used for generating the completion")
    choices: List = Field(..., description="The generated messages and their metadata")
    usage: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Token usage information",
    )


class OpenAIResponsesTool(BaseModel):
    type: str = Field(default="function", description="The type of the tool")
    name: str = Field(..., description="The name of the function tool")
    description: Optional[str] = Field(default=None, description="The description of the function tool")
    parameters: Optional[Dict[str, Any]] = Field(
        default=None,
        description="The JSON schema for the function parameters",
    )

class OpenAIResponsesTextFormatOptions(BaseModel):
    type: Literal["json_object", "json_schema"] = Field(..., description="The response format type")
    name: Optional[str] = Field(default=None, description="The optional schema name")
    schema_: Optional[Dict[str, Any]] = Field(default=None, alias="schema", description="The JSON schema definition")

    class Config:
        allow_population_by_field_name = True

class OpenAIResponsesText(BaseModel):
    format: Optional[OpenAIResponsesTextFormatOptions] = Field(default=None, description="The text format options")

class OpenAIResponsesRequest(BaseModel):
    model: str = Field(..., description="The name of the model")
    input: Union[str, List[PromptMessage]] = Field(..., description="The input string or list of messages")
    instructions: Optional[str] = Field(default=None, description="System message used to guide model behavior")
    tools: Optional[List[OpenAIResponsesTool]] = Field(
        default=None, description="A list of tools available to the model"
    )
    tool_choice: Optional[Union[Literal["auto", "none"], OpenAIToolChoice]] = Field(
        default=None, description="The tool choice for the request, and only 'auto' and 'none' are supported"
    )
    text: Optional[OpenAIResponsesText] = Field(default=None, description="The text generation options")
    stream: Optional[bool] = Field(default=False, description="Whether to stream the response")
    stream_options: Optional[OpenAIStreamOptions] = Field(
        default=None,
        description="The extra options for streaming when it's turned on",
    )
    max_tokens: int = Field(2048, description="The maximum number of tokens to generate", gt=0)
    temperature: float = Field(0.7, description="The temperature of the generated text", ge=0.0, le=1.0)
    top_p: float = Field(0.9, description="The top-p value for nucleus sampling", ge=0.0, le=1.0)
    stop: Optional[Union[str, List[str]]] = Field(
        default=None,
        description="The sequence or list of sequences used to stop generation",
    )
    extra_body: Optional[OpenAIExtraBody] = Field(
        default=None,
        description="The optional extra body fields such as structured outputs configuration",
    )

class OpenAIResponsesResponse(BaseModel):
    id: str = Field(..., description="The unique identifier for the response")
    object: str = Field(..., description="The type of the response")
    created: int = Field(..., description="The timestamp when the response was generated")
    model: str = Field(..., description="The name of the model")
    output: List = Field(..., description="The generated items")
    usage: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Token usage information",
    )

class OpenAICompletionsRequest(BaseModel):
    prompt: Union[str, List[str]] = Field(..., description="The prompt text or list of prompts")
    stream: Optional[bool] = Field(default=False, description="Whether to stream the response")
    stream_options: Optional[OpenAIStreamOptions] = Field(
        default=None,
        description="The extra options for streaming when it's turned on",
    )
    max_tokens: int = Field(2048, description="The maximum number of tokens to generate", gt=0)
    model: str = Field(..., description="The name of the model used for generating the completion")
    temperature: float = Field(0.7, description="The temperature of the generated text", ge=0.0, le=1.0)
    top_p: float = Field(0.9, description="The top-p value for nucleus sampling", ge=0.0, le=1.0)
    stop: Optional[Union[str, List[str]]] = Field(
        default=None,
        description="The single sequence or the list of sequences used to stop the generation",
    )


class OpenAICompletionsResponse(BaseModel):
    id: str = Field(..., description="The unique identifier for the completion request")
    object: str = Field(..., description="The type of the response")
    created: int = Field(..., description="The timestamp when the completion was generated")
    model: str = Field(..., description="The name of the model used for generating the completion")
    choices: List = Field(..., description="The generated texts and their metadata")
    usage: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Token usage information",
    )


class OpenAIEmbeddingsRequest(BaseModel):
    input: Union[str, List[str], List[int], List[List[int]]] = Field(
        ..., description="The input text or list of texts or token IDs or list of token IDs to embed"
    )
    model: str = Field(..., description="The name of the model used for creating the embeddings")


class OpenAIEmbeddingsResponse(BaseModel):
    object: str = Field(..., description="The type of the response")
    data: List[Dict[str, Any]] = Field(..., description="The list of embedding objects")
    model: str = Field(..., description="The name of the model used for creating the embeddings")


class OllamaMessage(BaseModel):
    role: str = Field(..., description="The message role")
    content: str = Field(..., description="The message content")


class OllamaRequestOptions(BaseModel):
    num_predict: int = Field(512, description="The maximum number of tokens to generate", gt=0)
    temperature: Optional[float] = Field(default=0.7, description="The sampling temperature")
    top_p: Optional[float] = Field(default=0.9, description="The nucleus sampling top_p")
    stop: Optional[Union[str, List[str]]] = Field(
        default=None,
        description="The single sequence or list of sequences used to stop generation",
    )

class OllamaGenerateRequest(BaseModel):
    model: str = Field(..., description="The model name")
    prompt: str = Field(..., description="The prompt text")
    stream: Optional[bool] = Field(default=False, description="Whether to stream the response")
    system: Optional[str] = Field(default=None, description="The system prompt")
    suffix: Optional[str] = Field(default=None, description="The suffix text after model response")
    format: Optional[Dict[str, Any]] = Field(default=None, description="The response format")
    keep_alive: Optional[Union[str, int]] = Field(default=None, description="The model keep-alive duration")
    options: Optional[OllamaRequestOptions] = Field(default=None, description="The Ollama options")


class OllamaChatRequest(BaseModel):
    model: str = Field(..., description="The model name")
    messages: List[OllamaMessage] = Field(..., description="The conversation messages")
    stream: Optional[bool] = Field(default=False, description="Whether to stream the response")
    format: Optional[Dict[str, Any]] = Field(default=None, description="The response format")
    keep_alive: Optional[Union[str, int]] = Field(default=None, description="The model keep-alive duration")
    options: Optional[OllamaRequestOptions] = Field(default=None, description="The Ollama options")


class OllamaShowRequest(BaseModel):
    model: str = Field(..., description="The model name")
    verbose: Optional[bool] = Field(default=False, description="Whether to return verbose model info")


class OllamaEmbedRequest(BaseModel):
    model: str = Field(..., description="The model name")
    input: Union[str, List[str]] = Field(..., description="The input text or list of texts to embed")
    keep_alive: Optional[Union[str, int]] = Field(default=None, description="The model keep-alive duration")


class TokenizeRequest(BaseModel):
    text: Union[str, List[str]] = Field(..., description="The text or list of texts to tokenize")
    add_special_tokens: bool = Field(False, description="Whether to include special tokens")
    padding: bool = Field(False, description="Whether to include padding tokens")
