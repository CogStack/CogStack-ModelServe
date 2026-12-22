import json

from app.processors.tool_parser import ToolParser


def test_extract_tool_calls_gpt_oss():
    text = (
        "some text"
        'functions.get_weather json\n{"city":"London"} \n'
        'functions.get_date json{"city":"London"} \n'
        "some other text"
    )
    tool_calls = ToolParser().extract_tool_calls(text)

    assert tool_calls
    assert tool_calls[0]["type"] == "function"
    assert tool_calls[0]["function"]["name"] == "get_weather"
    assert json.loads(tool_calls[0]["function"]["arguments"]) == {"city": "London"}
    assert tool_calls[1]["function"]["name"] == "get_date"
    assert json.loads(tool_calls[1]["function"]["arguments"]) == {"city": "London"}


def test_extract_tool_calls_mistral_instruct():
    text = (
        "[TOOL_CALLS]["
        '{"name":"get_weather","arguments":{"city":"London"},"id":"call_1234"},'
        '{"name":"get_date","arguments":{"city":"London"},"id":"call_5678"}'
        "]</s>"
    )
    tool_calls = ToolParser().extract_tool_calls(text, "</s>")

    assert tool_calls[0]["type"] == "function"
    assert tool_calls[0]["id"] == "call_1234"
    assert tool_calls[0]["function"]["name"] == "get_weather"
    assert json.loads(tool_calls[0]["function"]["arguments"]) == {"city": "London"}
    assert tool_calls[1]["id"] == "call_5678"
    assert tool_calls[1]["function"]["name"] == "get_date"
    assert json.loads(tool_calls[1]["function"]["arguments"]) == {"city": "London"}


def test_extract_tool_calls_mistral_triple_quotes():
    text = r"""[TOOL_CALLS][{"name": "call_function", "arguments": {"code": "import json\n\nreturn \"\"\"\ntext.\n\"\"\""}}]</s>"""

    tool_calls = ToolParser().extract_tool_calls(text, "</s>")

    assert tool_calls
    assert isinstance(tool_calls[0]["id"], str)
    assert tool_calls[0]["type"] == "function"
    assert tool_calls[0]["function"]["name"] == "call_function"
    args = json.loads(tool_calls[0]["function"]["arguments"])
    assert "import json" in args["code"]
    assert "return" in args["code"]


def test_extract_tool_calls_qwen3():
    text = (
        '<tool_call>\n'
        '{"name":"get_weather","arguments":{"city":"London"}}\n'
        '</tool_call>'
    )

    tool_calls = ToolParser().extract_tool_calls(text)

    assert tool_calls
    assert tool_calls[0]["type"] == "function"
    assert tool_calls[0]["id"].startswith("call_")
    assert tool_calls[0]["function"]["name"] == "get_weather"
    assert json.loads(tool_calls[0]["function"]["arguments"]) == {"city": "London"}


def test_extract_tool_calls_qwen3_multiple_blocks():
    text = (
        '<tool_call>{"name":"get_weather","arguments":{"city":"London"},"id":"call_1234"}</tool_call>'
        '<tool_call>{"name":"get_date","arguments":{"city":"London"},"id":"call_5678"}</tool_call>'
    )

    tool_calls = ToolParser().extract_tool_calls(text)

    assert len(tool_calls) == 2
    assert tool_calls[0]["id"] == "call_1234"
    assert tool_calls[0]["function"]["name"] == "get_weather"
    assert json.loads(tool_calls[0]["function"]["arguments"]) == {"city": "London"}
    assert tool_calls[1]["id"] == "call_5678"
    assert tool_calls[1]["function"]["name"] == "get_date"
    assert json.loads(tool_calls[1]["function"]["arguments"]) == {"city": "London"}


def test_extract_tool_calls_streaming_returns_only_new_calls():
    parser = ToolParser()
    text = (
        "[TOOL_CALLS]["
        '{"name":"get_weather","arguments":{"city":"London"},"id":"call_1234"},'
        '{"name":"get_date","arguments":{"city":"London"},"id":"call_5678"}'
        "]</s>"
    )

    tool_calls, emitted_count = parser.extract_tool_calls_streaming(text, emitted_count=0, eos_token="</s>")
    new_tool_calls, new_emitted_count = parser.extract_tool_calls_streaming(
        text,
        emitted_count=emitted_count,
        eos_token="</s>",
    )

    assert len(tool_calls) == 2
    assert tool_calls[0]["id"] == "call_1234"
    assert tool_calls[1]["id"] == "call_5678"
    assert emitted_count == 2
    assert new_tool_calls == []
    assert new_emitted_count == 2
