import json
import re
import uuid

from typing import Any, Dict, List, Optional, Tuple


class ToolParser:
    """Parses LLM-generated text into tool calls."""

    def extract_tool_calls(
        self,
        text: str,
        eos_token: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Tries to extract tool calls from generated text and returns empty list if none are found.

        Arguments:
            text (str): The text to extract the tool calls from.
            eos_token (Optional[str]): The end-of-sequence token to strip before parsing.

        Returns:
            List[Dict[str, Any]]: A list of tool calls.
        """

        if eos_token:
            eos_pos = text.find(eos_token)
            if eos_pos != -1:
                text = text[:eos_pos]

        mistral_tool_calls = self._extract_mistral_tool_calls(text)
        if mistral_tool_calls:
            return mistral_tool_calls

        qwen3_tool_calls = self._extract_qwen3_tool_calls(text)
        if qwen3_tool_calls:
            return qwen3_tool_calls

        deepseek_tool_calls = self._extract_deepseek_tool_calls(text)
        if deepseek_tool_calls:
            return deepseek_tool_calls

        gpt_oss_tool_calls = self._extract_gpt_oss_tool_calls(text)
        if gpt_oss_tool_calls:
            return gpt_oss_tool_calls

        return []

    def extract_tool_calls_streaming(
        self,
        text: str,
        emitted_count: int = 0,
        eos_token: Optional[str] = None,
    ) -> Tuple[List[Dict[str, Any]], int]:
        """Tries to extract newly generated tool calls from streamed text.

        Arguments:
            text (str): The accumulated text received so far.
            emitted_count (int): Number of tool calls already emitted.
            eos_token (Optional[str]): The end-of-sequence token to strip before parsing.

        Returns:
            Tuple[List[Dict[str, Any]], int]: New tool calls and the updated emitted count.
        """

        tool_calls = self.extract_tool_calls(text, eos_token)
        if emitted_count >= len(tool_calls):
            return [], emitted_count
        return tool_calls[emitted_count:], len(tool_calls)

    def _extract_mistral_tool_calls(self, text: str) -> List[Dict[str, Any]]:
        mistral_match = re.search(r"\[TOOL_CALLS\]\s*\[", text)
        if not mistral_match:
            return []

        json_start = mistral_match.end() - 1
        try:
            decoder = json.JSONDecoder()
            tool_calls, _ = decoder.raw_decode(text, json_start)
            results: List[Dict[str, Any]] = []
            for tool_call in tool_calls:
                name = tool_call.get("name")
                arguments = tool_call.get("arguments", {})
                call_id = tool_call.get("id") or uuid.uuid4().hex[:9]
                results.append({
                    "id": call_id,
                    "type": "function",
                    "function": {
                        "name": name,
                        "arguments": json.dumps(arguments),
                    },
                })
            return results
        except Exception:
            return []

    def _extract_qwen3_tool_calls(self, text: str) -> List[Dict[str, Any]]:
        qwen3_matches = list(re.finditer(r"<tool_call>", text))
        if not qwen3_matches:
            return []

        results: List[Dict[str, Any]] = []
        decoder = json.JSONDecoder()
        for match in qwen3_matches:
            json_start = text.find("{", match.end())
            if json_start == -1:
                continue
            try:
                tool_call, _ = decoder.raw_decode(text, json_start)
            except Exception:
                continue

            function = tool_call.get("function", tool_call)
            name = function.get("name")
            arguments = function.get("arguments", {})
            if not name:
                continue
            results.append({
                "id": tool_call.get("id") or f"call_{uuid.uuid4().hex[:9]}",
                "type": "function",
                "function": {
                    "name": name,
                    "arguments": arguments if isinstance(arguments, str) else json.dumps(arguments),
                },
            })
        return results

    def _extract_deepseek_tool_calls(self, text: str) -> List[Dict[str, Any]]:
        deepseek_match = re.search(r"<｜tool▁call▁begin｜>", text)
        if not deepseek_match:
            return []

        sep_idx = text.find("<｜tool▁sep｜>", deepseek_match.end())
        if sep_idx == -1:
            return []

        name_start = sep_idx + len("<｜tool▁sep｜>")
        name_end = text.find("\n", name_start)
        if name_end == -1:
            return []

        name = text[name_start:name_end].strip()
        json_block_start = text.find("```json", name_end)
        if json_block_start == -1:
            return []

        json_start = text.find("{", json_block_start)
        if json_start == -1:
            return []

        try:
            decoder = json.JSONDecoder()
            arguments, _ = decoder.raw_decode(text, json_start)
            return [{
                "id": f"call_{uuid.uuid4().hex[:9]}",
                "type": "function",
                "function": {
                    "name": name,
                    "arguments": json.dumps(arguments),
                },
            }]
        except Exception:
            return []

    def _extract_gpt_oss_tool_calls(self, text: str) -> List[Dict[str, Any]]:
        gpt_oss_matches = list(re.finditer(r"functions\.(?P<name>[A-Za-z0-9_]+)\s+json", text))
        if not gpt_oss_matches:
            return []

        results = []
        for match in gpt_oss_matches:
            name = match.group("name")
            json_start = text.find("{", match.end())
            if json_start == -1:
                continue
            depth = 0
            json_end = None
            for idx in range(json_start, len(text)):
                char = text[idx]
                if char == "{":
                    depth += 1
                elif char == "}":
                    depth -= 1
                    if depth == 0:
                        json_end = idx + 1
                        break
            if json_end is None:
                continue
            try:
                args = json.loads(text[json_start:json_end])
                results.append({
                    "id": f"call_{uuid.uuid4().hex[:9]}",
                    "type": "function",
                    "function": {
                        "name": name,
                        "arguments": json.dumps(args),
                    },
                })
            except Exception:
                continue
        return results
