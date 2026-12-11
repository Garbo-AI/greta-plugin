from __future__ import annotations

import json
import re
from collections.abc import Sequence
from typing import Any

from vllm.entrypoints.generate.base.protocol import (
    DeltaFunctionCall,
    DeltaMessage,
    DeltaToolCall,
    ExtractedToolCallInformation,
    FunctionCall,
    ToolCall,
)
from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.entrypoints.openai.responses.protocol import ResponsesRequest
from vllm.tokenizers import TokenizerLike
from vllm.tool_parsers.abstract_tool_parser import Tool, ToolParser, ToolParserManager
from vllm.entrypoints.chat_utils import make_tool_call_id


class GretaToolParser(ToolParser):
    """Parse Greta marker calls for OpenAI-compatible vLLM responses."""

    supports_required_and_named = False
    CALL = "<|tool:call|>"
    NAME = "<|tool:name|>"
    ID = "<|tool:id|>"
    PARAMS = "<|tool:params|>"
    PARAM = "<|tool:param|>"
    PARAM_NAME = "<|tool:param:name|>"
    PARAM_VALUE = "<|tool:param:value|>"
    EOT = "<|eot|>"
    
    _channels = re.compile(r"<\|(?:think|reflect|text|ai|eot|wait|interrupted|human|tool:call|tool:response)\|>")
    _END = ("<|eot|>", "<|wait|>", "<|interrupted|>", "<|human|>", "<|tool:response|>")

    def __init__(self, tokenizer: TokenizerLike, tools: list[Tool] | None = None):
        super().__init__(tokenizer, tools)
        self._streamed_calls: list[dict[str, Any]] = []
        self._streamed_content = ""
        self._streamed_reasoning = ""

    def adjust_request(self, request: ChatCompletionRequest | ResponsesRequest):
        request = super().adjust_request(request)
        if request.tools and request.tool_choice != "none":
            request.skip_special_tokens = False
        return request

    @staticmethod
    def _reject_constant(name: str) -> None:
        raise ValueError(name)

    @classmethod
    def _value(cls, raw: str, declared_type: Any = None) -> Any:
        raw = raw.strip()
        if not raw:
            return ""
        try:
            value = json.loads(raw, parse_constant=cls._reject_constant)
        except (TypeError, ValueError, RecursionError):
            return raw
        
        return raw if declared_type == "string" and not isinstance(value, str) else value

    @staticmethod
    def _dumps(arguments: dict[str, Any]) -> str:
        encoded = json.dumps(arguments, ensure_ascii=False)
        try:
            encoded.encode("utf-8")
        except UnicodeEncodeError:
            encoded = json.dumps(arguments, ensure_ascii=True)
        return encoded

    def _declared_types(self, name: str) -> dict[str, Any]:
        for tool in self.tools or []:
            function = getattr(tool, "function", tool)
            if getattr(function, "name", None) == name:
                properties = (getattr(function, "parameters", None) or {}).get("properties")
                if isinstance(properties, dict):
                    return {k: v.get("type") for k, v in properties.items() if isinstance(v, dict)}
        return {}

    @staticmethod
    def _field(text: str) -> str:
        return text.split("<|", 1)[0].strip()

    def _parse_call(self, block: str) -> dict[str, Any] | None:
        name_start = block.find(self.NAME)
        if name_start < 0:
            return None
        name_start += len(self.NAME)
        id_pos = block.find(self.ID, name_start)
        params_pos = block.find(self.PARAMS, name_start)
        name_end = min([p for p in (id_pos, params_pos) if p >= 0], default=len(block))
        name = self._field(block[name_start:name_end])
        if not name:
            return None
        call_id = ""
        if id_pos >= 0 and (params_pos < 0 or id_pos < params_pos):
            call_id = self._field(block[id_pos + len(self.ID) : params_pos if params_pos >= 0 else len(block)])
        params = block[params_pos + len(self.PARAMS) :] if params_pos >= 0 else ""
        declared = self._declared_types(name)
        arguments: dict[str, Any] = {}
        for raw_param in params.split(self.PARAM):
            nstart = raw_param.find(self.PARAM_NAME)
            if nstart < 0:
                continue
            nstart += len(self.PARAM_NAME)
            vpos = raw_param.find(self.PARAM_VALUE, nstart)
            if vpos < 0:
                continue
            pname = raw_param[nstart:vpos].strip()
            if pname:
                arguments[pname] = self._value(raw_param[vpos + len(self.PARAM_VALUE) :], declared.get(pname))
        return {
            "name": name,
            "id": call_id,
            "arguments": arguments,
            "name_done": params_pos >= 0,
        }

    def _parse(self, output: str, ended: bool = False) -> tuple[str, list[dict[str, Any]], str]:
        content: list[str] = []
        reasoning: list[str] = []
        calls: list[dict[str, Any]] = []
        mode, offset = "text", 0
        markers = list(self._channels.finditer(output))
        for i, match in enumerate(markers + [None]):
            segment = output[offset : match.start() if match else len(output)]
            if mode == "text":
                content.append(segment)
            elif mode == "think":
                reasoning.append(segment)
            elif mode == "call":
                call = self._parse_call(segment)
                if call is not None:
                    call["closed"] = match is not None or ended
                    call["name_done"] = call["name_done"] or call["closed"]
                    calls.append(call)
            if match is None:
                break
            marker = match.group()
            offset = match.end()
            if marker in self._END:
                break
            if marker == self.CALL:
                mode = "call"
            elif marker == "<|think|>":
                mode = "think"
            elif marker == "<|text|>":
                mode = "text"
        return "".join(content).strip(), calls, "".join(reasoning)

    @classmethod
    def _tool_call(cls, call: dict[str, Any], call_id: str | None = None) -> ToolCall:
        return ToolCall(
            id=call_id or call.get("id") or make_tool_call_id(),
            type="function",
            function=FunctionCall(
                name=call["name"],
                arguments=cls._dumps(call.get("arguments", {})),
            ),
        )

    def extract_tool_calls(self, model_output: str, request: ChatCompletionRequest):
        content, calls, _ = self._parse(model_output, ended=True)
        return ExtractedToolCallInformation(
            tools_called=bool(calls),
            tool_calls=[self._tool_call(c) for c in calls],
            content=content or None,
        )

    def extract_tool_calls_streaming(
        self,
        previous_text: str,
        current_text: str,
        delta_text: str,
        previous_token_ids: Sequence[int],
        current_token_ids: Sequence[int],
        delta_token_ids: Sequence[int],
        request: ChatCompletionRequest,
    ) -> DeltaMessage | None:
        end_ids = {self.vocab.get(t) for t in self._END}
        ended = any(t in end_ids for t in delta_token_ids)
        content, calls, reasoning = self._parse(current_text, ended=ended)
        deltas: list[DeltaToolCall] = []
        for i, call in enumerate(calls):
            if i == len(self._streamed_calls):
                if not call["name_done"]:
                    break
                call_id = call.get("id") or make_tool_call_id()
                self._streamed_calls.append({"id": call_id, "name": call["name"], "args": ""})
                self.prev_tool_call_arr.append({"name": call["name"], "arguments": {}})
                self.streamed_args_for_tool.append("")
                self.current_tool_id = i
                deltas.append(DeltaToolCall(
                    id=call_id, type="function", index=i,
                    function=DeltaFunctionCall(name=call["name"]).model_dump(exclude_none=True),
                ))
            self.prev_tool_call_arr[i]["arguments"] = call["arguments"]
            
            if call["closed"] and not self._streamed_calls[i]["args"]:
                encoded = self._dumps(call["arguments"])
                self._streamed_calls[i]["args"] = encoded
                self.streamed_args_for_tool[i] = encoded
                deltas.append(DeltaToolCall(
                    index=i,
                    function=DeltaFunctionCall(arguments=encoded).model_dump(exclude_none=True),
                ))
        new_content = content[len(self._streamed_content) :] if content.startswith(self._streamed_content) else content
        self._streamed_content = content
        new_reasoning = reasoning[len(self._streamed_reasoning) :]
        self._streamed_reasoning = reasoning
        message = DeltaMessage(content=new_content or None, reasoning=new_reasoning or None, tool_calls=deltas)
        return message if message.content or message.reasoning or message.tool_calls else None


ToolParserManager.register_module(["greta", "greta_markers"], module=GretaToolParser)

__all__ = ["GretaToolParser"]
