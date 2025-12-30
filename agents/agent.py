# agents/agent.py
from __future__ import annotations

import ast
import json
import logging
import re
import shlex
import time
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())


class ToolRegistry:
    def __init__(self) -> None:
        self.tools: Dict[str, Any] = {}

    def register(self, tool: Any) -> None:
        if not hasattr(tool, "name"):
            raise ValueError("Tool must have a name attribute")
        self.tools[tool.name] = tool
        logger.info("Registered tool: %s", tool.name)

    def get(self, name: str) -> Optional[Any]:
        return self.tools.get(name)

    def schema(self) -> List[Dict[str, Any]]:
        return [
            {
                "name": t.name,
                "description": getattr(t, "description", ""),
                "parameters": getattr(t, "parameters", {}),
            }
            for t in self.tools.values()
        ]


class Agent:
    TOOL_RE = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL | re.IGNORECASE)

    def __init__(self, llm: Any, registry: ToolRegistry, max_steps: int = 8) -> None:
        self.llm = llm
        self.registry = registry
        self.max_steps = max_steps
        # optional: TTL for tool results in seconds (not used here but left for extension)
        self.tool_ttl = int(0)

    # ---------- Parsing ----------
    def _safe_parse(self, text: str) -> Optional[Any]:
        for fn in (json.loads, ast.literal_eval):
            try:
                return fn(text)
            except Exception:
                continue
        try:
            return json.loads(text.replace("'", '"'))
        except Exception:
            return None

    def _parse_block(self, block: str) -> Optional[Dict[str, Any]]:
        block = block.strip()

        parsed = self._safe_parse(block)
        if isinstance(parsed, dict) and "name" in parsed:
            return {"name": parsed["name"], "arguments": parsed.get("arguments", {})}

        # raw name like: get_time
        simple = re.fullmatch(r"[A-Za-z0-9_\-]+", block)
        if simple:
            return {"name": block, "arguments": {}}

        # name(arg=value,..) or name("positional")
        m = re.match(r"^([A-Za-z0-9_\-]+)\((.*)\)$", block)
        if m:
            name = m.group(1)
            arg_str = m.group(2)
            parsed_args = self._safe_parse(arg_str)
            if isinstance(parsed_args, dict):
                return {"name": name, "arguments": parsed_args}
            try:
                tokens = shlex.split(arg_str)
            except Exception:
                tokens = arg_str.split()
            if len(tokens) == 1:
                return {"name": name, "arguments": {"filename": tokens[0]}}
            return {"name": name, "arguments": {"args": tokens}}

        return None

    def _extract_tool_calls(self, content: str) -> List[Dict[str, Any]]:
        calls = []
        for blk in self.TOOL_RE.findall(content):
            parsed = self._parse_block(blk)
            if parsed:
                calls.append(parsed)
        return calls

    # ---------- Loop ----------
    def run(self, user_query: str) -> str:
        # Build a system prompt that explicitly instructs the model how tool outputs appear
        # and shows a short example for file-reading + extraction.
        tools_schema = self.registry.schema()
        example = (
            "Example (how to call tools and use results):\n\n"
            "User: who wrote my_file.txt?\n\n"
            "Assistant should respond with a tool call only:\n"
            "<tool_call>{\"name\":\"read_file\",\"arguments\":{\"filename\":\"my_file.txt\"}}</tool_call>\n\n"
            "Agent runs the tool and then appends a tool message like:\n"
            "role: \"tool\" content: {\"tool\":\"read_file\",\"result\":{\"filename\":\"my_file.txt\",\"content\":\"My name is Diya Ali and I am the writer of this code\"}}\n\n"
            "Now the assistant MUST extract the answer from the tool result and reply concisely:\n"
            "Assistant: Diya Ali wrote the file.\n\n"
            "Rules:\n"
            "- Always call a tool if needed (e.g., to read files).\n"
            "- After a tool returns structured output (role 'tool'), extract the requested facts and answer directly.\n"
            "- Do not simply repeat the entire file content unless the user asked to quote it verbatim.\n"
            "- If the user asks to transform or compute on the content (e.g., 'find the author' or 'count words'), do that using the 'content' field.\n"
        )

        system_content = (
            "You are a tool-using assistant. You may call zero, one, or multiple tools in a single reply.\n"
            "For each tool call, emit EXACTLY a block like:\n"
            "<tool_call>{\"name\":\"tool_name\",\"arguments\":{...}}</tool_call>\n\n"
            "Tool outputs will be provided back to you as role='tool' JSON messages with structure:\n"
            "  {\"tool\":\"tool_name\", \"result\": <structured JSON>}\n\n"
            "Use the 'result' fields to answer the user's question. Extract entities or facts when asked.\n\n"
            f"Available tools: {json.dumps(tools_schema)}\n\n"
            + example
        )

        messages = [
            {"role": "system", "content": system_content},
            {"role": "user", "content": user_query},
        ]

        # tool_memory persists structured results during this run
        tool_memory: Dict[str, Any] = {}

        for step in range(self.max_steps):
            logger.info("Agent step %d", step + 1)

            try:
                # IMPORTANT: do not use a stop token that stops at the first </tool_call>
                resp = self.llm.create_chat_completion(messages=messages, temperature=0.0)
                reply = resp["choices"][0]["message"]["content"]
            except Exception as e:
                logger.exception("LLM error: %s", e)
                return f"LLM error: {e}"

            # record assistant reply
            messages.append({"role": "assistant", "content": reply})

            # find zero or more tool calls
            tool_calls = self._extract_tool_calls(reply)

            # If no tool calls, this is the final answer — return it
            if not tool_calls:
                return reply

            # For each tool call, run tool, append role:'tool' message with structured JSON result
            for call in tool_calls:
                name = call["name"]
                args = call.get("arguments", {}) or {}
                logger.info("Tool requested: %s %s", name, args)

                tool = self.registry.get(name)
                if tool is None:
                    result = {"error": f"unknown tool {name}"}
                else:
                    try:
                        result = tool.run(**args)
                    except Exception as e:
                        result = {"error": str(e)}

                # persist into memory
                tool_memory[name] = result

                # append structured tool message so the model can reason
                try:
                    messages.append(
                        {"role": "tool", "content": json.dumps({"tool": name, "result": result}, ensure_ascii=False)}
                    )
                except Exception:
                    # fallback to a string-converted message if JSON fails
                    messages.append({"role": "tool", "content": str({"tool": name, "result": result})})

            # After running tools, append a concise system summary so model can easily notice available facts
            try:
                summary = json.dumps(tool_memory, ensure_ascii=False, sort_keys=True)
            except Exception:
                summary = str(tool_memory)
            messages.append({"role": "system", "content": "Tool results so far: " + summary})

            # next iteration: call LLM again; the LLM now receives the tool outputs (role 'tool') and the system summary
            # and should produce either a final answer or additional tool calls.

        return "Stopped after max steps."
