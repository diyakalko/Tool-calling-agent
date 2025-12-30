# tools/file_tool.py
import os
from .tool_base import BaseTool


class ReadFileTool(BaseTool):
    name = "read_file"
    description = "Read a UTF-8 text file (safe basename only). Returns structured output."
    parameters = {"filename": "string"}

    def run(self, filename: str = "", **kwargs):
        if not filename:
            return {"error": "No filename provided."}
        safe_name = os.path.basename(filename)
        if not os.path.exists(safe_name):
            return {"error": f"File '{safe_name}' not found."}
        try:
            with open(safe_name, "r", encoding="utf-8") as f:
                content = f.read()
            return {"filename": safe_name, "content": content}
        except Exception as e:
            return {"error": f"Error reading '{safe_name}': {e}"}


tool = ReadFileTool()
