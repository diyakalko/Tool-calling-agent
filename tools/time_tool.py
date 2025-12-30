# tools/time_tool.py
from datetime import datetime, timezone
from .tool_base import BaseTool


class TimeTool(BaseTool):
    name = "get_time"
    description = "Return the current local time as structured data (hour, minute, raw string, iso)."
    parameters = {}

    def run(self, **kwargs):
        now = datetime.now()
        return {
            "hour": now.hour,
            "minute": now.minute,
            "raw": now.strftime("%I:%M %p"),
            "iso": now.replace(microsecond=0).isoformat()
        }


tool = TimeTool()
