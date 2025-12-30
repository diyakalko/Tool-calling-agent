from tools.time_tool import TimeTool


class AdditionTool(TimeTool):
    name = "addition_tool"
    description = "Adds two numbers together."
    # Define parameters so the model knows what inputs to provide
    parameters = ["a", "b"]

    def run(self, **kwargs):
        # Extract a and b from the kwargs dictionary
        # Using .get() prevents the code from crashing if a key is missing
        a = kwargs.get("a", 0)
        b = kwargs.get("b", 0)
        return a + b


# Instantiate the tool
tool = AdditionTool()