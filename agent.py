import ast
import operator
import os
from datetime import datetime

from dotenv import load_dotenv
from openai import OpenAI


load_dotenv()

client = OpenAI(
    api_key=os.getenv("OPENAI_API_KEY", "ollama"),
    base_url=os.getenv("OPENAI_BASE_URL", "http://localhost:11434/v1")
)

MODEL = os.getenv("OPENAI_MODEL", "llama3.2:3b")

# -----------------------------
# Tool 1: Safe calculator
# -----------------------------

_ALLOWED_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
}


def calculate(expression: str) -> str:
    """Safely evaluate basic arithmetic expressions."""

    try:
        tree = ast.parse(expression, mode="eval")
        result = evaluate_node(tree.body)
        return str(result)
    except Exception:
        return "I could not calculate that expression."


def evaluate_node(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value

    if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_OPERATORS:
        left = evaluate_node(node.left)
        right = evaluate_node(node.right)
        operation = _ALLOWED_OPERATORS[type(node.op)]
        return operation(left, right)

    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -evaluate_node(node.operand)

    raise ValueError("Unsupported expression")


# -----------------------------
# Tool 2: Current time
# -----------------------------

def get_current_time() -> str:
    """Return the current local time."""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


# -----------------------------
# Tool definitions for the LLM
# -----------------------------

tools = [
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": "Calculate a basic arithmetic expression.",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "The arithmetic expression to calculate."
                    }
                },
                "required": ["expression"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_current_time",
            "description": "Get the current local date and time.",
            "parameters": {
                "type": "object",
                "properties": {},
                "required": []
            }
        }
    }
]


def execute_tool(tool_name: str, arguments: dict) -> str:
    if tool_name == "calculate":
        return calculate(arguments["expression"])

    if tool_name == "get_current_time":
        return get_current_time()

    return f"Unknown tool: {tool_name}"

conversation_history = [
    {
        "role": "system",
        "content": (
            "You are a helpful AI agent. "
            "Use the calculator tool only for arithmetic expressions. "
            "Use the current-time tool only for time or date questions. "
            "Do not use tools for names, greetings, or general conversation. "
            "Only use the tools that are explicitly provided. "
            "Never invent a tool name. "
            "Never invent personal information about the user. "
            "Remember facts stated by the user during this conversation."
        )
    }
]
def should_use_tools(user_input: str) -> bool:
    text = user_input.lower()

    time_request = any(
        word in text
        for word in ["time", "date", "day"]
    )

    arithmetic_request = any(
        word in text
        for word in [
            "calculate",
            "plus",
            "minus",
            "multiply",
            "multiplied",
            "times",
            "divide",
            "divided",
            "percent"
        ]
    ) and any(character.isdigit() for character in text)

    direct_math = (
        any(operator in text for operator in ["+", "-", "*", "/", "%"])
        and any(character.isdigit() for character in text)
    )

    return time_request or arithmetic_request or direct_math

def should_use_tools(user_input: str) -> bool:
    text = user_input.lower()

    asks_for_time = any(
        word in text
        for word in ["time", "date", "day"]
    )

    asks_for_math = any(
        word in text
        for word in [
            "calculate",
            "plus",
            "minus",
            "multiply",
            "multiplied",
            "times",
            "divide",
            "divided",
            "percent"
        ]
    ) and any(character.isdigit() for character in text)

    uses_math_operator = (
        any(symbol in text for symbol in ["+", "-", "*", "/", "%"])
        and any(character.isdigit() for character in text)
    )

    return asks_for_time or asks_for_math or uses_math_operator

def run_agent(user_input: str) -> str:
    conversation_history.append(
        {
            "role": "user",
            "content": user_input
        }
    )

    messages = conversation_history

    while True:
        request_parameters = {
            "model": MODEL,
            "messages": messages,
            "temperature": 0
        }

        if should_use_tools(user_input):
            request_parameters["tools"] = tools
            request_parameters["tool_choice"] = "auto"

        print("[Agent is thinking...]")

        response = client.chat.completions.create(
        **request_parameters
        )

        assistant_message = response.choices[0].message

        conversation_history.append(
            assistant_message.model_dump(exclude_none=True)
        )

        # No tool call: return the final response
        if not assistant_message.tool_calls:
            return assistant_message.content or ""

        # Execute every requested tool call
        for tool_call in assistant_message.tool_calls:
            tool_name = tool_call.function.name
            arguments = tool_call.function.arguments

            import json
            parsed_arguments = json.loads(arguments)

            print(f"\n[Agent used tool: {tool_name}]")

            tool_result = execute_tool(tool_name, parsed_arguments)

            conversation_history.append(
                {
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": tool_result
                }
            )


def main():
    print("Day 1 Agent is running.")
    print("Try: What is 25 * 18?")
    print("Try: What time is it?")
    print("Type 'exit' to stop.")
    print()

    while True:
        user_input = input("You: ").strip()

        if user_input.lower() in {"exit", "quit"}:
            print("Goodbye!")
            break

        if not user_input:
            continue

        try:
            answer = run_agent(user_input)
            print(f"Agent: {answer}\n")
        except Exception as error:
            print(f"Error: {error}\n")


if __name__ == "__main__":
    main()