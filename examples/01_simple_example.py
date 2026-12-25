#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "smolagents[openai,mcp]>=1.26.2",
#     "rich>=15.0.0",
#     "python-dotenv>=1.2.4",
# ]
# ///
"""
Simple ClearML Analysis Example with Smolagents

A minimal example showing how to use the ClearML MCP server with smolagents
and Gemini to analyze ML experiments.
"""

import os
from pathlib import Path

from mcp import StdioServerParameters

REPO_ROOT = Path(__file__).resolve().parents[1]

# Load environment variables from .env file
try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    print("dotenv package not found, skipping.")

# Set up Gemini API key
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")
if not GEMINI_API_KEY:
    raise ValueError("GEMINI_API_KEY environment variable not set")

from smolagents import CodeAgent, MCPClient, OpenAIServerModel


def main():
    """Simple example of ClearML analysis with smolagents."""
    print("🔬 Simple ClearML Analysis Example")
    print("=" * 40)

    # Initialize Gemini model
    model = OpenAIServerModel(
        model_id="gemini-3.8-flash",
        api_base="https://generativelanguage.googleapis.com/v1beta/openai/",
        api_key=GEMINI_API_KEY,
    )

    # Configure ClearML MCP server
    clearml_server_params = StdioServerParameters(
        command="uv",
        args=["run", "--project", str(REPO_ROOT), "clearml-mcp"],
        env={**os.environ, "CLEARML_MCP_MODE": "read"},
    )

    # Connect to ClearML MCP server and create agent
    with MCPClient(clearml_server_params) as tools:
        agent = CodeAgent(
            tools=tools,
            model=model,
            add_base_tools=False,
        )

        # Simple analysis query
        query = "List all available ClearML projects and tell me what you find."

        print(f"🤖 Agent Query: {query}")
        print("-" * 40)

        try:
            result = agent.run(query)
            print(f"✅ Result: {result}")
        except Exception as e:
            print(f"❌ Error: {e}")
            print("Make sure ClearML is configured and clearml-mcp is available.")


if __name__ == "__main__":
    main()
