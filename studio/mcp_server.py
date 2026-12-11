"""Entry point of the MCP server (stdio) for AI coding assistants:  <python> "<this file>"."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from studio.mcp import main  # noqa: E402

if __name__ == "__main__":
    main()
