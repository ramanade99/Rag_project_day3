"""Run one MCP server over stdio:  python -m hcgrag.mcp_servers clinical-terminology|azure-cosmos-graph|telemetry-store"""
import sys

from ..runtime import Runtime
from .servers import BUILDERS

if __name__ == "__main__":
    name = sys.argv[1] if len(sys.argv) > 1 else ""
    if name not in BUILDERS:
        sys.exit(f"usage: python -m hcgrag.mcp_servers [{'|'.join(BUILDERS)}]")
    BUILDERS[name](Runtime()).run(transport="stdio")
