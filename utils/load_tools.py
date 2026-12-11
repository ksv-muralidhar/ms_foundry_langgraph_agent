import os
import logging
from langchain_mcp_adapters.client import MultiServerMCPClient
from async_lru import alru_cache


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@alru_cache(maxsize=1)
async def get_tools():
    client = MultiServerMCPClient(
    {
        "db_tools": {
            "url": os.getenv("MCP_SERVER_ENDPOINT"),
            "transport": "streamable_http",
            "headers": {"Ocp-Apim-Subscription-Key": os.getenv("MCP_SERVER_AUTH_KEY")}
        },
    }
)
    tools = await client.get_tools()
    logger.info(
        "Loaded %d tool(s)",
        len(tools),
    )
    for t in tools:
        logger.info("Loaded tool: %s", t.name)
    return tools