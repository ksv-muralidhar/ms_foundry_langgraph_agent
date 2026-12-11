from agent import get_sql_generation_agent


async def create_graph():
    return await get_sql_generation_agent()
