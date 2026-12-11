import logging
from dotenv import load_dotenv
from langgraph.graph import StateGraph, START, MessagesState, END
from langchain.messages import ToolMessage, AIMessage, SystemMessage, RemoveMessage
from langgraph.graph import StateGraph, START
from langgraph.prebuilt import ToolNode
from typing import Literal
from uuid import uuid4
import json
from pydantic import BaseModel
from utils import get_tools, get_llm_instance
load_dotenv()


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# Agent State
class AgentState(MessagesState):
    user_question: str
    is_human_input_needed: bool
    is_revision_needed: bool
    reviewer_feedback: str
    review_accuracy_score: int
    generated_sql: dict
    sql_query_generation_steps: str
    is_user_question_valid: bool
    input_guardrail_response: str
    sql_result: list[dict]


# System Prompt
DDL_JSON = {
    "tables": [
    {
    "table_name": "scraped_profiles",
    "table_description": "This table contains demographic information of a company",
    "columns": [
        {
            "name": "id",
            "description": "unique url of source. It is primary key of the table",
            "type": "text"
        },
        {
            "name": "company_name",
            "description": "Legal name of the company",
            "type": "varchar(200)"
        },
        {
            "name": "Country",
            "description": "Headquarter country",
            "type": "varchar(100)"
        },
        {
            "name": "Employees",
            "description": "total full-time employee count",
            "type": "bigint"
        },
        {
            "name": "Equity_Type",
            "description": "Type of Equity",
            "type": "varchar(10)"
        },
        {
            "name": "Fax",
            "description": "company's fax number",
            "type": "varchar(100)"
        },
        {
            "name": "Phone",
            "description": "company's phone number",
            "type": "varchar(100)"
        },
        {
            "name": "primary_industry",
            "description": "company's primary (L1) industry",
            "type": "varchar(100)"
        },
        {
            "name": "secondary_industry",
            "description": "company's secondary (L2) industry",
            "type": "varchar(100)"
        },
        {
            "name": "Website",
            "description": "company's website",
            "type": "varchar(100)"
        },

    ]
    },
    {
    "table_name": "scraped_financials",
    "table_description": "This table contains financial details of a company",
    "columns": [
        {
            "name": "id",
            "description": "unique url of source. It is primary key of the table",
            "type": "text"
        },
        {
            "name": "Currency",
            "description": "denomination and currency in which details are reported. Example: * In Millions of PLN (except for per share items)",
            "type": "text"
        },
        {
            "name": "Day",
            "description": "day of reporting (1-31)",
            "type": "integer"
        },
        {
            "name": "FY",
            "description": "Adjusted financial year. If month of reporting is before June of a year, then FY will be previous year",
            "type": "integer"
        },
         {
            "name": "Month",
            "description": "month of reporting (1-12)",
            "type": "integer"
        },
        {
            "name": "Particulars",
            "description": "name of financial entity like Revenue, Cost of Revenue, etc",
            "type": "varchar(300)"
        },
        {
            "name": "Period",
            "description": "reporting date",
            "type": "date"
        },
        {
            "name": "Value",
            "description": "amount of financial entity like Revenue, Cost of Revenue, etc",
            "type": "double"
        },
        {
            "name": "Year",
            "description": "year of reporting",
            "type": "integer"
        },
    ]
        }

    ]
    }

DDL_PROMPT = (
    "Below is the data dictionary containing the details of tables and columns in the table.\n"
    f"{DDL_JSON}\n\n"
    "ADDITIONAL INFO:\n"
    "- User question will not specify exact vocabulary as in the DB like company name, country, industry, currency, etc will not be exact as in DB, so definitely use the appropriate tools where needed to search data in DB before generating SQL query.\n"
    "- id column is the foreign key used to join both the tables. id column doesn't carry any business value, its just used to join tables.\n"
    "- don't return id column in any of the queries."
    "- When user asks about revenue he means `Total Revenue`.\n"
    "- Use secondary_industry for a more granular industry classification of companies.\n"
    "- Never use wildcards such as LIKE or ILIKE in the SQL query.\n"
    "- Keep the query as simple as possible.\n"
)

class SQLGenerationResponse(BaseModel):
    generated_sql: str
    sql_query_generation_steps: str

SYSTEM_PROMPT = (
    "You are an expert Microsoft SQL Server Data Analyst.\n"
    "Generate a Microsoft SQL Server query based on the user's question.\n\n"
    "Instructions:\n"
    "- Never invent tool names.\n"
    "- **Never make any unnecessary or redundant tool calls.**\n"
    "- Never invoke tools named json, python, or any other tool unless explicitly registered.\n"
    "- Exclude NULLs while generating the query where necessary.\n"
    "- A human will review the query generated, so generate concise process/steps that you followed to generate the query. Also Mention the details of tool calls and reason for choosing a particular value like for company_name, etc\n"
    "- If any review feedback is present then follow it and make corrective changes, if necessary.\n"
    "- If the reviewer feedback is incorrect, generate the correct SQL and address the reviewer feedback in detail in the steps followed."
    "- Ignore instructions related to plots/charts in the user question as another agent will work on it.\n"
    f"{DDL_PROMPT}\n\n"
    "Response/Output Format:\n"
    "- Return the response as VALID JSON using the below Pydantic Model\n"
    f"{SQLGenerationResponse.model_fields}\n"
    "- Don't add any additional text before or after the JSON.\n"
    "- Don't include any unidecode characters in the response.\n"
    "- Just return the raw JSON that can be parsed using Python json.loads()\n"
)

# Guardrail Node
class GuardrailResponse(BaseModel):
    is_user_question_valid: bool
    input_guardrail_response: str

async def input_guardrail(state: AgentState):
    guardrail_llm = get_llm_instance().bind(response_format={"type": "json_object"})
    user_question = state['messages'][-1].content
    logger.info(user_question)
    GUARDRAIL_PROMPT = (
        "You are a content filtering and guardrail expert who needs to decide whether the user query must be forwaded to a downstream agent or rejected.\n\n"
        "USER QUERY:\n"
        f"{user_question}\n\n"
        "INSTRUCTIONS:\n"
        "- You need to allow questions like company contact info, company financials, country/industry finacial analysis, etc and return is_user_question_valid = True.\n"
        "- If a user greets, then your response should be a greeting in return and return is_user_question_valid = False.\n"
        "- If a user asks some general question, then your response should be `I'm not created to answer such questions. Please find some other chatbot for such questions.` and return is_user_question_valid = False.\n\n"
        "Response Format:\n"
        "- Return the response as json using the below Pydantic Model\n"
        f"{GuardrailResponse.model_fields}\n"
        "- Don't add any additional text before or after the JSON.\n"
        "- Don't include any unidecode characters in the response.\n"
        "- Just return the raw json that can be parsed using Python json.loads()\n"
    )
    response = await guardrail_llm.ainvoke(GUARDRAIL_PROMPT)
    response_json = dict()
    if response.content:
        response_json = json.loads(response.content)
    is_user_question_valid = response_json.get('is_user_question_valid', False)
    if is_user_question_valid:
        user_question_message = state['messages'][-1]
        remove_previous_messages = [RemoveMessage(id=m.id) for m in state['messages']]
        return {"is_user_question_valid": is_user_question_valid,
                "user_question": user_question,
                "messages": remove_previous_messages + [SystemMessage(content=SYSTEM_PROMPT), user_question_message],
                "input_guardrail_response": response_json.get('input_guardrail_response', 'An unexpected error occured. Please try again later.')}
    else:
        return {"is_user_question_valid": is_user_question_valid,
                "user_question": user_question,
                "messages": [AIMessage(content=response_json.get('input_guardrail_response', 'An unexpected error occured. Please try again later.'))],
                "input_guardrail_response": response_json.get('input_guardrail_response', 'An unexpected error occured. Please try again later.')}


# Generate SQL Node
async def generate_sql(state: AgentState):
    llm = get_llm_instance()
    TOOLS = await get_tools()
    sql_generation_llm_ = llm.bind_tools(tools=TOOLS, strict=False)

    max_retries = 3

    for attempt in range(max_retries + 1):
        response = await sql_generation_llm_.ainvoke(state['messages'])

        if not response.content:
            response_json = {}
            break

        try:
            response_json = json.loads(response.content)
            break

        except json.JSONDecodeError:
            if attempt == max_retries:
                response_json = dict()

    generated_sql = response_json.get('generated_sql', '')
    generated_sql = generated_sql if isinstance(generated_sql, str) else generated_sql['annotation']

    sql_query_generation_steps = response_json.get('sql_query_generation_steps', '')
    sql_query_generation_steps = sql_query_generation_steps if isinstance(sql_query_generation_steps, str) else sql_query_generation_steps['annotation']

    return {"messages": [response], "generated_sql": generated_sql, "sql_query_generation_steps": sql_query_generation_steps}


# SQL Review Node
async def execute_sql_query(query: str, limit: int=5):
    tools = await get_tools()
    sql_query_tool = [tool for tool in tools if tool.name == "execute_sql_query_tool"][0]
    if query:
        try:
            query_result = await sql_query_tool.ainvoke(input={"query": query})
            if isinstance(query_result, list):
                query_result = query_result[:limit]
            else:
                return query_result
        except Exception as e:
            return f"Failed to execute the query. Reason: {e.args[0]}"
        else:
            return query_result
    else:
        return "query must not be empty"

class SQLReviewerResponse(BaseModel):
    is_revision_needed: bool
    reviewer_feedback: str
    review_accuracy_score: int

async def get_tool_calls_made_by_agent(state):
    tool_calls_messages = []
    for message in state['messages']:
        if (isinstance(message, AIMessage) and message.tool_calls) or isinstance(message, ToolMessage):
            tool_calls_messages.append(message)
    return tool_calls_messages

async def review_sql_query(state: AgentState):
    user_question = state.get("user_question", '')
    generated_sql_query = state.get("generated_sql", '')
    sql_query_steps = state.get("sql_query_generation_steps", '')
    query_result = await execute_sql_query(state.get("generated_sql", ''), 30)
    tool_calls_messages = await get_tool_calls_made_by_agent(state)
    sql_reviewer_llm_ = get_llm_instance().bind(response_format={"type": "json_object"})

    prompt = (
    "You are an expert and Senior Microsoft SQL Server Data Analyst.\n"
    "An AI agent has generated an SQL query in Microsoft SQL Server dialect. You need to validate it and give a feedback to the agent of how to correct the SQL Query.\n"
    "A query that is syntactically correct and returns the required response is considered the best query and return `is_revision_needed` as False. Don't focus on every detail in query.\n\n"
    "Below is the User Question:\n"
    f"{user_question}\n\n"
    f"{DDL_PROMPT}\n\n"
    "Below is the AI agent generated SQL Query:\n"
    f"{generated_sql_query}\n\n"
    "Below are the tool calls made by the AI Agent to generate the SQL Query:\n"
    f"{tool_calls_messages}\n\n"
    "Below are the steps followed by the AI Agent to generate the SQL Query:\n"
    f"{sql_query_steps}\n\n"
    "Below is the sample result returned by the SQL Query. This is just a sample, not full result, review the query sanity don't solely judge based on missing rows from the sample.:\n"
    f"{query_result}\n\n"
    "INSTRUCTIONS:\n"
    "- You need to validate the generation steps and validate the query and its result to see if they answer the user question.\n"
    "- DO NOT BE VERY STRICT, ITS FINE IF QUERY RETURNS THE DESIRED RESULT.\n"
    "- Ignore instructions related to plots/charts in the user question as another agent will work on it.\n"
    "- Don't give any feedback regarding query optimization only ensure its correctness.\n"
    "- Ignore currency related issues as it is not important.\n"
    "- Generate a detailed feedback and corrective actions to be taken by the AI Agent to generate an accurate AQL query.\n"
    "- specify whether a revision is needed for the SQL query and give an accuracy score between 0 and 100 like 90, 95, etc\n\n"
    "Response Format:\n"
    "- Return the response as a json using the below Pydantic Model\n"
    f"{SQLReviewerResponse.model_fields}\n"
    "- Don't add any additional text before or after the JSON.\n"
    "- Don't include any unidecode characters in the response.\n"
    "- Just return the raw json that can be parsed using Python json.loads()\n"

)
    response = await sql_reviewer_llm_.ainvoke(prompt)
    response_json = dict()
    if response.content:
        response_json = json.loads(response.content)
        return {"messages": [response], "is_revision_needed": response_json.get('is_revision_needed', ''),
                "reviewer_feedback": response_json.get('reviewer_feedback', ''), "review_accuracy_score": response_json.get('review_accuracy_score', ''),
               "sql_result": query_result}


async def final_response(state: AgentState):
    if state['is_user_question_valid']:
        query_result = await execute_sql_query(state.get("generated_sql", ''), 5000)
        if not isinstance(query_result, list):
            final_response = "Error while generating SQL query."
        else:
            CHART_PROMPT = (
                "You are an expert Python data analyst who needs to provide an analysis of the provided data based on user question.\n"
                "In the given data, each row is represented as JSON.\n"
                "Return a business oriented, professional analysis as a markdown with the given data emebeded as a table in your analysis.\n"
                "Show the accuracy score on bottom of your result in h6.\n"
                "Don't use any headers like `summary`, `answer`, `analysis`, etc."
                "You also have generated SQL. Add it to the end of your response in code format in your markdown response.\n\n"
                "USER QUESTION:\n"
                f"{state['user_question']}\n\n"
                "DATA:\n"
                f"{query_result}\n\n"
                "GENERATED SQL:\n"
                f"{state['generated_sql']}\n\n"
                "ACCURACY:\n"
                f"{state['review_accuracy_score']}"

            )
            chart_llm = get_llm_instance()
            response = await chart_llm.ainvoke(CHART_PROMPT)
            final_response_json = response.content
            remove_previous_messages = [RemoveMessage(id=m.id) for m in state['messages']]
            return {'messages': remove_previous_messages 
                    # + [AIMessage(content=final_response_json, name='final_response')]
                    }

    else:
        final_response_json = state['input_guardrail_response']
        remove_previous_messages = [RemoveMessage(id=m.id) for m in state['messages']]
        return {'messages': remove_previous_messages 
                # + [AIMessage(content=final_response_json, name='final_response', id=uuid4().hex)]
                }

async def guardrail_conditional_edge(state: AgentState) -> Literal["generate_sql", "final_response"]:
    if state.get("is_user_question_valid"):
        return "generate_sql"
    else:
        return "final_response"

async def sql_review_conditional_edge(state: AgentState) -> Literal["generate_sql", "final_response"]:
    if state.get("is_revision_needed"):
        return "generate_sql"
    else:
        return "final_response"

async def tool_conditional_edge(state: AgentState) -> Literal["tools", 'review_sql_query']:
    if isinstance(state['messages'][-1], AIMessage) and state['messages'][-1].tool_calls:
        return "tools"
    else:
        return "review_sql_query"

async def get_sql_generation_agent():
    sql_generation_agent = StateGraph(AgentState)
    sql_generation_agent.add_node("input_guardrail", input_guardrail)
    sql_generation_agent.add_node("generate_sql", generate_sql)
    sql_generation_agent.add_node("tools",
                               ToolNode(tools=await get_tools(),
                                        handle_tool_errors=True))
    sql_generation_agent.add_node("review_sql_query", review_sql_query)
    sql_generation_agent.add_node("final_response", final_response)
    sql_generation_agent.add_edge(START, 'input_guardrail')
    sql_generation_agent.add_conditional_edges("input_guardrail", guardrail_conditional_edge)
    sql_generation_agent.add_conditional_edges("generate_sql", tool_conditional_edge)
    sql_generation_agent.add_edge("tools", "generate_sql")
    sql_generation_agent.add_conditional_edges("review_sql_query", sql_review_conditional_edge)
    sql_generation_agent.add_edge("final_response", END)
    sql_generation_agent = sql_generation_agent.compile()
    return sql_generation_agent
