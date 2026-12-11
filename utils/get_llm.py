# import os
# from azure.ai.projects import AIProjectClient
# from azure.identity import DefaultAzureCredential, get_bearer_token_provider
# from langchain_openai import ChatOpenAI
# from dotenv import load_dotenv
# load_dotenv()


# project_endpoint = os.environ["FOUNDRY_PROJECT_ENDPOINT"].rstrip("/")
# deployment = os.environ.get("AZURE_AI_MODEL_DEPLOYMENT_NAME")
# credential = DefaultAzureCredential()
# project = AIProjectClient(endpoint=project_endpoint, credential=credential)
# openai_client = project.get_openai_client()
# _AZURE_AI_SCOPE = "https://ai.azure.com/.default"


# def get_llm_instance() -> ChatOpenAI:
#     token_provider = get_bearer_token_provider(credential, _AZURE_AI_SCOPE)
#     return ChatOpenAI(
#         model=deployment,
#         base_url=str(openai_client.base_url),
#         api_key=token_provider,
#         use_responses_api=True,
#         output_version="responses/v1",
#         store=False,
#     )


from langchain_openai import ChatOpenAI
import os
from dotenv import load_dotenv

load_dotenv()

def get_llm_instance(model: str="gpt-5.4-mini"):
    model = ChatOpenAI(
        model=model,
        temperature=0.2,
        max_tokens=None,
        timeout=None,
        max_retries=2
    )
    return model