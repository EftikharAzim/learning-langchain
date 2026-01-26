from dotenv import load_dotenv

load_dotenv()
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from tavily import TavilyClient
from langchain_tavily import TavilySearch


tavily = TavilyClient()

@tool
def search(query: str) -> str:
    """
    Tool that searches over internet
    
    Args:
        query: The query to search for

    Returns:
        The search results
    """
    print(f"Searching for: {query}")
    return tavily.search(query=query)

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=1.0,  # Gemini 3.0+ defaults to 1.0
    max_tokens=None,
    timeout=None,
    max_retries=2,
)
tools = [search]
# tools = [TavilySearch()] # no custom tool required
agent = create_agent(model=llm, tools=tools)

def main():
    result = agent.invoke({"messages": HumanMessage(content="search 5 latest job postings for AI engineer or Backend engineer which requires 3~4 years of experience in Bangladesh (remote / hybrid role) from linkedin and list their details.")})
    print(result)

if __name__ == "__main__":
    main()