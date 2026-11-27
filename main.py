import os
import certifi
import requests
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain.tools import tool
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain import hub

from langchain.agents import create_react_agent, AgentExecutor

os.environ["SSL_CERT_FILE"] = certifi.where()
load_dotenv()

groq_api_key = os.getenv("groq_api_key")
tavily_api_key = os.getenv("tavily_api_key")
weatherstack_api_key = os.getenv("weatherstack_api_key")

search_tool = TavilySearchResults(max_results=2)

@tool 
def get_weather_data(city: str) -> str: # this is custom tool that we created 
    """
    Fetch current weather information for a city.
    """

    url = (
        f"https://api.weatherstack.com/current?"
        f"access_key={weatherstack_api_key}&query={city}"
    )

    response = requests.get(url)

    data = response.json()

    if "current" not in data:
        return f"Could not fetch weather data for {city}"
    
    return (
        f"City: {city}\n"
        f"Temperature: {data['current']['temperature']}°C\n"
        f"Weather: {data['current']['weather_descriptions'][0]}\n"
        f"Humidity: {data['current']['humidity']}%"
    )

result = search_tool.invoke("Give me the latest news on AI.")
result

llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0,
    api_key = groq_api_key
)

response = llm.invoke("What year is it?")
response

prompt = hub.pull("hwchase17/react")

prompt

tools = [search_tool, get_weather_data]

agent = create_react_agent(
    llm=llm,
    prompt=prompt,
    tools=tools
)

agent_executor = AgentExecutor(
    agent=agent,
    tools=tools,
    verbose=True,
    handle_parsing_errors = True
)

response = agent_executor.invoke(
    {
        "input": (
            "Tell me the capital of Pakistan?"
            "Then find its current weather."
        )
    }
)

print(response["output"])