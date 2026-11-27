import os
import certifi
import requests
import streamlit as st
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain.tools import tool
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain import hub

from langchain.agents import create_react_agent, AgentExecutor

os.environ["SSL_CERT_FILE"] = certifi.where()
load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")
WEATHERSTACK_API_KEY = os.getenv("WEATHERSTACK_API_KEY")

search_tool = TavilySearchResults(max_results=2)

@tool 
def get_weather_data(city: str) -> str: # this is custom tool that we created 
    """
    Fetch current weather information for a city.
    """

    url = (
        f"https://api.weatherstack.com/current?"
        f"access_key={WEATHERSTACK_API_KEY}&query={city}"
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

# Commented out so Streamlit doesn't run extra API calls on every interaction
# result = search_tool.invoke("Give me the latest news on AI.")
# result

llm = ChatGroq(
    model="qwen/qwen3.8-27b", # i shifted to this model as the openai/gpt-oss-120b and openai/gpt-oss-20b have native tool calls so we have to shift to chatprompttemplate and create_tool_calling_agent so this sends the tool schema in the api call.
    temperature=0,
    api_key = GROQ_API_KEY
)

# response = llm.invoke("What year is it?")
# response

prompt = hub.pull("hwchase17/react")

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

# ---------------- STREAMLIT UI ----------------

st.set_page_config(page_title="LangChain ReAct Agent", page_icon="🤖")
st.title("LangChain ReAct Agent")
st.caption("Powered by Groq, Tavily Search, and Weatherstack")

with st.sidebar:
    st.subheader("Available Tools")
    st.markdown("- **Tavily Search** (Web search)\n- **Weather Tool** (Current city weather)")
    if st.button("Clear Chat"):
        st.session_state.messages = []
        st.rerun()

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if user_input := st.chat_input("Ask something (e.g., Tell me the capital of Pakistan and its current weather)"):
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                response = agent_executor.invoke({"input": user_input})
                output = response["output"]
                st.markdown(output)
                st.session_state.messages.append({"role": "assistant", "content": output})
            except Exception as e:
                st.error(f"Error: {e}")