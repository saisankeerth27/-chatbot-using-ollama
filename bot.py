import streamlit as st
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_ollama import ChatOllama

# =========================================================
# Streamlit Page Config
# =========================================================

st.set_page_config(
    page_title="Sankeerth AI Bot",
    page_icon="🤖",
    layout="centered"
)

st.title("🤖 Sankeerth AI Bot")
st.caption("Built by Sai Sankeerth • Powered by Ollama • LangChain • Open-Source LLMs")

# =========================================================
# Sidebar Settings
# =========================================================

st.sidebar.header("⚙️ Bot Settings")

model_name = st.sidebar.selectbox(
    "Select Model",
    ["llama3", "mistral", "gemma"]
)

temperature = st.sidebar.slider(
    "Temperature (Creativity)",
    min_value=0.0,
    max_value=1.0,
    value=0.7
)

system_prompt = st.sidebar.text_area(
    "System Prompt",
    "You are Sankeerth AI, a personal AI assistant created by Sai Sankeerth. "
    "Explain concepts clearly, practically, and in a beginner-friendly way."
)

st.sidebar.markdown("---")
st.sidebar.markdown("🚀 Personal AI Assistant by Sai Sankeerth")

# =========================================================
# Chat Memory (Session)
# =========================================================

if "messages" not in st.session_state:
    st.session_state.messages = []

# =========================================================
# Prompt Template
# =========================================================

prompt = ChatPromptTemplate.from_messages(
    [
        ("system", system_prompt),
        ("human", "{question}")
    ]
)

# =========================================================
# LLM Chain
# =========================================================

def generate_response(question):
    llm = ChatOllama(
        model=model_name,
        temperature=temperature
    )

    output_parser = StrOutputParser()
    chain = prompt | llm | output_parser

    return chain.invoke({"question": question})

# =========================================================
# Display Chat History
# =========================================================

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# =========================================================
# User Input
# =========================================================

user_input = st.chat_input("Ask Sankeerth AI anything...")

if user_input:
    # Show user message
    st.session_state.messages.append(
        {"role": "user", "content": user_input}
    )
    with st.chat_message("user"):
        st.markdown(user_input)

    # Generate response
    response = generate_response(user_input)

    # Show assistant response
    st.session_state.messages.append(
        {"role": "assistant", "content": response}
    )
    with st.chat_message("assistant"):
        st.markdown(response)