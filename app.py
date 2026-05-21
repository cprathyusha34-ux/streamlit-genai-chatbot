import os
import streamlit as st
from dotenv import load_dotenv

# OpenAI
from openai import OpenAI

# Gemini
import google.generativeai as genai

# Groq
from groq import Groq

# Ollama
import ollama

# ----------------------------
# Load environment variables
# ----------------------------
load_dotenv()

# ----------------------------
# API Clients
# ----------------------------
openai_client = OpenAI(
    api_key=os.getenv("OPENAI_API_KEY")
)

groq_client = Groq(
    api_key=os.getenv("GROQ_API_KEY")
)

genai.configure(
    api_key=os.getenv("GEMINI_API_KEY")
)

# ----------------------------
# Streamlit Page Config
# ----------------------------
st.set_page_config(
    page_title="Multi-Model Chatbot",
    page_icon="🤖",
    layout="centered"
)

st.title("🤖 Multi-Model Chatbot")

# ----------------------------
# Providers and Models
# ----------------------------
providers = {
    "OpenAI": [
        "gpt-3.5-turbo",
        "gpt-4.1"
    ],
    "Gemini": [
        "gemini-2.5-flash",
        "gemini-2.5-pro"
    ],
    "Groq": [
        "llama-3.1-8b-instant",
        "llama-3.3-70b-versatile"
    ],
    "Ollama": [
        "llama3.1",
        "gemma3"
    ]
}

# ----------------------------
# Sidebar
# ----------------------------
st.sidebar.header("Settings")

provider = st.sidebar.selectbox(
    "Select Provider",
    list(providers.keys())
)

model = st.sidebar.selectbox(
    "Select Model",
    providers[provider]
)

# ----------------------------
# Session State for Chat
# ----------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []

# ----------------------------
# Display Chat History
# ----------------------------
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# ----------------------------
# Provider Functions
# ----------------------------
def ask_openai(messages, model):
    response = openai_client.chat.completions.create(
        model=model,
        messages=messages
    )

    return response.choices[0].message.content


def ask_gemini(prompt, model):
    gemini_model = genai.GenerativeModel(model)
    response = gemini_model.generate_content(prompt)

    return response.text


def ask_groq(messages, model):
    response = groq_client.chat.completions.create(
        model=model,
        messages=messages
    )

    return response.choices[0].message.content


def ask_ollama(messages, model):
    response = ollama.chat(
        model=model,
        messages=messages
    )

    return response["message"]["content"]

# ----------------------------
# Chat Input
# ----------------------------
user_input = st.chat_input("Type your message...")

if user_input:

    # Add user message
    st.session_state.messages.append(
        {
            "role": "user",
            "content": user_input
        }
    )

    # Display user message
    with st.chat_message("user"):
        st.markdown(user_input)

    # Assistant response
    with st.chat_message("assistant"):

        with st.spinner("Thinking..."):

            try:

                # OpenAI + Groq + Ollama use messages format
                if provider == "OpenAI":

                    reply = ask_openai(
                        st.session_state.messages,
                        model
                    )

                elif provider == "Groq":

                    reply = ask_groq(
                        st.session_state.messages,
                        model
                    )

                elif provider == "Ollama":

                    reply = ask_ollama(
                        st.session_state.messages,
                        model
                    )

                # Gemini uses prompt format
                elif provider == "Gemini":

                    prompt = "\n".join(
                        [
                            f"{m['role']}: {m['content']}"
                            for m in st.session_state.messages
                        ]
                    )

                    reply = ask_gemini(
                        prompt,
                        model
                    )

                else:
                    reply = "Invalid provider selected."

            except Exception as e:
                reply = f"Error: {str(e)}"

            st.markdown(reply)

    # Save assistant response
    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": reply
        }
    )