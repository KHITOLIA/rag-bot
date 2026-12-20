from langchain_groq import ChatGroq
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
load_dotenv()

def google_model():
    llm = ChatGoogleGenerativeAI(model = 'gemini-3.8-flash', temperature = 0)
    return llm

def groq_model():
    llm = ChatGroq(model = 'openai/gpt-oss-20b', temperature = 0)
    return llm