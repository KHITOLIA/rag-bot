from langchain_pinecone import PineconeEmbeddings
from langchain_huggingface import HuggingFaceEmbeddings
from dotenv import load_dotenv
load_dotenv()

def hf_model():
    model = HuggingFaceEmbeddings(
        model = 'sentence-transformers/all-MiniLM-L6-v2')
    return model

def pine_model():
    model = PineconeEmbeddings()
    return model
