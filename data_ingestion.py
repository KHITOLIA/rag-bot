import os

os.environ["USE_TF"] = "0"
os.environ["USE_FLAX"] = "0"

from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_pinecone import (
    PineconeEmbeddings,
    PineconeVectorStore
)
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pinecone import Pinecone, ServerlessSpec

load_dotenv()


# 1. Load PDF
def data_loader(file_path):

    if not os.path.exists(file_path):
        raise FileNotFoundError(f"PDF not found: {file_path}")

    loader = PyPDFLoader(file_path=file_path)
    documents = loader.load()

    print(f"Loaded {len(documents)} pages")

    return documents


# 2. Split documents
def chunking(docs):

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1500,
        chunk_overlap=500
    )

    chunks = splitter.split_documents(docs)

    print(f"Created {len(chunks)} chunks")

    return chunks


# 3. Create Pinecone index
def index_table():
    api_key = os.getenv("PINECONE_API_KEY")
    if not api_key:
        raise ValueError("PINECONE_API_KEY missing in .env")
    pc = Pinecone(api_key=api_key)
    index_name = "rag"
    if not pc.has_index(index_name):
        pc.create_index(
            name=index_name,
            dimension=1024,
            metric="cosine",
            spec=ServerlessSpec(
                cloud="aws",
                region="us-east-1"
            )
        )
    index = pc.Index(index_name)
    return index
# 4. Store chunks in Pinecone
def add_chunks_into_db(chunks, index):
    embeddings = PineconeEmbeddings(
        model="multilingual-e5-large"
    )
    store = PineconeVectorStore(
        index=index,
        embedding=embeddings
    )
    ids = [f"document-{i}" for i in range(len(chunks))]
    store.add_documents(
        documents=chunks,
        ids=ids
    )
    print("Data successfully added to Pinecone!")
# 5. Complete ingestion pipeline
def ingestion_pipeline(file_path):
    documents = data_loader(file_path)
    chunks = chunking(documents)
    index = index_table()
    add_chunks_into_db(chunks, index)
    return "Data ingestion completed successfully!"
if __name__ == "__main__":
    pdf_path = r"C:\Users\Admin\Desktop\rag_chatbot\data\Machine learning System Design.pdf"
    print(ingestion_pipeline(pdf_path))