import os

os.environ["USE_TF"] = "0"
os.environ["USE_FLAX"] = "0"
from langchain_pinecone import PineconeVectorStore, PineconeEmbeddings
from langchain_community.cross_encoders import HuggingFaceCrossEncoder
from langchain_classic.retrievers import ContextualCompressionRetriever
from langchain_classic.retrievers.document_compressors import CrossEncoderReranker
from dotenv import load_dotenv
load_dotenv()
from pinecone import Pinecone
pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
def pine_cone_database():
    index = pc.Index("rag")
    vector_db = PineconeVectorStore(
        index = index,
        embedding = PineconeEmbeddings()
    )
    base_retriever = vector_db.as_retriever(
        search_kwargs = {"k" : 10,
                         "fetch_k" : 20,
                         "lambda_mult" : 0.5},
        search_type = "mmr"
    )

    cross_encoder = HuggingFaceCrossEncoder(
        model_name = "BAAI/bge-reranker-base",
        model_kwargs = {"device" : "cpu"}
    )

    compressor = CrossEncoderReranker(
        model = cross_encoder,
        top_n = 5
    )
    final_retriever = ContextualCompressionRetriever(
        base_compressor=compressor,
        base_retriever=base_retriever
    )

    return final_retriever

query = "What is training and testing split dataset"
retriever = pine_cone_database()
content = retriever.invoke(query)
print(len(content))