import pandas as pd
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings

from langchain_community.vectorstores import FAISS
from dotenv import load_dotenv
import os


load_dotenv()
df= pd.read_csv("amazon_review.csv")
df = df.dropna(subset=["reviewText"])

documents = []

for _, row in df.iterrows():

    text = f"""
    Summary: {row['summary']}

    Review: {row['reviewText']}
    """

    doc = Document(
        page_content=text,
        metadata={
            "asin": row["asin"],
            "rating": row["overall"],
            "review_time": row["reviewTime"]
        }
    )

    documents.append(doc)

splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)
chunks = splitter.split_documents(documents)


embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


vectorstore = FAISS.from_documents(
    chunks,
    embeddings
)

vectorstore.save_local("vectorstore")

print("FAISS created successfully")




results = vectorstore.similarity_search(
    "battery problems",
    k=3
)

for i, doc in enumerate(results, 1):
    print(f"\nResult {i}")
    print(doc.page_content[:300])