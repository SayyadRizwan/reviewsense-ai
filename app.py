import streamlit as st
from dotenv import load_dotenv

from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

st.set_page_config(
    page_title="Amazon Product Intelligence System",
    layout="wide"
)

st.title("🛒 Amazon Product Intelligence System")

# Load Embeddings
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Load FAISS
vectorstore = FAISS.load_local(
    "vectorstore",
    embeddings,
    allow_dangerous_deserialization=True
)

retriever = vectorstore.as_retriever(
    search_kwargs={"k": 5}
)

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0.2
)

query = st.text_input(
    "Ask a question about customer reviews"
)

if st.button("Analyze Reviews"):

    docs = retriever.invoke(query)

    context = "\n\n".join(
        [doc.page_content for doc in docs]
    )

    prompt = f"""
You are an Amazon Product Review Analyst.

Answer only from the provided reviews.

Reviews:
{context}

Question:
{query}

Provide:
1. Answer
2. Evidence
3. Recommendation
"""

    response = llm.invoke(prompt)

    st.subheader("Answer")
    st.write(response.content)

    st.subheader("Retrieved Reviews")

    for i, doc in enumerate(docs, 1):
        with st.expander(f"Review {i}"):
            st.write(doc.page_content)