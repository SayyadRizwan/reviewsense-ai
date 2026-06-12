from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

# =========================
# Load Embedding Model
# =========================

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# =========================
# Load FAISS Vector Store
# =========================

vectorstore = FAISS.load_local(
    "vectorstore",
    embeddings,
    allow_dangerous_deserialization=True
)

# =========================
# Create Retriever
# =========================

retriever = vectorstore.as_retriever(
    search_kwargs={"k": 5}
)

# =========================
# Gemini LLM
# =========================

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0.2
)

print("=" * 60)
print("Amazon Product Intelligence System")
print("=" * 60)

while True:

    query = input("\nAsk a question (type 'exit' to quit): ")

    if query.lower() == "exit":
        break

    # =========================
    # Retrieve Documents
    # =========================

    docs = retriever.invoke(query)

    context = ""

    for i, doc in enumerate(docs, 1):
        context += f"""
Review {i}

{doc.page_content}

Rating: {doc.metadata.get('rating', 'N/A')}
Product: {doc.metadata.get('asin', 'N/A')}

----------------------------------------
"""

    # =========================
    # Prompt
    # =========================

    prompt = f"""
You are an Amazon Product Review Analyst.

Use ONLY the reviews provided below.

If the answer is not present in the reviews, say:
"Insufficient review evidence."

REVIEWS:
{context}

QUESTION:
{query}

Provide your response in this format:

Answer:
<main answer>

Evidence:
- Key evidence 1
- Key evidence 2
- Key evidence 3

Recommendation:
<final recommendation>
"""

    # =========================
    # Generate Response
    # =========================

    response = llm.invoke(prompt)

    print("\n" + "=" * 60)
    print("ANSWER")
    print("=" * 60)

    print(response.content)

    print("\n" + "=" * 60)
    print("RETRIEVED REVIEWS")
    print("=" * 60)

    for i, doc in enumerate(docs, 1):
        print(f"\nReview {i}")
        print(doc.page_content[:300])