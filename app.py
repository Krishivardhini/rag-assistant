import os
import streamlit as st
from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import FastEmbedSparse, QdrantVectorStore, RetrievalMode
from langchain_google_genai import ChatGoogleGenerativeAI

# 1. Load Gemini API Key
load_dotenv()
os.environ["GOOGLE_API_KEY"] = os.getenv("GEMINI_API_KEY", "")

st.set_page_config(page_title="Hybrid RAG Assistant", page_icon="🤖")
st.title("🤖 Qdrant Hybrid RAG Assistant")
st.caption("Pre-built Qdrant DB (Dense + BM25) + Gemini 2.5 Flash")

# 2. Connect to the downloaded qdrant_db folder
@st.cache_resource
def load_retriever():
    dense_embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    sparse_embeddings = FastEmbedSparse(model_name="Qdrant/bm25")
    return QdrantVectorStore.from_existing_collection(
        embedding=dense_embeddings,
        sparse_embedding=sparse_embeddings,
        path="./qdrant_db",
        collection_name="company_policy",
        retrieval_mode=RetrievalMode.HYBRID,
    )

qdrant = load_retriever()
llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash", temperature=0)

# 3. Ask Question & Display Answer
query = st.text_input(
    "Ask a question about the company policy:",
    placeholder="e.g., What is the budget code for AI researchers and how many wellness days do they get?"
)

if st.button("Ask") and query:
    with st.spinner("Searching Qdrant Hybrid DB..."):
        relevant_docs = qdrant.similarity_search(query, k=3)
        context = "\n\n".join([doc.page_content for doc in relevant_docs])

        prompt = f"Answer in clean Markdown using ONLY this context:\n{context}\n\nQuestion: {query}"
        response = llm.invoke(prompt)
        answer = response.content[0]["text"] if isinstance(response.content, list) else response.content

        st.markdown("### Answer")
        st.markdown(answer)

        with st.expander("View Retrieved Hybrid Chunks"):
            for i, doc in enumerate(relevant_docs, 1):
                st.markdown(f"**Chunk {i}:** {doc.page_content}")