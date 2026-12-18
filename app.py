import os
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from streamlit.errors import StreamlitSecretNotFoundError
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import FastEmbedSparse, QdrantVectorStore, RetrievalMode
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_google_genai.chat_models import GoogleRateLimitError

load_dotenv()


def get_setting(name: str) -> str:
    value = os.getenv(name)
    if not value:
        try:
            value = st.secrets[name]
        except (KeyError, StreamlitSecretNotFoundError):
            st.error(
                f"Missing {name}. Set it in your environment or Streamlit app secrets."
            )
            st.stop()
    return value


st.set_page_config(page_title="Hybrid RAG Assistant", page_icon="🤖")
st.title("🤖 Qdrant Hybrid RAG Assistant")
st.caption("Local Qdrant DB (Dense + BM25) + Gemini 3.5 Flash")

gemini_api_key = get_setting("GEMINI_API_KEY")


@st.cache_resource
def load_retriever():
    dense_embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    sparse_embeddings = FastEmbedSparse(model_name="Qdrant/bm25")
    return QdrantVectorStore.from_existing_collection(
        embedding=dense_embeddings,
        sparse_embedding=sparse_embeddings,
        path=str(Path(__file__).resolve().parent / "qdrant_db"),
        collection_name="company_policy",
        retrieval_mode=RetrievalMode.HYBRID,
    )


qdrant = load_retriever()
llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash",
    temperature=0,
    api_key=gemini_api_key,
    retries=1,
)

# 3. Ask Question & Display Answer
query = st.text_input(
    "Ask a question about the company policy:",
    placeholder="e.g., What is the budget code for AI researchers and how many wellness days do they get?"
)

if st.button("Ask") and query:
    with st.spinner("Searching Qdrant..."):
        relevant_docs = qdrant.similarity_search(query, k=3)
        context = "\n\n".join([doc.page_content for doc in relevant_docs])

    prompt = f"Answer in clean Markdown using ONLY this context:\n{context}\n\nQuestion: {query}"
    try:
        with st.spinner("Generating answer with Gemini..."):
            response = llm.invoke(prompt)
    except GoogleRateLimitError:
        st.error(
            "Gemini's API rate limit or quota was reached. Wait before retrying, "
            "or check the key's quota and billing in Google AI Studio."
        )
        st.stop()

    answer = response.content[0]["text"] if isinstance(response.content, list) else response.content

    st.markdown("### Answer")
    st.markdown(answer)

    with st.expander("View Retrieved Hybrid Chunks"):
        for i, doc in enumerate(relevant_docs, 1):
            st.markdown(f"**Chunk {i}:** {doc.page_content}")