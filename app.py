
import os
import traceback
from dotenv import load_dotenv
import streamlit as st
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain.chains import ConversationalRetrievalChain
from langchain.prompts import PromptTemplate

load_dotenv()

FAISS_DIR = "./faiss_index"

# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------
st.set_page_config(page_title="Indian Tax Assistant", page_icon="🇮🇳")
st.title("Indian Tax Assistant")
st.caption("Ask me anything about Indian income tax — 80C, HRA, ITR filing, PAN, and more.")
st.info("This is general guidance, not professional tax advice.", icon="⚠️")

if st.button("Clear conversation"):
    st.session_state.history = []
    st.session_state.chat_history = []
    st.rerun()

if not os.getenv("OPENAI_API_KEY"):
    st.error(
        "OPENAI_API_KEY is not set. Create a `.env` file with:\n\n"
        "`OPENAI_API_KEY=sk-...your-key...`",
        icon="🔑",
    )
    st.stop()

if not os.path.exists(FAISS_DIR):
    st.error(
        "Knowledge base not found. Run `python ingest.py` first.",
        icon="🚫",
    )
    st.stop()

# ---------------------------------------------------------------------------
# Custom prompt
# ---------------------------------------------------------------------------
PROMPT_TEMPLATE = """You are an Indian tax assistant.

Use ONLY the context below to answer the question.
If the answer is not present in the context, say "I don't know".

Explain clearly in simple terms with examples where possible.

Context:
{context}

Question: {question}

Answer:"""

PROMPT = PromptTemplate(
    template=PROMPT_TEMPLATE,
    input_variables=["context", "question"],
)

# ---------------------------------------------------------------------------
# Load QA chain (cached — runs once per session)
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading knowledge base ...")
def load_qa_chain():
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    vectorstore = FAISS.load_local(
        FAISS_DIR,
        embeddings,
        allow_dangerous_deserialization=True,
    )
    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 4},
    )
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    chain = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=retriever,
        return_source_documents=True,
        combine_docs_chain_kwargs={"prompt": PROMPT},
    )
    return chain


try:
    chain = load_qa_chain()
except Exception:
    st.error(f"Failed to load the knowledge base:\n\n```\n{traceback.format_exc()}\n```", icon="🚫")
    st.stop()

# ---------------------------------------------------------------------------
# Chat interface
# ---------------------------------------------------------------------------
if "history" not in st.session_state:
    st.session_state.history = []

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# Render previous chat history
for q, a, sources in st.session_state.history:
    with st.chat_message("user"):
        st.write(q)
    with st.chat_message("assistant"):
        st.write(a)
        if sources:
            with st.expander("📄 Retrieved sources"):
                for i, doc in enumerate(sources, 1):
                    st.markdown(f"**Chunk {i}:**")
                    st.caption(doc.page_content)

# New question
question = st.chat_input("Ask a tax question ...")

if question:
    with st.chat_message("user"):
        st.write(question)

    with st.chat_message("assistant"):
        with st.spinner("Thinking ..."):
            try:
                result = chain.invoke({
                    "question": question,
                    "chat_history": st.session_state.chat_history,
                })
                answer = result["answer"]   # ConversationalRetrievalChain uses "answer" not "result"
                sources = result.get("source_documents", [])
                # append this turn to memory so the next question has context
                st.session_state.chat_history.append((question, answer))
            except Exception:
                answer = f"Something went wrong:\n\n```\n{traceback.format_exc()}\n```"
                sources = []

        st.write(answer)

        if sources:
            with st.expander("📄 Retrieved sources"):
                for i, doc in enumerate(sources, 1):
                    st.markdown(f"**Chunk {i}:**")
                    st.caption(doc.page_content)

    st.session_state.history.append((question, answer, sources))
