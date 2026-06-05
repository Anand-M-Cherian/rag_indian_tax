import os
import json
import time
import traceback
from datetime import datetime, timezone
from dotenv import load_dotenv
import streamlit as st
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain.chains import ConversationalRetrievalChain
from langchain.prompts import PromptTemplate
from openai import RateLimitError, APIConnectionError, APITimeoutError

load_dotenv()

FAISS_DIR = "./faiss_index"
LOG_FILE  = "logs/interactions.jsonl"
MAX_RETRIES = 3

# Errors worth retrying — transient network / rate-limit issues
RETRYABLE_ERRORS = (RateLimitError, APIConnectionError, APITimeoutError)

# Phrases that mean the bot found nothing useful
LOW_CONFIDENCE = ["i don't know", "not present in the context", "cannot find"]


# ---------------------------------------------------------------------------
# Helper: HITL confidence check
# ---------------------------------------------------------------------------
def needs_review(answer: str) -> bool:
    """Return True when the answer signals low confidence."""
    return any(phrase in answer.lower() for phrase in LOW_CONFIDENCE)


# ---------------------------------------------------------------------------
# Helper: JSON interaction logger
# ---------------------------------------------------------------------------
def log_interaction(question, answer, sources, retries, duration_s):
    """Append one Q&A turn as a JSON line to LOG_FILE."""
    os.makedirs("logs", exist_ok=True)
    entry = {
        "timestamp":          datetime.now(timezone.utc).isoformat(),
        "question":           question,
        "answer":             answer,
        "source_chunks":      [doc.page_content[:150] for doc in sources],
        "num_sources":        len(sources),
        "retries":            retries,
        "duration_seconds":   round(duration_s, 2),
        "needs_human_review": needs_review(answer),
    }
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------------------
# Helper: retry wrapper with exponential backoff + iteration counter
# ---------------------------------------------------------------------------
def invoke_with_retry(chain, question, chat_history):
    """
    Call chain.invoke up to MAX_RETRIES times on transient errors.
    Returns (result, retry_count).
    Raises the last error if all attempts fail.
    """
    last_error = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            result = chain.invoke({"question": question, "chat_history": chat_history})
            return result, attempt - 1          # retry_count = attempts used minus first
        except RETRYABLE_ERRORS as e:
            last_error = e
            if attempt < MAX_RETRIES:
                wait = 2 ** attempt             # 2s → 4s exponential backoff
                time.sleep(wait)
    raise last_error                            # re-raise after all attempts exhausted


# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(page_title="Indian Tax Assistant", page_icon="🇮🇳")
st.title("Indian Tax Assistant")
st.caption("Ask me anything about Indian income tax — 80C, HRA, ITR filing, PAN, and more.")
st.info("This is general guidance, not professional tax advice.", icon="⚠️")

if st.button("Clear conversation"):
    st.session_state.history      = []
    st.session_state.chat_history = []
    st.rerun()

# ---------------------------------------------------------------------------
# Guards
# ---------------------------------------------------------------------------
if not os.getenv("OPENAI_API_KEY"):
    st.error(
        "OPENAI_API_KEY is not set. Create a `.env` file with:\n\n"
        "`OPENAI_API_KEY=sk-...your-key...`",
        icon="🔑",
    )
    st.stop()

if not os.path.exists(FAISS_DIR):
    st.error("Knowledge base not found. Run `python ingest.py` first.", icon="🚫")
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
    llm   = ChatOpenAI(model="gpt-4o-mini", temperature=0)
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
    st.error(
        f"Failed to load the knowledge base:\n\n```\n{traceback.format_exc()}\n```",
        icon="🚫",
    )
    st.stop()

# ---------------------------------------------------------------------------
# Chat interface
# ---------------------------------------------------------------------------
if "history" not in st.session_state:
    st.session_state.history = []          # display: [(question, answer, sources)]

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []     # LangChain memory: [(human, ai)]

# Render previous turns
for q, a, sources in st.session_state.history:
    with st.chat_message("user"):
        st.write(q)
    with st.chat_message("assistant"):
        st.write(a)
        if needs_review(a):
            st.warning(
                "Couldn't find a confident answer. Try rephrasing with specific terms "
                "like 'Section 80C', 'HRA exemption', or 'ITR-1'.",
                icon="🤔",
            )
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
                t0 = time.time()
                result, retries = invoke_with_retry(chain, question, st.session_state.chat_history)
                duration = time.time() - t0

                answer  = result["answer"]
                sources = result.get("source_documents", [])

                st.session_state.chat_history.append((question, answer))
                log_interaction(question, answer, sources, retries, duration)

            except Exception:
                answer   = f"Something went wrong:\n\n```\n{traceback.format_exc()}\n```"
                sources  = []
                retries  = 0
                duration = 0.0

        st.write(answer)

        # Show retry count if the chain had to retry
        if retries > 0:
            st.caption(f"⚠️ Succeeded after {retries} retry(s)")

        # HITL: prompt user to rephrase if answer is low-confidence
        if needs_review(answer):
            st.warning(
                "Couldn't find a confident answer. Try rephrasing with specific terms "
                "like 'Section 80C', 'HRA exemption', or 'ITR-1'.",
                icon="🤔",
            )

        if sources:
            with st.expander("📄 Retrieved sources"):
                for i, doc in enumerate(sources, 1):
                    st.markdown(f"**Chunk {i}:**")
                    st.caption(doc.page_content)

    st.session_state.history.append((question, answer, sources))
