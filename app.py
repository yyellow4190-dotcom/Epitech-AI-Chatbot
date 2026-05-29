import streamlit as st
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.messages import HumanMessage, AIMessage
import os
import tempfile

st.set_page_config(page_title="Epitech AI Chatbot", layout="wide")
st.title("Chatbot")

llm = ChatOllama(model="deepseek-r1:1.5b", temperature=0.1)
embeddings = OllamaEmbeddings(model="deepseek-r1:1.5b")

CHROMA_DB_DIR = os.path.join(os.getcwd(), "chroma_db")

@st.cache_resource
def init_vector_db():
    return Chroma(
        embedding_function=embeddings,
        persist_directory=CHROMA_DB_DIR
    )

vector_db = init_vector_db()

st.sidebar.header("Upload PDF")
uploaded_files = st.sidebar.file_uploader(
    "Upload your PDF files", type="pdf", accept_multiple_files=True
)

if st.sidebar.button("Index Documents", use_container_width=True):
    if uploaded_files:
        with st.spinner("Processing PDFs..."):
            all_docs = []
            for uploaded_file in uploaded_files:
                with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                    tmp.write(uploaded_file.read())
                    tmp_path = tmp.name
                loader = PyPDFLoader(tmp_path)
                all_docs.extend(loader.load())
                os.unlink(tmp_path)

            splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
            chunks = splitter.split_documents(all_docs)
            vector_db.add_documents(chunks)
        st.sidebar.success(f"Indexed {len(uploaded_files)} file(s)!")
    else:
        st.sidebar.warning("Please upload a PDF first.")

if st.sidebar.button("Clear Chat", use_container_width=True):
    st.session_state.messages = []
    st.rerun()

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    role = "user" if isinstance(message, HumanMessage) else "assistant"
    with st.chat_message(role):
        st.markdown(message.content)

if user_input := st.chat_input("Ask anything about your documents..."):
    with st.chat_message("user"):
        st.markdown(user_input)
    st.session_state.messages.append(HumanMessage(content=user_input))

    retrieved = vector_db.similarity_search(user_input, k=3)
    context = "\n".join([doc.page_content for doc in retrieved])

    prompt = f"""[Context]
{context}

[Question]
{user_input}

Instructions: Answer based on the context above. Be concise and factual. Do NOT include <think> tags. Answer in the same language as the question."""

    with st.chat_message("assistant"):
        with st.spinner("Generating answer..."):
            response = llm.invoke([HumanMessage(content=prompt)])
            answer = response.content

            if "</think>" in answer:
                answer = answer.split("</think>")[-1].strip()

            st.markdown(answer)

            if retrieved:
                with st.expander("Source Documents"):
                    for i, doc in enumerate(retrieved, 1):
                        source = os.path.basename(doc.metadata.get("source", "unknown"))
                        page = doc.metadata.get("page", 0) + 1
                        st.markdown(f"**[{i}] {source}** (Page {page})")
                        st.caption(doc.page_content)

    st.session_state.messages.append(AIMessage(content=answer))
