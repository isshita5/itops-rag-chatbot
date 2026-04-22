import streamlit as st
from langchain_groq import ChatGroq
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferMemory
from dotenv import load_dotenv
import os

load_dotenv()

# Get API key - fallback to direct reading if dotenv fails
api_key = os.getenv("GROQ_API_KEY")
if not api_key:
    from pathlib import Path
    env_path = Path(__file__).parent / ".env"
    if env_path.exists():
        with open(env_path) as f:
            for line in f:
                if line.strip().startswith("GROQ_API_KEY="):
                    api_key = line.strip().split("=", 1)[1]
                    break

if not api_key:
    st.error("GROQ_API_KEY not found! Please check your .env file.")
    st.stop()

st.set_page_config(page_title="PDF Q&A Chatbot", page_icon="📄")
st.title("📄 Multi-PDF Q&A Chatbot")
st.write("Ask questions about your documents!")

@st.cache_resource
def build_chain():
    # Load PDFs
    loader = PyPDFDirectoryLoader("docs/")
    documents = loader.load()
    
    # Split into chunks
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )
    chunks = splitter.split_documents(documents)
    
    # Free embeddings — no API needed!
    embeddings = HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2"
    )
    
    # Create vector store
    vectorstore = FAISS.from_documents(chunks, embeddings)
    
    # Memory for conversation
    memory = ConversationBufferMemory(
        memory_key="chat_history",
        return_messages=True
    )
    
    # Create chain with Groq LLM
    chain = ConversationalRetrievalChain.from_llm(
        llm=ChatGroq(
            model="llama-3.3-70b-versatile",
            temperature=0,
            api_key=api_key
        ),
        retriever=vectorstore.as_retriever(
            search_kwargs={"k": 5}
        ),
        memory=memory
    )
    return chain

# Build the chain
chain = build_chain()

# Chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Show previous messages
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

# User input
if question := st.chat_input("Ask anything about your PDF..."):
    st.session_state.messages.append(
        {"role": "user", "content": question}
    )
    with st.chat_message("user"):
        st.write(question)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            result = chain({"question": question})
            answer = result["answer"]
            st.write(answer)
            st.session_state.messages.append(
                {"role": "assistant", "content": answer}
            )