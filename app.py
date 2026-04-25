import os
import streamlit as st

# -------- Page Config (must be first st call) --------
st.set_page_config(
    page_title="DocMind AI",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for a premium dark look
st.markdown("""
<style>
    /* Main container background */
    .stApp {
        background-color: #0E1117;
    }
    
    /* Headers and text styling */
    h1, h2, h3 {
        color: #E2E8F0 !important;
        font-family: 'Inter', sans-serif;
    }
    
    /* Chat input area */
    .stChatInputContainer {
        border-radius: 12px;
        border: 1px solid #334155;
        background-color: #1E293B;
    }
    
    /* Upload section styling */
    .css-1n76uvr {
        border: 2px dashed #3B82F6;
        border-radius: 10px;
        padding: 20px;
        background-color: rgba(59, 130, 246, 0.05);
    }
    
    /* Button styling */
    .stButton>button {
        width: 100%;
        border-radius: 8px;
        background: linear-gradient(135deg, #3B82F6 0%, #2563EB 100%);
        color: white;
        border: none;
        padding: 0.5rem 1rem;
        font-weight: 600;
        transition: all 0.3s ease;
    }
    
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 12px rgba(59, 130, 246, 0.3);
    }
    
    /* Sidebar styling */
    .css-1d391kg {
        background-color: #111827;
    }
</style>
""", unsafe_allow_html=True)

# -------- Imports --------
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.llms import Ollama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

# =============================================
#  CACHED HEAVY PROCESSING
# =============================================
@st.cache_resource(show_spinner=False)
def build_chain(pdf_folder: str, _file_names: tuple):
    """Load PDFs → split → embed → FAISS → build chain."""
    all_docs = []
    for fname in _file_names:
        path = os.path.join(pdf_folder, fname)
        loader = PyMuPDFLoader(path)
        all_docs.extend(loader.load())

    if not all_docs:
        return None

    # --- Split ---
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=100,
    )
    chunks = splitter.split_documents(all_docs)

    # --- Embeddings ---
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
    )

    # --- FAISS Vector Store ---
    db = FAISS.from_documents(chunks, embeddings)
    retriever = db.as_retriever(search_kwargs={"k": 3})

    # --- LLM ---
    llm = Ollama(model="mistral")

    # --- Prompt ---
    template = """You are an intelligent document assistant. Use the following pieces of retrieved context to answer the question. If you don't know the answer, just say that you don't know. Keep the answer concise and well-formatted.

Question: {question}

Context:
{context}

Answer:"""
    prompt = ChatPromptTemplate.from_template(template)

    # --- Chain ---
    chain = (
        {"context": retriever, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    return chain

# =============================================
#  SIDEBAR: CONFIG & UPLOADS
# =============================================
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/4712/4712035.png", width=60)
    st.markdown("## ⚙️ Configuration")
    st.caption("Manage your document knowledge base")
    st.divider()
    
    PDF_FOLDER = os.path.join(os.path.dirname(__file__), "data", "pdfs")
    os.makedirs(PDF_FOLDER, exist_ok=True)

    st.markdown("### 📄 Document Upload")
    uploaded_files = st.file_uploader(
        "Drop PDFs here to expand knowledge",
        type=["pdf"],
        accept_multiple_files=True,
        label_visibility="collapsed"
    )

    # Save uploaded files
    if uploaded_files:
        for uf in uploaded_files:
            dest = os.path.join(PDF_FOLDER, uf.name)
            if not os.path.exists(dest):
                with open(dest, "wb") as f:
                    f.write(uf.getbuffer())
        st.success("✅ Files uploaded successfully!")

    st.divider()
    
    # List existing PDFs
    pdf_files = [f for f in os.listdir(PDF_FOLDER) if f.lower().endswith(".pdf")]
    
    st.markdown("### 📚 Active Documents")
    if pdf_files:
        for file in pdf_files:
            st.markdown(f"- `{file}`")
        st.caption(f"Total: {len(pdf_files)} documents indexed.")
    else:
        st.info("No documents found. Please upload some PDFs.")

# =============================================
#  MAIN INTERFACE
# =============================================
st.markdown("<h1>🤖 DocMind <span style='color: #3B82F6;'>AI</span></h1>", unsafe_allow_html=True)
st.markdown("<p style='font-size: 1.2rem; color: #94A3B8; margin-bottom: 2rem;'>Intelligent conversational search across your PDF documents</p>", unsafe_allow_html=True)

# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Chat input
if query := st.chat_input("Ask a question about your documents..."):
    # Add user message to chat
    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.markdown(query)

    # Process response
    if not pdf_files:
        with st.chat_message("assistant"):
            st.error("Please upload at least one PDF document first in the sidebar.")
    else:
        with st.chat_message("assistant"):
            message_placeholder = st.empty()
            
            # Setup chain with spinner
            with st.spinner("Analyzing documents & generating response..."):
                chain = build_chain(PDF_FOLDER, tuple(sorted(pdf_files)))
                
                if chain is None:
                    message_placeholder.error("Failed to process documents.")
                else:
                    try:
                        # Generate answer with streaming
                        response_stream = chain.stream(query)
                        response = message_placeholder.write_stream(response_stream)
                        
                        # Add to history
                        st.session_state.messages.append({"role": "assistant", "content": response})
                    except Exception as e:
                        message_placeholder.error(f"Generation error: {str(e)}")