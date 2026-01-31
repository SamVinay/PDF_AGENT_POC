import streamlit as st
from PyPDF2 import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
import os
import glob
from pathlib import Path
from langchain_huggingface import HuggingFaceEmbeddings, HuggingFacePipeline
from langchain_community.vectorstores import FAISS
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
import torch

load_dotenv()

DOCUMENTS_FOLDER = os.getenv("DOCUMENTS_FOLDER", "documents")

@st.cache_resource
def load_embedding_model():
    """Load the embedding model once and cache it"""
    model_name = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    model_kwargs = {'device': 'cuda' if torch.cuda.is_available() else 'cpu'}
    encode_kwargs = {'normalize_embeddings': True}
    
    embeddings = HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs=model_kwargs,
        encode_kwargs=encode_kwargs
    )
    return embeddings

@st.cache_resource
def load_llm_model():
    """Load the LLM model once and cache it"""
    model_name = os.getenv("LLM_MODEL", "microsoft/Phi-3-mini-4k-instruct")
    
    st.info(f"Loading model: {model_name}... This may take a few minutes on first run.")
    
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto",
        trust_remote_code=True,
        load_in_8bit=True if torch.cuda.is_available() else False
    )
    
    pipe = pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer,
        max_new_tokens=512,
        temperature=0.3,
        top_p=0.95,
        repetition_penalty=1.15
    )
    
    llm = HuggingFacePipeline(pipeline=pipe)
    return llm

def get_pdf_text(pdf_docs):
    """Extract text from uploaded PDF files"""
    text = ""
    for pdf in pdf_docs:
        pdf_reader = PdfReader(pdf)
        for page in pdf_reader.pages:
            text += page.extract_text()
    return text


def get_text_from_file(file_path):
    """Extract text from a single file (PDF or text)"""
    text = ""
    file_ext = Path(file_path).suffix.lower()
    
    try:
        if file_ext == ".pdf":
            pdf_reader = PdfReader(file_path)
            for page in pdf_reader.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text + "\n"
        elif file_ext in [".txt", ".md", ".csv", ".json", ".xml", ".html", ".htm"]:
            with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                text = f.read()
        else:
            with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                text = f.read()
    except Exception as e:
        st.warning(f"Could not read {file_path}: {e}")
    
    return text


def get_files_from_folder(folder_path):
    """Get all PDF and text files from a folder"""
    supported_extensions = [".pdf", ".txt", ".md", ".csv", ".json", ".xml", ".html", ".htm"]
    files = []
    
    if not os.path.exists(folder_path):
        return files
    
    for ext in supported_extensions:
        files.extend(glob.glob(os.path.join(folder_path, f"*{ext}")))
        files.extend(glob.glob(os.path.join(folder_path, f"**/*{ext}"), recursive=True))
    
    return list(set(files))


def get_folder_text(folder_path):
    """Extract text from all files in a folder"""
    text = ""
    files = get_files_from_folder(folder_path)
    
    for file_path in files:
        file_text = get_text_from_file(file_path)
        if file_text:
            text += f"\n\n--- Content from: {Path(file_path).name} ---\n\n"
            text += file_text
    
    return text, files

def get_text_chunks(text):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )
    chunks = text_splitter.split_text(text)
    return chunks

def get_vector_store(text_chunks):
    embeddings = load_embedding_model()
    vector_store = FAISS.from_texts(text_chunks, embedding=embeddings)
    vector_store.save_local("faiss_index")

def get_conversational_chain():
    prompt_template = """Use the following pieces of context to answer the question at the end. 
If you don't know the answer based on the context, just say "I don't have enough information in the provided documents to answer this question."
Don't try to make up an answer.

Context: {context}

Question: {question}

Answer: """
    
    llm = load_llm_model()
    prompt = PromptTemplate(template=prompt_template, input_variables=["context", "question"])
    chain = create_stuff_documents_chain(llm, prompt)
    
    return chain

def user_input(user_question):
    embeddings = load_embedding_model()
    
    if not os.path.exists("faiss_index"):
        st.error("Please upload and process PDF files first!")
        return
    
    new_db = FAISS.load_local("faiss_index", embeddings, allow_dangerous_deserialization=True)
    docs = new_db.similarity_search(user_question, k=3)
    
    chain = get_conversational_chain()
    
    with st.spinner("Generating answer..."):
        response = chain.invoke({
            "context": docs,
            "question": user_question
        })
    
    st.write("**Reply:**", response)

def main():
    st.set_page_config("Multi PDF Chatbot (Local)", page_icon="🤖")
    st.header("Multi-PDF's 📚 - Local AI Chat Agent 🤖")
    
    device = "GPU (CUDA)" if torch.cuda.is_available() else "CPU"
    st.sidebar.success(f"Running on: {device}")
    
    user_question = st.text_input("Ask a Question from the PDF Files uploaded .. ✍️📝")
    
    if user_question:
        user_input(user_question)
    
    with st.sidebar:
        st.write("---")
        st.title("📁 Document Sources")
        
        st.info(f"**Embedding Model:** {os.getenv('EMBEDDING_MODEL', 'sentence-transformers/all-MiniLM-L6-v2')}")
        st.info(f"**LLM Model:** {os.getenv('LLM_MODEL', 'microsoft/Phi-3-mini-4k-instruct')}")
        
        source_option = st.radio(
            "Choose document source:",
            ["📂 Local Folder", "📤 Upload Files"],
            index=0
        )
        
        if source_option == "📂 Local Folder":
            st.write("---")
            folder_path = st.text_input(
                "📁 Documents Folder Path:",
                value=DOCUMENTS_FOLDER,
                help="Enter the path to your folder containing PDF/text files"
            )
            
            if os.path.exists(folder_path):
                files_in_folder = get_files_from_folder(folder_path)
                st.success(f"Found {len(files_in_folder)} file(s)")
                
                if files_in_folder:
                    with st.expander("📄 Files found:"):
                        for f in files_in_folder:
                            st.write(f"• {Path(f).name}")
            else:
                st.warning(f"Folder not found: {folder_path}")
                st.info(f"Create the folder or update the path")
            
            if st.button("🔄 Process Folder", key="process_folder"):
                if not os.path.exists(folder_path):
                    st.error("Folder does not exist!")
                else:
                    files_in_folder = get_files_from_folder(folder_path)
                    if not files_in_folder:
                        st.error("No supported files found in folder!")
                    else:
                        with st.spinner(f"Processing {len(files_in_folder)} files..."):
                            raw_text, processed_files = get_folder_text(folder_path)
                            if raw_text.strip():
                                text_chunks = get_text_chunks(raw_text)
                                get_vector_store(text_chunks)
                                st.success(f"✅ Processed {len(text_chunks)} chunks from {len(processed_files)} file(s)!")
                            else:
                                st.error("No text could be extracted from the files.")
        
        else:
            st.write("---")
            pdf_docs = st.file_uploader(
                "Upload your PDF/Text Files:",
                accept_multiple_files=True,
                type=["pdf", "txt", "md", "csv", "json", "xml", "html"]
            )
            
            if st.button("🔄 Process Uploads", key="process_uploads"):
                if not pdf_docs:
                    st.error("Please upload at least one file!")
                else:
                    with st.spinner("Processing files..."):
                        raw_text = ""
                        for doc in pdf_docs:
                            if doc.name.lower().endswith(".pdf"):
                                raw_text += get_pdf_text([doc])
                            else:
                                raw_text += doc.read().decode("utf-8", errors="ignore")
                        
                        text_chunks = get_text_chunks(raw_text)
                        get_vector_store(text_chunks)
                        st.success(f"✅ Processed {len(text_chunks)} chunks from {len(pdf_docs)} file(s)!")
        
        st.write("---")
        st.write("🔒 **100% Offline** - No API calls, runs entirely on your machine")
        
        st.write("---")
        st.caption("**Supported formats:** PDF, TXT, MD, CSV, JSON, XML, HTML")
    
    st.markdown(
        """
<div style="position: fixed; bottom: 0; left: 0; width: 100%; background-color: #0E1117; padding: 15px; text-align: center;">
    Local AI-Powered PDF Chat Agent | Running Offline on Your GPU
</div>
        """,
        unsafe_allow_html=True
    )

if __name__ == "__main__":
    main()
