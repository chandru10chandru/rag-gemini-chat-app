from langchain.document_loaders import PyMuPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.vectorstores import Chroma

def load_pdf_retriever(pdf_path):
    loader = PyMuPDFLoader(pdf_path)
    pages = loader.load_and_split()

    # 🔧 Fix: Set device to avoid meta tensor error
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"}  # or "cuda" if GPU is available
    )

    vectordb = Chroma.from_documents(
        documents=pages,
        embedding=embeddings,
        persist_directory="chroma_store/pdf"
    )
    vectordb.persist()
    return vectordb.as_retriever()
