import os

from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Diasumsikan variabel `doc` sudah berisi satu LangChain Document.

# Membagi dokumen menjadi chunk sekitar 512 karakter.
splitter = RecursiveCharacterTextSplitter(
    chunk_size=512,
    chunk_overlap=64,
)

# split_documents menerima list Document.
chunks = splitter.split_documents([doc])

# Gunakan model embedding, bukan model chat.
embeddings = OpenAIEmbeddings(
    model="openai/text-embedding-3-small",
    base_url=os.getenv("OPENROUTER_BASE_URL"),
    api_key=os.getenv("OPENROUTER_API_KEY"),
    dimensions=1024,
    check_embedding_ctx_length=False,
)

# Membuat vector database Chroma dan menyimpannya ke disk.
vector_store = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    collection_name="tensortonic_documents",
    persist_directory="./chroma_db",
)

print(f"{len(chunks)} chunks embedded and indexed.")