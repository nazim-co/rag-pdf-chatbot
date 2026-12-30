import warnings
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
import os

warnings.filterwarnings("ignore")  

pdf_path = "sample2.pdf" 
loader = PyPDFLoader(pdf_path)
pages=loader.load()

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

chunks = text_splitter.split_documents(pages)
print(f"Created {len(chunks)} chunks from {len(pages)} pages\n")

embeddings = HuggingFaceEmbeddings(
    model_name="all-MiniLM-L6-v2"
)

sample_embedding = embeddings.embed_query("hello world")
# print(f"Embedding dimensions: {len(sample_embedding)}")
# print(f"first 5 values: {sample_embedding[:5]}")

persist_directory = "./chroma_db"

vector_store = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    persist_directory=persist_directory,
    collection_name="pdf_colllection"

)
print(f"stored {len(chunks)} chunks in ChromaDB!")
print(f"Data saved to :{os.path.abspath(persist_directory)}")

query = "Can the Mole M5 be used in a freezer room at -15°C?"
results = vector_store.similarity_search(query, k=3)

for doc in results:
    print(f'{doc.page_content[:200]}...')
    print()