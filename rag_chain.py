from dotenv import load_dotenv
load_dotenv()

#LLM
from langchain_groq import ChatGroq

#Prompt
from langchain_core.prompts import ChatPromptTemplate

#PDF Loading & Chunking
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

#Embeddings and Vector Store
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

#RAG Chain builders
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_classic.chains.retrieval import create_retrieval_chain

#warnings
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning )

llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0
)

embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
pdf_path = "sample2.pdf"
loader = PyPDFLoader(pdf_path)
pages = loader.load()

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)
chunks = text_splitter.split_documents(pages)   

vector_store = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    persist_directory="./chroma_db",
    collection_name="pdf_collection"
)

rag_prompt = ChatPromptTemplate.from_messages([
    (
    "system",
    """you are a helpful assistant that answers questions based ONLY on the
    provided context from a PDF document.
    
    RULES:
    - Answer the question using ONLY the information in the context below
    - Be concise and direct in your response
    - If the context contains relevant information, provide a clear answer 
    - Use bullet points for listing multiple items

    IMPORTANT: if the answer is NOT in the provided context, strictly say:
    "I dont know based on your provided document."
    Do NOT make up or assume any information.

    CONTEXT:
    {context} 
    """
    ),
    (
        "human",
        "{input}"
    )
])
document_chain = create_stuff_documents_chain(llm, rag_prompt)

retriever = vector_store.as_retriever(
    search_type="similarity",
    search_kwargs={"k":3}
)

rag_chain = create_retrieval_chain(retriever, document_chain)

#ask quesstions
question1 = "what is the dimension of the embeding vector?"

response = rag_chain.invoke({"input": question1})

print(response['answer'])