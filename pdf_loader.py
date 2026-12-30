from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
import warnings
warnings.filterwarnings("ignore")  

pdf_path = "sample2.pdf" 
loader = PyPDFLoader(pdf_path)
pages=loader.load()

#print(f" Total no of pages loaded: {len(pages)}")
#print(pages[0].page_content[:500])
#print(f"\nMetadata of page 1:{pages[0].metadata}")

total_characters = sum(len(page.page_content) for page in pages)
estimated_tokens = total_characters // 4

#print(f"\nTotal characters present in PDF :{total_characters:,}")
#print(f"so estimated tokens are:{estimated_tokens}")

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200,
    length_function=len,
    is_separator_regex=False
)

chunks = text_splitter.split_documents(pages)

#print(f"fTotal original pages :{len(pages)}")
#print(f"Total chunks created after splitting:{len(chunks)}")

print(chunks[0].page_content)

if len(chunks) >=2:
    print(f" end part of chunk 1: ...{chunks[0].page_content[-100:]} ")
    print(f" Start part of chunk 2:  {chunks[1].page_content[:100]}...")