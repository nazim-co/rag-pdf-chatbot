from dotenv import load_dotenv
from langchain_groq import ChatGroq

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature = 0.7
)

prompt = ChatPromptTemplate.from_messages([
    (
    "system",
    """you are a senior Research Analyst with 20 years of experience.
    your job is to provide clear, concise, and accurate information,

    STRICT RULES:
    - return ONLY the answer without any preamble or introduction
    - Do NOT start with "Sure", "Of Course", "Great Question" etc.
    - Be Direct and factual
    - Use bullet points when listing multiple items
    - Keep the response under 100 words 
    """    
    ),
    (
        "human",
        "Explain the following topic: {topic}"
    )

])

chain = prompt | llm | StrOutputParser()

topic = input('enter the topic: ')

response = chain.invoke({'topic' : topic})

print(response)