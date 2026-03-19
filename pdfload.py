from langchain_mistralai import ChatMistralAI
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.prompts import ChatPromptTemplate
from langchain_text_splitters import RecursiveCharacterTextSplitter
from dotenv import load_dotenv
load_dotenv()

data=PyPDFLoader(r"D:\Gen Ai\Notes\LangChain + Hugging Face.pdf")
docs=data.load()
Splintter=RecursiveCharacterTextSplitter(chunk_size=1000,
                                     chunk_overlap=10)
chunk=Splintter.split_documents(docs)
template=ChatPromptTemplate.from_messages(
    [
        ("system","You are a Student Assistant , Summarize the provided text"),
        ("human","{data}")
    ]
)

llm=ChatMistralAI(model="mistral-small-2506")
prompt=template.format_messages(data=docs[0].page_content)
result=llm.invoke(prompt)
print (result.content)