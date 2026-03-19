
from langchain_mistralai import ChatMistralAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_chroma import Chroma
from dotenv import load_dotenv
load_dotenv()


retriever = vector_store.as_retriever(
    search_type="mmr", search_kwargs={"k": 1, "fetch_k": 5},
    lambda_mult=0.5
)

prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """You are a helpful AI assistant.

Use ONLY the provided context to answer the question.

If the answer is not present in the context,
say: "I could not find the answer in the document."
"""
        ),
        (
            "human",
            """Context:
{context}

Question:
{question}
"""
        )
    ]
)

llm=ChatMistralAI(model="mistral-small-2506")

print("Welcome to the RAG system! You can ask questions about the document, and I'll do my best to provide answers based on the content. Type '0' to quit.")
while True:
    query=input("Enter your question:")
    if query=="0":
        break
    docs=retriver.invoke(query)

    context = "\n\n".join(
        [doc.page_content for doc in docs])


    finalpromt=prompt.invoke(
        context=context,
        question=query
    )

    respone=llm.invoke(finalpromt)
    print("Answer:",respone.content)