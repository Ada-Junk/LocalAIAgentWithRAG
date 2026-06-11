from langchain_ollama.llms import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate
from DataInVector import retriever
model = OllamaLLM(
    model="llama3.2"
    )

template = """
You are an expert in answering questions about pizza resturant

Here are some relvant reviews: {reviews}

Here is the question to answer: {question}
"""

prompt = ChatPromptTemplate.from_template(template)

chain = prompt | model

# result = chain.invoke({"reviews": [], "question": "What is the best pizza place in town?"})
# print(result)

while True:
    print("\n\n------------------------------ ")
    question = input("Ask your question (q to quit): ")
    print("\n\n")
    if question == "q":
        break
    reviews = retriever.invoke(question)
    result = chain.invoke({"reviews": reviews, "question": question})
    print(result)
