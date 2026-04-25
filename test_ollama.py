from langchain_community.llms import Ollama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

llm = Ollama(model="mistral")

prompt = ChatPromptTemplate.from_template("Hello, how are you?")
chain = prompt | llm | StrOutputParser()

print("Invoking...")
for chunk in chain.stream({}):
    print(chunk, end="", flush=True)
print("\nDone")
