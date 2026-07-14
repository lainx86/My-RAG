import os
from langchain_openai import ChatOpenAI

# Familiar OpenAI interface. The API key and gateway URL come from the environment,
# so this is exactly the code you'd write against OpenAI itself.
llm = ChatOpenAI(
    model="openai/gpt-oss-120b",
    base_url=os.getenv("OPENROUTER_BASE_URL"),
    api_key=os.getenv("OPENROUTER_API_KEY"),
)

# A question whose answer is in the document but the LLM has no way to know
# it on its own. The document lists the exact domains TensorTonic's coding
# problems cover; without retrieval the LLM can only guess or decline.
question = "What domains do TensorTonic's coding problems cover?"
print(llm.invoke([("human", question)]).content)