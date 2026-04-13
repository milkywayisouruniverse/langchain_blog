# LangChain Deep Technical Blog: Building Modular LLM Applications with Python

## Introduction to LangChain

Large Language Models (LLMs) such as OpenAI GPT models and open-source models from Hugging Face have changed software development. They can generate text, summarize documents, answer questions, and write code.

However, real-world AI applications need more than a single API call. They require memory, tool usage, workflows, document retrieval, and structured pipelines.

LangChain is an open-source framework that helps developers build LLM-powered applications using reusable components.

### Why LangChain is Important

LangChain solves common challenges in AI app development:

- Prompt management
- Multi-step workflows
- Tool integration
- Chat memory
- Retrieval from custom documents
- Agent-based decision making

It turns raw language models into complete applications.

---

## Core Components of LangChain

## 1. LLMs and Chat Models

LLMs generate responses from prompts. Chat models are optimized for conversations.

### Example

```python
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(model="gpt-4o-mini")
response = llm.invoke("What is LangChain?")
print(response.content)




from langchain_core.prompts import PromptTemplate

prompt = PromptTemplate.from_template(
    "Explain {topic} in simple terms."
)

formatted = prompt.invoke({"topic": "LangChain"})
print(formatted.text)

chain = prompt | llm
result = chain.invoke({"topic": "Machine Learning"})
print(result.content)




from langchain.memory import ConversationBufferMemory

memory = ConversationBufferMemory()
memory.save_context(
    {"input": "My name is Alex"},
    {"output": "Nice to meet you Alex"}
)

print(memory.load_memory_variables({}))




from langchain.agents import initialize_agent, Tool
from langchain_openai import ChatOpenAI

def calculator(text):
    return str(eval(text))

tools = [
    Tool(
        name="Calculator",
        func=calculator,
        description="Performs math calculations"
    )
]

llm = ChatOpenAI(model="gpt-4o-mini")

agent = initialize_agent(
    tools,
    llm,
    agent="zero-shot-react-description",
    verbose=True
)

agent.run("What is 25 * 8?")