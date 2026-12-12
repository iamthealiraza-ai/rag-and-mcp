"""Campus Mart assistant: RAG policy search + MCP stock lookup.

Run from this folder:
    python agent.py
"""
import asyncio
from pathlib import Path

from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain.embeddings import init_embeddings
from langchain.mcp import MCPAdapter
from langchain.messages import AIMessage, HumanMessage
from langchain.tools import tool
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter

HERE = Path(__file__).resolve().parent

# Ollama models:
#   ollama pull qwen3.5:4b
#   ollama pull nomic-embed-text
CHAT_MODEL = "qwen3.5:4b"
CHAT_PROVIDER = "ollama"
EMBED_MODEL = "nomic-embed-text"
EMBED_PROVIDER = "ollama"

# 1. Load and split the policy file (the source file must not be edited).
policy_path = HERE / "data" / "store_policy.txt"
if not policy_path.exists():
    raise FileNotFoundError(
        f"Policy file not found: {policy_path}. Run this script from the "
        "supermarket_agent folder and keep data/store_policy.txt in place."
    )

policy_text = policy_path.read_text(encoding="utf-8")
splitter = RecursiveCharacterTextSplitter(
    chunk_size=300,
    chunk_overlap=50,
)
chunks = splitter.split_text(policy_text)

# 2. Embed the chunks and save them in an in-memory vector store.
embeddings = init_embeddings(model=EMBED_MODEL, provider=EMBED_PROVIDER)
store = InMemoryVectorStore.from_texts(chunks, embeddings)


# 3. RAG tool.
@tool
def search_policy(query: str) -> str:
    """Search official Campus Mart policy for hours, returns, refunds, delivery,
    payment methods, loyalty points, and damaged or expired products."""
    docs = store.similarity_search(query, k=3)
    if not docs:
        return "No relevant information was found in the store policy."
    return "\n---\n".join(doc.page_content for doc in docs)


SYSTEM_PROMPT = """You are the customer assistant for Campus Mart supermarket.

Tool selection rules:
- For questions about store rules, opening hours, returns, refunds, home
  delivery, delivery fees, payment methods, loyalty points, or damaged/expired
  products, call search_policy.
- For questions about product availability, stock quantity, product size, or
  price, call check_stock.
- If a question has both policy and stock/price parts, call the relevant tool
  for each part. You may call both tools.
- Do not guess or use outside knowledge. Answer only from information returned
  by the tools.
- If the tools do not provide the requested answer, reply exactly:
  I don't know. Please ask at the customer counter.
- If check_stock reports an unknown item, explain that the item was not found
  and list the available items returned by the tool.
- Keep answers to 1-2 short sentences. Copy quantities, numbers, and prices
  exactly as returned by the tools."""


QUESTIONS = [
    "Can I return an opened packet of biscuits?",
    "Is rice in stock, and what is its price?",
    "My order is Rs. 2,500. Is home delivery free?",
    "Is milk available, and can I pay with JazzCash?",
    "Who is the owner of Campus Mart?",
]


async def ask(agent, question: str) -> None:
    result = await agent.ainvoke(
        {"messages": [HumanMessage(content=question)]}
    )

    tools_used = [
        call["name"]
        for message in result["messages"]
        if isinstance(message, AIMessage)
        for call in message.tool_calls
    ]

    final_message = result["messages"][-1]
    answer = getattr(final_message, "text", None) or str(final_message.content)

    print(f"\nQ: {question}")
    print(f"Tools used: {tools_used or 'none'}")
    print(f"A: {answer}")


async def main() -> None:
    model = init_chat_model(
        CHAT_MODEL,
        model_provider=CHAT_PROVIDER,
    )

    # MCPAdapter starts stock_server.py and exposes its tools to the agent.
    async with MCPAdapter(str(HERE / "stock_server.py")) as mcp:
        mcp_tools = await mcp.list_tools()
        agent = create_agent(
            model=model,
            tools=[search_policy, *mcp_tools],
            system_prompt=SYSTEM_PROMPT,
        )

        for question in QUESTIONS:
            await ask(agent, question)


if __name__ == "__main__":
    asyncio.run(main())
