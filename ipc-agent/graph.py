from typing import TypedDict
from langgraph.graph import StateGraph, END
from langchain_groq import ChatGroq
from dotenv import load_dotenv
from rag_tools import search_ipc_sections

load_dotenv()

# This is the "notebook" every node reads and writes to.
class AgentState(TypedDict):
    query: str
    category: str
    response: str

llm = ChatGroq(model="llama-3.1-8b-instant", temperature=0)

# --- Stub nodes (dummy for now, real logic comes later) ---
def retrieve_sections(state: AgentState) -> AgentState:
    chunks = search_ipc_sections(state["query"])
    context = "\n\n".join(chunks)
    prompt = f"""Answer the question using ONLY the context below.
Mention the section number in your answer.

Context:
{context}

Question: {state['query']}
Answer:"""
    answer = llm.invoke(prompt).content
    return {**state, "response": answer}

def summarize_law(state: AgentState) -> AgentState:
    return {**state, "response": f"[summarize_law] would summarize: {state['query']}"}

def compare_sections(state: AgentState) -> AgentState:
    return {**state, "response": f"[compare_sections] would compare: {state['query']}"}

def fallback_handler(state: AgentState) -> AgentState:
    return {**state, "response": "I'm not sure what you're asking — could you rephrase?"}

# --- Router ---
def router(state: AgentState) -> AgentState:
    prompt = f"""You are classifying legal questions into ONE category.

Categories:
- retrieve: asking what a specific section/law says, or looking up its text/definition
- summarize: asking for a plain-language explanation or summary of a law/penalty
- compare: asking how two or more sections/laws differ from each other
- unclear: question is gibberish, unrelated, or too vague to classify

Examples:
"What does Section 302 say?" -> retrieve
"What is the punishment under Section 379?" -> retrieve
"Explain Section 420 simply" -> summarize
"Summarize the theft law" -> summarize
"How is 302 different from 304?" -> compare
"asdkjaskdj" -> unclear

Question: {state['query']}
Answer with only one word: retrieve, summarize, compare, or unclear."""
    result = llm.invoke(prompt).content.strip().lower().rstrip(".")
    return {**state, "category": result}

def route_decision(state: AgentState) -> str:
    category = state["category"]
    if "retrieve" in category:
        return "retrieve"
    elif "summarize" in category:
        return "summarize"
    elif "compare" in category:
        return "compare"
    else:
        return "fallback"

# --- Build the graph ---
builder = StateGraph(AgentState)

builder.add_node("router", router)
builder.add_node("retrieve_sections", retrieve_sections)
builder.add_node("summarize_law", summarize_law)
builder.add_node("compare_sections", compare_sections)
builder.add_node("fallback_handler", fallback_handler)

builder.set_entry_point("router")

builder.add_conditional_edges(
    "router",
    route_decision,
    {
        "retrieve": "retrieve_sections",
        "summarize": "summarize_law",
        "compare": "compare_sections",
        "fallback": "fallback_handler",
    }
)

for node in ["retrieve_sections", "summarize_law", "compare_sections", "fallback_handler"]:
    builder.add_edge(node, END)

graph = builder.compile()

# --- Test it ---
if __name__ == "__main__":
    tests = [
        "What does Section 302 IPC say?",
        "Summarize the punishment for theft in simple words",
        "Compare Section 302 and Section 304",
        "asdkjaskdj random gibberish",
    ]
    for q in tests:
        result = graph.invoke({"query": q, "category": "", "response": ""})
        print(f"\nQ: {q}\n  category chosen: {result['category']}\n→ {result['response']}")