import os
from typing import TypedDict, List
from dotenv import load_dotenv
import chromadb
from sentence_transformers import SentenceTransformer
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver

# ==========================================
# SETUP (Fixes the NameErrors)
# ==========================================
load_dotenv()

# Initialize LLM and Embedder
llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0)
embedder = SentenceTransformer("all-MiniLM-L6-v2")

# Connect to the ChromaDB created in the notebook
client = chromadb.Client()
collection = client.get_or_create_collection("capstone_kb")


# ==========================================
# STEP 2: STATE DESIGN
# ==========================================
class CapstoneState(TypedDict):
    question: str
    messages: List[dict]
    route: str
    retrieved: str
    sources: List[str]
    tool_result: str
    answer: str
    faithfulness: float
    eval_retries: int
    quiz_score: int # Domain-specific field for Study Buddy


# ==========================================
# STEP 3: NODE FUNCTIONS
# ==========================================
def memory_node(state: CapstoneState) -> dict:
    msgs = state.get("messages", [])
    msgs = msgs + [{"role": "user", "content": state["question"]}]
    if len(msgs) > 6:
        msgs = msgs[-6:]
    return {"messages": msgs}

def router_node(state: CapstoneState) -> dict:
    question = state["question"]
    messages = state.get("messages", [])
    prompt = f"""You are a router for an AI & Machine Learning Study Buddy. Available options:
- retrieve: search the internal knowledge base for AI/ML concepts or definitions.
- memory_only: handle greetings or follow-up questions about the current explanation.
- tool: use the token_counter tool for estimating prompt costs.

Current question: {question}
Reply with ONLY one word: retrieve / memory_only / tool"""
    
    response = llm.invoke(prompt)
    decision = response.content.strip().lower()
    
    if "memory" in decision:
        decision = "memory_only"
    elif "tool" in decision:
        decision = "tool"
    else:
        decision = "retrieve"
        
    return {"route": decision}

def retrieval_node(state: CapstoneState) -> dict:
    q_emb = embedder.encode([state["question"]]).tolist()
    results = collection.query(query_embeddings=q_emb, n_results=3)
    
    # Handle case if collection is empty
    if not results["documents"] or not results["documents"][0]:
        return {"retrieved": "", "sources": []}
        
    chunks = results["documents"][0]
    topics = [m["topic"] for m in results["metadatas"][0]]
    context = "\n\n---\n\n".join(f"[{topics[i]}]\n{chunks[i]}" for i in range(len(chunks)))
    
    return {"retrieved": context, "sources": topics}

def skip_retrieval_node(state: CapstoneState) -> dict:
    return {"retrieved": "", "sources": []}

def tool_node(state: CapstoneState) -> dict:
    question = state["question"]
    words = len(question.split())
    tokens = int(words * 1.3)
    tool_result = f"Estimated tokens for your prompt: {tokens} tokens."
    return {"tool_result": tool_result}

def answer_node(state: CapstoneState) -> dict:
    question = state["question"]
    retrieved = state.get("retrieved", "")
    tool_result = state.get("tool_result", "")
    messages = state.get("messages", [])
    
    context = ""
    if retrieved:
        context += f"AI KNOWLEDGE BASE:\n{retrieved}\n\n"
    if tool_result:
        context += f"TOOL RESULT:\n{tool_result}\n\n"
        
    system_content = """You are an encouraging AI & Machine Learning Study Buddy. Explain concepts in a way that is easy for students to understand. Use the provided knowledge base context to ground your answers. If the answer isn't in the context, guide the student on how they might find it or explain basic principles without hallucinating specific facts."""
    
    lc_msgs = [SystemMessage(content=system_content)]
    
    for msg in messages[:-1]:
        lc_msgs.append(
            HumanMessage(content=msg["content"]) if msg["role"].lower() == "user" else AIMessage(content=msg["content"])
        )
        
    lc_msgs.append(HumanMessage(content=f"Context:\n{context}\nQuestion: {question}"))
    
    response = llm.invoke(lc_msgs)
    return {"answer": response.content}

def eval_node(state: CapstoneState) -> dict:
    answer = state.get("answer", "")
    context = state.get("retrieved", "")[:500]
    retries = state.get("eval_retries", 0)
    
    if not context:
        return {"faithfulness": 1.0, "eval_retries": retries + 1}
        
    prompt = f"Rate faithfulness: does this answer use ONLY information from the context?\nReply with ONLY a number between 0.0 and 1.0.\nContext:\n{context}\nAnswer:\n{answer[:300]}"
    result = llm.invoke(prompt).content.strip()
    
    try:
        score = float(result.split()[0].replace(",", "."))
    except:
        score = 0.8
        
    return {"faithfulness": score, "eval_retries": retries + 1}

def save_node(state: CapstoneState) -> dict:
    messages = state.get("messages", [])
    messages = messages + [{"role": "assistant", "content": state["answer"]}]
    return {"messages": messages}


# ==========================================
# STEP 4: GRAPH ASSEMBLY
# ==========================================
def route_decision(state: CapstoneState) -> str:
    route = state.get("route", "retrieve")
    if route == "tool":
        return "tool"
    if route == "memory_only":
        return "skip"
    return "retrieve"

def eval_decision(state: CapstoneState) -> str:
    score = state.get("faithfulness", 1.0)
    retries = state.get("eval_retries", 0)
    if score >= 0.7 or retries >= 2:
        return "save"
    return "answer"

graph = StateGraph(CapstoneState)

graph.add_node("memory", memory_node)
graph.add_node("router", router_node)
graph.add_node("retrieve", retrieval_node)
graph.add_node("skip", skip_retrieval_node)
graph.add_node("tool", tool_node)
graph.add_node("answer", answer_node)
graph.add_node("eval", eval_node)
graph.add_node("save", save_node)

graph.set_entry_point("memory")
graph.add_edge("memory", "router")
graph.add_conditional_edges("router", route_decision, {
    "retrieve": "retrieve",
    "skip": "skip",
    "tool": "tool"
})
graph.add_edge("retrieve", "answer")
graph.add_edge("skip", "answer")
graph.add_edge("tool", "answer")
graph.add_edge("answer", "eval")
graph.add_conditional_edges("eval", eval_decision, {
    "answer": "answer",
    "save": "save"
})
graph.add_edge("save", END)

checkpointer = MemorySaver()
app = graph.compile(checkpointer=checkpointer)