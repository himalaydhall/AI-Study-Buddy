
"""
capstone_streamlit.py — AI StudyMate Agent
Run: streamlit run capstone_streamlit.py
"""
import streamlit as st
import uuid
import os
import chromadb
from dotenv import load_dotenv
from typing import TypedDict, List
from sentence_transformers import SentenceTransformer
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver

load_dotenv()

st.set_page_config(page_title="AI StudyMate", page_icon="🤖", layout="centered")
st.title("🤖 AI StudyMate")
st.caption("An intelligent study assistant that explains Generative AI concepts and calculates prompt costs using RAG.")

# ── Node and State Logic ───────────────────────────
class CapstoneState(TypedDict):
    question:      str
    messages:      List[dict]
    route:         str
    retrieved:     str
    sources:       List[str]
    tool_result:   str
    answer:        str
    faithfulness:  float
    eval_retries:  int
    quiz_score:    int

@st.cache_resource
def load_agent():
    llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0, api_key=os.getenv("GROQ_API_KEY"))
    embedder = SentenceTransformer("all-MiniLM-L6-v2")
    client = chromadb.Client()
    try: client.delete_collection("capstone_kb")
    except: pass
    collection = client.create_collection("capstone_kb")

    DOCUMENTS = [
        {
                "id": "doc_001",
                "topic": "Transformers",
                "text": "The Transformer is a deep learning architecture introduced in the paper 'Attention is All You Need'. It relies on self-attention mechanisms to process entire sequences of data in parallel, making it highly efficient for Natural Language Processing tasks compared to older RNNs."
        },
        {
                "id": "doc_002",
                "topic": "Large Language Models (LLMs)",
                "text": "LLMs are AI models trained on vast amounts of text data to understand and generate human-like language. They are typically based on the Transformer architecture and use billions of parameters to predict the next token in a sequence."
        },
        {
                "id": "doc_003",
                "topic": "Reinforcement Learning from Human Feedback (RLHF)",
                "text": "RLHF is a technique used to fine-tune LLMs so they align better with human values and instructions. It involves humans ranking model outputs, which is then used to train a reward model to guide the LLM's behavior."
        },
        {
                "id": "doc_004",
                "topic": "Retrieval-Augmented Generation (RAG)",
                "text": "RAG is a framework that improves LLM accuracy by fetching relevant documents from an external database and providing them as context. This reduces hallucinations and allows the model to answer questions about private or up-to-date data."
        },
        {
                "id": "doc_005",
                "topic": "Fine-tuning",
                "text": "Fine-tuning is the process of taking a pre-trained model and training it further on a smaller, specific dataset. This adapts the model to a particular domain, such as medical advice, legal documents, or specialized programming languages."
        },
        {
                "id": "doc_006",
                "topic": "Neural Networks",
                "text": "Neural networks are computing systems inspired by the biological brain. They consist of layers of interconnected 'neurons' that process data. Deep learning refers to neural networks with many hidden layers between the input and output."
        },
        {
                "id": "doc_007",
                "topic": "Overfitting",
                "text": "Overfitting occurs when a machine learning model learns the training data too well, including its noise and outliers. This leads to poor performance on new, unseen data. Techniques like dropout and regularization help prevent this."
        },
        {
                "id": "doc_008",
                "topic": "Prompt Engineering",
                "text": "Prompt engineering is the craft of designing inputs for LLMs to get the best possible output. Techniques include few-shot prompting, Chain-of-Thought (CoT) reasoning, and providing explicit system instructions."
        },
        {
                "id": "doc_009",
                "topic": "Supervised Learning",
                "text": "Supervised learning is a type of machine learning where the model is trained on labeled data. The model learns a mapping from inputs to outputs based on example pairs, such as identifying images of cats versus dogs."
        },
        {
                "id": "doc_010",
                "topic": "Gradient Descent",
                "text": "Gradient descent is an optimization algorithm used to minimize the loss function in a machine learning model. It iteratively adjusts the model's parameters in the direction that most reduces the error."
        }
]

    texts = [d["text"] for d in DOCUMENTS]
    collection.add(
        documents=texts,
        embeddings=embedder.encode(texts).tolist(),
        ids=[d["id"] for d in DOCUMENTS],
        metadatas=[{"topic":d["topic"]} for d in DOCUMENTS]
    )

    # --- Define Nodes ---
    def memory_node(state):
        msgs = state.get("messages", []) + [{"role": "user", "content": state["question"]}]
        return {"messages": msgs[-6:]}

    def router_node(state):
        prompt = f"Route this question: {state['question']}. Reply ONLY: retrieve / memory_only / tool"
        decision = llm.invoke(prompt).content.strip().lower()
        if "tool" in decision: route = "tool"
        elif "memory" in decision: route = "memory_only"
        else: route = "retrieve"
        return {"route": route}

    def retrieval_node(state):
        q_emb = embedder.encode([state["question"]]).tolist()
        results = collection.query(query_embeddings=q_emb, n_results=3)
        context = "\n\n".join(results["documents"][0])
        return {"retrieved": context, "sources": [m["topic"] for m in results["metadatas"][0]]}

    def tool_node(state):
        tokens = int(len(state["question"].split()) * 1.3)
        return {"tool_result": f"Estimated tokens: {tokens}"}

    def answer_node(state):
        sys = "You are an AI Study Buddy. Use context: " + state.get("retrieved", "")
        res = llm.invoke([SystemMessage(content=sys), HumanMessage(content=state["question"])])
        return {"answer": res.content}

    # --- Build Graph ---
    builder = StateGraph(CapstoneState)
    builder.add_node("memory", memory_node)
    builder.add_node("router", router_node)
    builder.add_node("retrieve", retrieval_node)
    builder.add_node("tool", tool_node)
    builder.add_node("answer", answer_node)
    builder.set_entry_point("memory")
    builder.add_edge("memory", "router")
    builder.add_conditional_edges("router", lambda x: x["route"],
                                  {"retrieve": "retrieve", "tool": "tool", "memory_only": "answer"})
    builder.add_edge("retrieve", "answer")
    builder.add_edge("tool", "answer")
    builder.add_edge("answer", END)

    return builder.compile(checkpointer=MemorySaver()), embedder, collection

try:
    agent_app, embedder, collection = load_agent()
    st.success(f"✅ Knowledge base loaded — {collection.count()} documents")
except Exception as e:
    st.error(f"Failed to load agent: {e}")
    st.stop()

if "messages" not in st.session_state:
    st.session_state.messages = []
if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())[:8]

with st.sidebar:
    st.header("Topics")
    for t in ['Transformers', 'Large Language Models (LLMs)', 'Reinforcement Learning from Human Feedback (RLHF)', 'Retrieval-Augmented Generation (RAG)', 'Fine-tuning', 'Neural Networks', 'Overfitting', 'Prompt Engineering', 'Supervised Learning', 'Gradient Descent']: st.write(f"• {t}")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]): st.write(msg["content"])

if prompt := st.chat_input("Ask AI StudyMate..."):
    st.chat_message("user").write(prompt)
    st.session_state.messages.append({"role":"user","content":prompt})
    with st.chat_message("assistant"):
        result = agent_app.invoke({"question": prompt}, config={"configurable": {"thread_id": st.session_state.thread_id}})
        answer = result["answer"]
        st.write(answer)
        if "sources" in result: st.caption(f"Sources: {result['sources']}")
    st.session_state.messages.append({"role":"assistant","content":answer})
