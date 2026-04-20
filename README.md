# AI Study Buddy

![Python](https://img.shields.io/badge/Python-3.x-blue?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-App-red?logo=streamlit&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-Agent%20Workflow-0f172a)
![ChromaDB](https://img.shields.io/badge/ChromaDB-Vector%20Store-3b82f6)
![RAG](https://img.shields.io/badge/RAG-Retrieval%20Augmented%20Generation-10b981)
![Status](https://img.shields.io/badge/Status-Portfolio%20Project-8b5cf6)

An agentic RAG study assistant for answering questions about core AI and machine learning concepts. The project combines a curated knowledge base, semantic retrieval with ChromaDB, a LangGraph workflow for routing and response generation, and a Streamlit chat interface for interactive use.

## Highlights

- Built an agentic RAG workflow with retrieval, memory, and tool-routing behavior
- Added semantic search over a curated AI/ML knowledge base using ChromaDB embeddings
- Developed an interactive Streamlit interface for question answering and source display
- Included evaluation-oriented logic for answer faithfulness and test-driven iteration

## Demo Focus

This repository is best presented as a portfolio project that demonstrates practical LLM application design. It shows how to combine retrieval, orchestration, tool use, conversational memory, and lightweight evaluation into a focused domain assistant rather than a generic chatbot.

## Overview

AI Study Buddy is designed as a capstone-style learning project focused on practical agent engineering. Instead of acting like a general-purpose chatbot, it is scoped to a compact domain: foundational AI and ML topics such as Transformers, LLMs, RLHF, RAG, prompt engineering, and gradient descent.

The system routes each user question through a simple agent workflow:

- `retrieve` for knowledge-base-backed concept questions
- `memory_only` for lightweight conversational follow-ups
- `tool` for prompt token estimation

The result is a small but clear example of how retrieval, tool use, short-term memory, and response generation can be combined into a domain-specific assistant.

## Features

- Retrieval-augmented question answering over a curated AI/ML knowledge base
- Agent routing with LangGraph to decide between retrieval, memory, and tool usage
- Semantic search using `SentenceTransformer` embeddings and `ChromaDB`
- Streamlit chat UI for interactive exploration
- Token estimation tool for rough prompt-cost awareness
- Conversation memory using `MemorySaver`
- Notebook-based experimentation, testing, and evaluation workflow

## Resume-Style Summary

If you want to describe this project in a portfolio, resume, or interview, this wording works well:

`Built an agentic RAG-based study assistant using LangGraph, ChromaDB, SentenceTransformers, and Streamlit to answer AI/ML questions through semantic retrieval, tool routing, and conversational memory.`

## How It Works

The main application loads 10 knowledge-base documents covering core AI topics, embeds them with `all-MiniLM-L6-v2`, and stores them in a Chroma collection. When a user asks a question:

1. The agent records the recent message history.
2. A router decides whether the question should use retrieval, memory-only handling, or the token tool.
3. If retrieval is selected, the system performs semantic search over the stored documents.
4. The selected context is passed to the language model.
5. The assistant returns an answer and, in the Streamlit app, shows the matched source topics.

The standalone `agent.py` version extends this flow with an additional faithfulness evaluation loop before saving the final response.

## Architecture

### Streamlit App Flow

`memory -> router -> retrieve/tool/answer -> END`

### Agent Graph in `agent.py`

`memory -> router -> retrieve/skip/tool -> answer -> eval -> save -> END`

This second graph adds:

- retrieval skipping for conversational follow-ups
- an LLM-based faithfulness scoring step
- retry logic before saving the final answer to memory

## Knowledge Base

The current project uses a curated in-code knowledge base rather than external files or PDFs. The documents cover:

- Transformers
- Large Language Models
- Reinforcement Learning from Human Feedback
- Retrieval-Augmented Generation
- Fine-tuning
- Neural Networks
- Overfitting
- Prompt Engineering
- Supervised Learning
- Gradient Descent

This makes the project easy to run and understand, while still demonstrating the retrieval pipeline clearly.

## Project Structure

- `capstone_streamlit.py`  
  Streamlit application with the interactive chat interface and a simplified LangGraph workflow.

- `agent.py`  
  Core agent graph implementation with memory, routing, retrieval, tool use, answer generation, and faithfulness evaluation.

- `day13_capstone.ipynb`  
  Notebook containing the capstone build process, retrieval checks, test prompts, and evaluation experiments.

- `.gitignore`  
  Ignore rules for local environment files and common Python artifacts.

## Tech Stack

- Python
- Streamlit
- LangGraph
- LangChain Core
- LangChain Groq
- ChromaDB
- SentenceTransformers
- python-dotenv

## Setup

### 1. Clone the Repository

```bash
git clone https://github.com/himalaydhall/AI-Study-Buddy.git
cd AI-Study-Buddy
```

### 2. Create a Virtual Environment

Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

macOS/Linux:

```bash
python -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install streamlit chromadb python-dotenv sentence-transformers langchain-groq langchain-core langgraph
```

Depending on your environment, `sentence-transformers` may also pull in additional backend dependencies such as PyTorch.

### 4. Add Environment Variables

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_groq_api_key_here
```

## Running the App

Start the Streamlit interface with:

```bash
streamlit run capstone_streamlit.py
```

Once the app starts, you can ask questions like:

- `What is RLHF?`
- `Explain the Transformer architecture in simple terms.`
- `How does RAG reduce hallucinations?`
- `Estimate the tokens in this prompt: Write a summary of reinforcement learning.`

## Using the Notebook

The notebook is useful if you want to understand or demonstrate how the project was built step by step. It includes:

- domain selection and project framing
- knowledge-base construction
- retrieval checks
- graph design
- question routing logic
- tool integration
- evaluation and testing experiments

Use the notebook when you want the project narrative and experimentation history. Use the Streamlit app when you want the interactive product experience.

## Evaluation

The notebook includes evaluation-oriented work such as:

- retrieval relevance checks
- test questions including red-team-style prompts
- manual faithfulness scoring
- optional RAG evaluation experiments

This project is primarily a learning and demonstration system, so the evaluation setup should be treated as exploratory rather than production-grade benchmarking.

## Limitations

- The knowledge base is currently hard-coded and limited to 10 short documents.
- The project does not yet ingest PDFs, websites, or uploaded files.
- Token estimation is approximate and not based on a tokenizer from a specific model provider.
- The faithfulness scoring step in `agent.py` is LLM-based and heuristic rather than deterministic.
- There is no packaged `requirements.txt` or deployment configuration yet.

## Future Improvements

- Add document ingestion from PDFs or user-uploaded files
- Persist the vector database across sessions
- Replace rough token counting with model-specific tokenization
- Expand the knowledge base beyond the current curated topic list
- Add quiz mode for active learning
- Improve evaluation with a more structured benchmark suite

## Why This Project Matters

This project is a compact example of agentic system design. It shows how to move beyond a single prompt-response interaction and build a workflow that can decide when to retrieve information, when to use a tool, and how to keep limited conversational state.

For learners, it is also a practical bridge between notebook experimentation and a usable interactive application.

## Repository Status

The repository currently contains:

- a working Streamlit app
- a standalone LangGraph agent implementation
- a notebook that documents the capstone workflow

It is best understood as a strong educational prototype and portfolio project, with clear room to grow into a more fully featured document intelligence system.

## Suggested GitHub Description

`An agentic RAG study assistant built with LangGraph, ChromaDB, Groq, and Streamlit for AI/ML question answering.`
