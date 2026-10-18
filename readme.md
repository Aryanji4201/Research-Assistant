# 🤖 Multi-Agent RAG-Based AI Research Assistant

An AI-powered research assistant designed to retrieve information from documents, generate context-aware answers, and make research more efficient using Retrieval-Augmented Generation (RAG).

## 📌 Overview

The **Multi-Agent RAG-Based AI Research Assistant** aims to simplify the research process by combining Large Language Models (LLMs), semantic search, vector databases, and an agent-based architecture.

The system processes research documents, converts them into searchable vector embeddings, retrieves relevant information based on user queries, and uses an LLM to generate answers grounded in the available context.

The project is being developed to extend this foundation into a multi-agent research workflow with automated fact-checking and evidence-based responses.

## 🎯 Objectives

- Build an intelligent assistant for research-oriented queries.
- Retrieve relevant information from PDF documents using semantic similarity.
- Generate context-aware responses using an LLM.
- Store and search document embeddings efficiently.
- Develop a foundation for multi-agent collaboration and automated fact-checking.
- Improve the reliability and traceability of AI-generated research answers.

## 🛠️ Tech Stack

| Technology | Purpose |
|---|---|
| Python 3.13 | Core programming language |
| Google Gemini | LLM-based response generation |
| Sentence Transformers | Text embedding generation |
| `all-MiniLM-L6-v2` | Semantic embedding model |
| PostgreSQL 17 | Relational database |
| pgvector | Vector similarity search |
| SQLAlchemy | Database interaction |
| Psycopg | PostgreSQL connectivity |
| Docker | Database containerization |

**Planned extensions:** LangGraph for multi-agent orchestration, Streamlit for the user interface, and web search/scraping for external research sources.

## 🏗️ System Architecture

```text
             User Query
                  |
                  v
        Query Processing
                  |
                  v
       Semantic Embedding
                  |
                  v
       PostgreSQL + pgvector
                  |
                  v
        Relevant Chunk Retrieval
                  |
                  v
       Context + Retrieved Evidence
                  |
                  v
          Google Gemini LLM
                  |
                  v
          Generated Answer
```

The architecture follows a Retrieval-Augmented Generation pipeline, grounding responses in retrieved document context instead of relying exclusively on the LLM's internal knowledge.

## ⚙️ How It Works

1. **Document Ingestion:** Research documents are loaded and prepared for processing.
2. **Text Chunking:** Documents are divided into smaller chunks for efficient retrieval.
3. **Embedding Generation:** Sentence Transformers converts text chunks into 384-dimensional vector embeddings.
4. **Vector Storage:** Embeddings and associated document metadata are stored in PostgreSQL using pgvector.
5. **Semantic Retrieval:** User queries are matched against stored embeddings using cosine similarity.
6. **Context Preparation:** Relevant chunks and available metadata are assembled into context.
7. **Answer Generation:** Google Gemini generates an answer using the retrieved evidence.

## ✨ Current Implementation

- PDF document processing and text extraction.
- Text chunking for retrieval.
- Embedding generation using `all-MiniLM-L6-v2`.
- PostgreSQL and pgvector integration.
- Cosine-similarity-based semantic retrieval.
- Top-k retrieval with configurable similarity filtering.
- Document and page metadata filtering.
- Context-aware RAG answer generation using Google Gemini.
- Docker-based PostgreSQL environment.

## 🚀 Getting Started

### Prerequisites

- Python 3.13
- Docker Desktop
- Google Gemini API key
- Git

### 1. Clone the Repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd multi-agent-research-assistant
```

### 2. Create a Virtual Environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies

If a `requirements.txt` file is available:

```bash
pip install -r requirements.txt
```

Otherwise, install the dependencies specified by your project configuration.

### 4. Configure Environment Variables

Create a `.env` file in the project root:

```env
GEMINI_API_KEY=your_gemini_api_key
DATABASE_URL=postgresql+psycopg://research_user:your_password@localhost:5432/research_db
```

Use the database credentials configured in your Docker Compose file. Never commit your `.env` file or expose API keys publicly.

### 5. Start PostgreSQL with Docker

If your repository contains a `docker-compose.yml` file:

```bash
docker compose up -d
```

Ensure PostgreSQL is running and the pgvector extension and required database tables have been initialized.

### 6. Run the Application

Run the ingestion, retrieval, and RAG pipeline using the entry points defined in your repository.

For example, if your project contains the corresponding Python modules:

```bash
python -m rag.ingest
python -m rag.retriever
python -m rag.rag_pipeline
```

Adjust the commands according to your actual project structure.

## 🔬 Example Use Case

**User Query:**

"What is deep learning?"

**Processing:**

- Convert the query into an embedding.
- Retrieve the most relevant chunks from the document database.
- Supply the retrieved context to the LLM.
- Generate a context-aware answer.

The response depends on the documents available in the knowledge base and the quality of the retrieved evidence.

## 🗺️ Future Roadmap

- [ ] Implement specialized research agents.
- [ ] Introduce LangGraph for multi-agent workflow orchestration.
- [ ] Add automated fact-checking and claim verification.
- [ ] Include source references and evidence for generated claims.
- [ ] Integrate web search and webpage extraction.
- [ ] Build an interactive Streamlit interface.
- [ ] Add conversation history and follow-up questions.
- [ ] Evaluate retrieval quality and answer faithfulness.
- [ ] Add automated tests and improve error handling.

## 🔐 Security

- Store API keys and database credentials in environment variables.
- Keep `.env` files out of version control.
- Avoid uploading private or confidential research documents.
- Validate document inputs and handle errors during ingestion.

## 🤝 Contributing

Contributions, suggestions, and feedback are welcome.

1. Fork the repository.
2. Create a feature branch.
3. Commit your changes.
4. Open a pull request.

## 👨‍💻 Author

**Aryan Kumar Prajapati**

GitHub: [@Aryanji4201](https://github.com/Aryanji4201)

---

⭐ If you find this project interesting, consider giving the repository a star!

*Built as an exploration of Retrieval-Augmented Generation, vector databases, LLMs, and multi-agent AI research workflows.*
