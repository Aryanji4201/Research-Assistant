# 🤖 Multi-Agent RAG-Based AI Research Assistant

An intelligent research assistant powered by **Retrieval-Augmented Generation (RAG)** and **Multi-Agent AI Architecture** that helps users analyze research documents, generate context-aware answers, and verify factual claims using supporting evidence.

The system combines document retrieval, LLM-powered answer generation, and automated fact-checking to make AI-generated research more reliable and trustworthy.

---

## 🚀 Overview

The Multi-Agent RAG-Based AI Research Assistant is designed to simplify research by allowing users to upload PDF documents and ask questions based on their content.

Unlike traditional AI chatbots, this system retrieves relevant information from uploaded documents before generating answers.

It uses specialized AI agents working together to generate responses, evaluate factual claims, and improve answer reliability through an iterative verification process.

## ✨ Key Features

- 📄 **PDF Document Upload:** Upload and manage research documents.
- 🔍 **Semantic Search:** Retrieve relevant information using vector embeddings.
- 🧠 **Retrieval-Augmented Generation:** Generate answers grounded in document context.
- 🤖 **Multi-Agent Architecture:** Specialized agents collaborate throughout the research workflow.
- ✍️ **AI Answer Generation:** Generate structured, context-aware research responses.
- 🔎 **Automated Fact-Checking:** Verify generated claims against retrieved document evidence.
- 🔄 **Iterative Refinement:** Revise responses based on verification feedback.
- 📚 **Source-Based Responses:** Provide supporting document references for generated claims.
- 🗄️ **Document Management:** View, organize, and delete uploaded documents.
- 🖥️ **Interactive Interface:** User-friendly Streamlit application.

## 🏗️ System Architecture

The system follows a multi-agent workflow:

1. **User Input:** User uploads research PDFs and submits a research query.
2. **RAG Retrieval:** Relevant document chunks are retrieved using semantic similarity.
3. **Research/Reader Agent:** Processes retrieved information and prepares relevant context.
4. **Writer Agent:** Generates a structured response using the available evidence.
5. **Critic Agent:** Extracts and verifies factual claims against supporting sources.
6. **Revision Loop:** If verification identifies unsupported claims, feedback is sent back for improvement.
7. **Final Output:** The verified and refined response is presented to the user.

## 🧰 Tech Stack

| Technology | Purpose |
|---|---|
| Python 3.13 | Core programming language |
| Google Gemini | Large Language Model |
| LangGraph | Multi-agent workflow orchestration |
| LangChain | LLM application development |
| Sentence Transformers | Text embeddings |
| all-MiniLM-L6-v2 | Embedding model |
| PostgreSQL 17 | Database |
| pgvector | Vector similarity search |
| SQLAlchemy | Database operations |
| Psycopg | PostgreSQL connectivity |
| Streamlit | User interface |
| Docker | Database containerization |

## ⚙️ How It Works

### 1. Document Ingestion
- Upload PDF research documents.
- Extract and divide document text into smaller chunks.
- Generate vector embeddings for each chunk.
- Store embeddings and metadata in PostgreSQL using pgvector.

### 2. Semantic Retrieval
- Convert the user's query into an embedding.
- Perform similarity-based vector search.
- Retrieve the most relevant document chunks.
- Apply document and page-level filtering when required.

### 3. Multi-Agent Processing
- The Reader/Research workflow processes retrieved evidence.
- The Writer Agent generates an answer.
- The Critic Agent evaluates factual claims.
- Unsupported claims trigger a revision cycle.

### 4. Automated Verification
- Extract claims from generated responses.
- Compare claims against retrieved evidence.
- Generate verification feedback.
- Allow the Writer Agent to improve its response.
- Return the final refined answer.

## 📂 Project Structure

```text
Research-Assistant/
│
├── agents/
│   ├── graph.py
│   └── critic.py
│
├── app/
│   └── streamlit_app.py
│
├── database/
│   └── document_queries.py
│
├── rag/
│   ├── ingest.py
│   ├── retriever.py
│   └── rag_pipeline.py
│
├── tools/
│
├── docker-compose.yml
├── requirements.txt
├── test_setup.py
├── .gitignore
└── README.md
```

## 💻 Installation & Setup

### Prerequisites

- Python 3.13
- Docker Desktop
- Google Gemini API Key
- Git

### 1. Clone the Repository

```bash
git clone https://github.com/Aryanji4201/Research-Assistant.git

cd Research-Assistant
```

### 2. Create a Virtual Environment

```bash
python3 -m venv .venv

source .venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables

Create a `.env` file in the project root:

```env
GEMINI_API_KEY=your_gemini_api_key

DATABASE_URL=postgresql+psycopg://research_user:your_password@localhost:5432/research_db
```

Use the database credentials configured in your Docker Compose file.

**Important:** Never commit your `.env` file or expose API keys publicly.

### 5. Start PostgreSQL

```bash
docker compose up -d
```

Ensure PostgreSQL and the pgvector extension are initialized correctly.

### 6. Run the Application

```bash
streamlit run app/streamlit_app.py
```

Open the local Streamlit URL displayed in your terminal.

## 🎯 Example Use Case

**User Query:**

"What are the main contributions of the Transformer architecture?"

**System Workflow:**

- Retrieve relevant information from uploaded research papers.
- Generate an answer using the retrieved context.
- Extract factual claims from the generated answer.
- Verify claims against available document evidence.
- Revise unsupported statements.
- Present the final research response with supporting references.

## 🔮 Future Enhancements

- Integration of external web search for broader research.
- Support for additional document formats.
- Advanced source credibility evaluation.
- Improved claim verification using multiple sources.
- Conversation history and memory.
- Enhanced retrieval evaluation and performance optimization.

## 👨‍💻 Author

**Aryan Kumar Prajapati**

B.Tech – Computer Science & Engineering

- GitHub: [@Aryanji4201](https://github.com/Aryanji4201)
- Project Repository: [Multi-Agent RAG Research Assistant](https://github.com/Aryanji4201/Research-Assistant)

---

⭐ If you find this project interesting, consider giving it a star!

*Built with Python, RAG, LLMs, Vector Databases, and Multi-Agent AI.*
