# Official Syllabus Assistant

An AI-powered syllabus assistant that helps students understand academic syllabus documents by asking questions in natural language. It uses Retrieval-Augmented Generation (RAG) to retrieve relevant information from uploaded PDFs and generate context-aware answers with source references.

## Project Overview

The Official Syllabus Assistant allows students to upload academic syllabus PDFs and interact with them through an AI chatbot.

Instead of manually searching through lengthy PDF documents, students can ask questions and receive relevant answers along with document names and page references.

### Key Features

- **PDF Upload:** Upload academic syllabus documents.
- **PDF Processing:** Extract text from PDFs using PyMuPDF.
- **Text Chunking:** Split extracted content into smaller chunks.
- **Semantic Search:** Retrieve relevant information using embeddings and FAISS.
- **AI Chatbot:** Ask questions using natural language.
- **RAG Architecture:** Generate answers using retrieved syllabus content.
- **Source References:** Display document names and page numbers.
- **AI Agent:** Support agent-based question answering with tool calling.
- **Conversation Memory:** Maintain conversation history using Django sessions.
- **REST APIs:** Access application functionality through Django REST Framework.
- **Health Monitoring:** Check Ollama and model availability.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Backend Framework | Django |
| API Framework | Django REST Framework |
| AI Framework | LangChain |
| LLM | Llama 3.2 3B |
| Local Model Runtime | Ollama |
| Embedding Model | Nomic Embed Text |
| Vector Store | FAISS |
| PDF Processing | PyMuPDF |
| Text Chunking | LangChain Text Splitters |
| Database | SQLite |
| API Documentation | drf-spectacular |
| API Testing | Postman |

## System Architecture

```text
              Student
                 |
                 v
          Frontend / Client
                 |
                 v
       Django REST Framework
                 |
                 v
       Official Syllabus Assistant
                 |
          +------+------+
          |             |
          v             v
     Normal RAG       AI Agent
       Pipeline       Pipeline
          |             |
          +------+------+
                 |
                 v
           User Question
                 |
                 v
         Nomic Embeddings
                 |
                 v
          FAISS Vector Search
                 |
                 v
        Relevant PDF Chunks
                 |
                 v
          Ollama LLM
          Llama 3.2 3B
                 |
                 v
       Generated Answer
                 |
                 v
       Source References
       Document + Page Number
```

## Document Processing Workflow

When a student uploads a syllabus PDF, the application follows these steps:

1. Receive and validate the uploaded PDF.
2. Extract PDF text using PyMuPDF.
3. Divide the extracted text into smaller chunks.
4. Generate embeddings using Nomic Embed Text.
5. Store embeddings in the FAISS vector index.
6. Save document metadata and chunk information in SQLite.
7. Mark the document as ready for questions.

## Question Answering Workflow

When a student asks a question:

1. Receive the question through the chat API.
2. Validate the request.
3. Retrieve previous conversation messages from the Django session.
4. Convert the question into an embedding.
5. Search FAISS for relevant syllabus chunks.
6. Pass retrieved context and the question to the LLM.
7. Generate an answer using Ollama and Llama 3.2 3B.
8. Return the answer with source document and page references.
9. Store the conversation in SQLite.

## Project Structure

```text
official-syllabus-assistant/
│
├── config/
│   ├── settings.py
│   ├── urls.py
│   └── wsgi.py
│
├── syllabus/
│   ├── agents/
│   │   ├── agent.py
│   │   └── tools/
│   │
│   ├── rag/
│   │   ├── chain.py
│   │   └── retriever.py
│   │
│   ├── services/
│   │   ├── embedding.py
│   │   ├── vector_store.py
│   │   ├── pdf_processor.py
│   │   └── chunking.py
│   │
│   ├── management/
│   │   └── commands/
│   │
│   ├── migrations/
│   ├── models.py
│   ├── serializers.py
│   ├── views.py
│   └── urls.py
│
├── media/
├── faiss_indexes/
├── venv/
├── .env.example
├── .gitignore
├── manage.py
├── requirements.txt
└── README.md
```

*Note: The structure above represents the main application components. Some files and folders may differ depending on the current implementation.*

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/official-syllabus-assistant.git

cd official-syllabus-assistant
```

### 2. Create a Virtual Environment

Windows:

```powershell
python -m venv venv
venv\Scripts\activate
```

### 3. Install Dependencies

```powershell
pip install -r requirements.txt
```

### 4. Install Ollama

Download Ollama:

https://ollama.com/download

Pull the required models:

```powershell
ollama pull llama3.2:3b
ollama pull nomic-embed-text
```

Verify installed models:

```powershell
ollama list
```

Make sure the Ollama service is running.

### 5. Configure Environment Variables

Copy the example environment file:

```powershell
Copy-Item .env.example .env
```

Configure your `.env` file with your local settings:

```env
DJANGO_SECRET_KEY=your-secret-key
DJANGO_DEBUG=true
DJANGO_ALLOWED_HOSTS=localhost,127.0.0.1
SQLITE_PATH=db.sqlite3
MAX_UPLOAD_SIZE=26214400

OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_CHAT_MODEL=llama3.2:3b
OLLAMA_EMBEDDING_MODEL=nomic-embed-text

FAISS_INDEX_DIR=./faiss_indexes
```

Generate a Django secret key:

```powershell
python -c "from django.core.management.utils import get_random_secret_key; print(get_random_secret_key())"
```

Use the generated value in `DJANGO_SECRET_KEY`.

### 6. Run Database Migrations

```powershell
python manage.py migrate
```

### 7. Start the Django Server

```powershell
python manage.py runserver
```

The application will be available at:

http://127.0.0.1:8000/

## API Endpoints

Base URL:

`http://127.0.0.1:8000`

| Method | Endpoint | Description |
|---|---|---|
| GET | `/api/health/` | Check application and Ollama health |
| GET | `/api/documents/` | List uploaded documents |
| POST | `/api/documents/upload/` | Upload a syllabus PDF |
| GET | `/api/documents/{document_id}/` | Get document details |
| GET | `/api/subjects/` | Retrieve syllabus subjects |
| POST | `/api/chat/` | Ask a question |
| GET | `/api/chat/history/` | Retrieve conversation history |
| DELETE | `/api/chat/history/` | Clear conversation history |

## API Documentation

Interactive API documentation is available through Swagger UI:

http://127.0.0.1:8000/api/docs/

OpenAPI schema:

http://127.0.0.1:8000/api/schema/

## API Testing

You can test the APIs using Postman.

Recommended testing sequence:

1. Check the health endpoint.
2. Upload a syllabus PDF.
3. Verify document processing status.
4. Retrieve uploaded documents.
5. Ask questions about the uploaded syllabus.
6. Verify answers and source references.
7. Test conversation history.
8. Test the AI agent mode.

## AI Models

### Llama 3.2 3B

Used as the language model to generate natural language answers based on retrieved syllabus content.

### Nomic Embed Text

Used to convert questions and document chunks into numerical vector representations for semantic search.

### FAISS

Used to efficiently search and retrieve relevant document chunks based on vector similarity.

## Security and Configuration

- Environment variables are used for sensitive configuration.
- Actual `.env` files are excluded from Git.
- Uploaded PDFs are stored separately from source code.
- API input validation is handled using Django REST Framework serializers.
- Session-based conversation memory is used to maintain chat context.

## Future Enhancements

- Modern responsive frontend dashboard.
- Support for multiple academic documents.
- Improved retrieval and relevance evaluation.
- Streaming AI responses.
- More advanced document citation and preview functionality.
- User authentication and individual document libraries.
- Background PDF processing for larger documents.

## Author

**Your Name** : v sri pavan

AI / Machine Learning Developer

GitHub: https://github.com/sripavan24

---

**Project:** Official Syllabus Assistant

**Architecture:** Retrieval-Augmented Generation (RAG)

**Purpose:** Making academic syllabus information easier to access through conversational AI.


