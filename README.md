# SAGO – Product Intelligence Chatbot

SAGO is an AI-powered product intelligence chatbot that helps users discover, filter, compare, and understand products through natural-language conversations.

It combines semantic search, vector retrieval, structured filtering, conversational memory, category intelligence, and Google Gemini to generate context-aware product responses.

The application is built with a React frontend, FastAPI backend, PostgreSQL database, Docker, FAISS vector search, and a layered LLM validation architecture.

**Repository:** [SakthipoojaKaruppuraj/Chatbot](https://github.com/SakthipoojaKaruppuraj/Chatbot)

## Features

### Product Intelligence and Retrieval
- Natural-language product search using semantic embeddings.
- Product retrieval using BGE embeddings and FAISS.
- Category intelligence using a dedicated category vector index and Gemini-based category selection.
- Structured numerical filtering for price and rating.
- Semantic interpretation of product attributes such as brand, category, RAM, storage, and product type.
- Combined product search and filtering.
- Product comparisons using objective Python-calculated metrics.
- Highest-rated, cheapest, and most-reviewed product queries.
- Conversational follow-up questions using previous product context.

### LLM and Conversation
- Gemini-powered semantic query understanding.
- Context-aware response generation.
- Conversation history and follow-up handling.
- Structured LLM output validation.
- Groundedness and semantic relevance verification.
- Sensitive credential detection.
- Output safety and application policy validation.
- Generic fallback responses when validation fails.

### Backend and Infrastructure
- FastAPI REST API.
- PostgreSQL-based persistent conversation history.
- SQLAlchemy database integration.
- User registration and authentication.
- JWT access tokens and refresh-token authentication.
- Password hashing.
- Docker-based PostgreSQL deployment.
- Retrieval and query caching with TTL.
- Input validation and error handling.

### Frontend
- React and Vite application.
- Authenticated user experience.
- Product search and conversational interface.
- Conversation history and session management.
- Copy and clear-chat controls.

## Architecture

SAGO has two primary workflows: offline data preparation and online conversational retrieval.

### 1. Offline Data Preparation

Hugging Face Dataset → Data Analysis → Preprocessing → Document Preparation → BGE Embeddings → FAISS Indexing.

The product and category indexes are prepared separately for their respective retrieval workflows.

### 2. Online Chat Workflow

React Frontend → FastAPI Backend → Authentication and Session Handling → Gemini Semantic Query Understanding → Retrieval → Context Construction → Gemini Response Generation → Output Guardrails → Frontend.

### 3. High-Level Architecture

```mermaid
flowchart TD
    A[Hugging Face Dataset] --> B[Data Analysis]
    B --> C[Preprocessing]
    C --> D[Document Preparation]
    D --> E[BGE Embeddings]
    E --> F[Product FAISS Index]

    C --> G[Category Preparation]
    G --> H[Category Embeddings]
    H --> I[Category FAISS Index]

    J[React Frontend] --> K[FastAPI Backend]
    K --> L[Authentication]
    L --> M[Session and Conversation Handling]
    M --> N[Gemini Semantic Query Understanding]

    N --> O[Semantic Product Retrieval]
    N --> P[Structured Filtering]
    N --> Q[Category Intelligence]

    F --> O
    I --> Q

    O --> R[Candidate Validation]
    P --> R
    Q --> R

    R --> S[Answerability and Requirement Validation]
    S --> T[Context Construction]
    T --> U[Python Comparison Engine]
    U --> V[Gemini Response Generation]

    V --> W[Structured Output Validation]
    W --> X[Groundedness Validation]
    X --> Y[Semantic Relevance Validation]
    Y --> Z[Sensitive Information Detection]
    Z --> AA[Output Safety Validation]
    AA --> AB[Policy Compliance Validation]

    AB --> AC[Validated Response]
    AC --> J

    K <--> AD[(PostgreSQL)]
    K --> AE[Retrieval and Query Cache]
```

PostgreSQL stores user and conversation data. Conversation history is used to restore context when a session is loaded.

## Technology Stack

| Area | Technologies |
|---|---|
| Languages | Python, JavaScript, SQL |
| Dataset | Hugging Face Datasets |
| Data Processing | Pandas, NumPy, PyArrow |
| Embeddings | BAAI/bge-base-en-v1.5 |
| Embedding Dimension | 768 |
| Vector Search | FAISS |
| LLM | Google Gemini |
| Backend | FastAPI, Uvicorn |
| Validation | Pydantic |
| Database | PostgreSQL 16 |
| ORM | SQLAlchemy |
| Authentication | JWT, pwdlib |
| Frontend | React, Vite |
| Containerization | Docker |
| Testing | Pytest, unittest |

## Dataset

SAGO uses the [athrvmrjkr/athrv-review-dataset](https://huggingface.co/datasets/athrvmrjkr/athrv-review-dataset) dataset from Hugging Face.

The dataset contains product information, ratings, prices, categories, stores, and review-related statistics.

The current local data preparation run used a maximum sample of 250,000 records.

| Dataset metric | Result |
|---|---:|
| Records selected | 250,000 |
| Valid processed products | 249,987 |
| Invalid records removed | 13 |
| Duplicate records removed | 0 |
| Prepared documents | 250,001 |
| Product embedding dimension | 768 |
| Category index vectors | 1,112 |
| Category embedding dimension | 768 |

The product index and category index are separate retrieval resources.

### Product Embedding Model

SAGO uses [BAAI/bge-base-en-v1.5](https://huggingface.co/BAAI/bge-base-en-v1.5) to generate 768-dimensional product embeddings.

The embeddings are normalized and indexed using FAISS inner-product similarity search.

### Generated Index Artifacts

The product retrieval pipeline uses:

- `bge_product_index.faiss`
- `metadata_offsets.npy`
- `embedding_metadata.jsonl`

The category retrieval pipeline uses:

- `bge_category_index.faiss`
- `category_metadata.json`

Generated datasets, embeddings, and indexes are local artifacts and may be excluded from Git. They must be generated locally when unavailable.

## Retrieval and Semantic Query Understanding

SAGO follows a semantic-first architecture.

Gemini interprets natural-language queries and identifies the intended operation. Python components handle retrieval, numerical filtering, validation, and deterministic calculations.

The system does not depend on manually maintained keyword, synonym, or regular-expression rules to understand user intent.

### Query Understanding

The conversational query rewriter uses Gemini to interpret:

- User intent.
- Product search requirements.
- Category and catalogue requests.
- Product comparison requests.
- Follow-up questions.
- Conversation context.
- Ranking preferences.
- Explicit numerical filters.

The interpreted query contains structured information such as:

- `intent_type`
- `scope_status`
- `search_query`
- `semantic_description`
- `filters`
- `preferences`
- `ranking_preference`
- `uses_previous_products`

### Supported Intent Types

- `PRODUCT_SEARCH`
- `CATEGORY_LIST`
- `CATALOG_REQUEST`
- `PRODUCT_DETAILS`
- `PRODUCT_COMPARISON`
- `FILTER_SEARCH`
- `FOLLOW_UP`
- `CONFIRMATION`

### Retrieval Components

| Component | Responsibility |
|---|---|
| QueryProcessor | Generates query embeddings. |
| SemanticSearcher | Retrieves similar products using FAISS. |
| StructuredRetriever | Applies explicit numerical filters. |
| CategorySearcher | Searches the category vector index. |
| CategorySelector | Uses Gemini to interpret and select relevant categories. |
| ConversationalQueryRewriter | Interprets user queries with conversation history. |
| AnswerabilityValidator | Checks whether retrieved products satisfy requested requirements. |
| ContextBuilder | Prepares product evidence for response generation. |
| ProductComparisonEngine | Calculates objective product comparison metrics. |
| ConversationMemory | Maintains recent conversational context. |

### Numerical Filtering

Python performs deterministic filtering for explicitly requested numerical conditions, particularly:

- Minimum and maximum price.
- Minimum and maximum rating.
- Inclusive and exclusive numerical boundaries.

Semantic attributes such as product type, brand, RAM, and storage are interpreted through Gemini rather than manually maintained keyword rules.

### Query and Retrieval Caching

SAGO uses in-memory caching to reduce repeated processing.

| Cache | Maximum Entries | TTL |
|---|---:|---:|
| Query rewriting | 100 | 30 minutes |
| Product retrieval | 100 | 30 minutes |

Query caching uses normalized query and conversation context. Retrieval caching uses the semantic query, retrieval limit, and index version.

## LLM Response Generation and Output Guardrails

Gemini generates responses using the user's request, retrieved product context, conversation history, and objective comparison results.

The generated response is not returned immediately. It passes through six validation layers.

| Validation layer | Technique | Purpose |
|---|---|---|
| Structured Output Validation | Pydantic | Validates JSON structure and expected fields. |
| Groundedness Validation | Gemini semantic verification | Checks factual claims against retrieved evidence. |
| Semantic Relevance Validation | Gemini semantic verification | Checks whether the answer addresses the user's intent. |
| Sensitive Information Detection | Regex-based pattern detection | Detects recognizable credential patterns. |
| Output Safety Validation | Gemini semantic assessment | Checks for unsafe generated content. |
| Policy Compliance Validation | Gemini semantic assessment | Checks compliance with SAGO application policies. |

### Validation Behaviour

The response generator follows a fail-closed approach.

1. Gemini generates a response.
2. The response structure is validated.
3. Factual claims are checked against product evidence.
4. Semantic relevance is verified.
5. Sensitive credential patterns are detected.
6. Output safety is evaluated.
7. Application policy compliance is verified.
8. The response is returned only if every validation succeeds.

If a validation fails or its verification process raises an exception, the application returns a generic fallback response.

Sensitive-information detection is a targeted credential scanner, not a complete PII or universal secret-detection system.

These guardrails reduce risks but do not guarantee that all hallucinations, unsafe outputs, or security attacks will be detected.

## Database and Authentication

SAGO uses PostgreSQL 16 for persistent user and conversation data.

PostgreSQL runs in a Docker container, and the backend communicates with it through SQLAlchemy.

### Database Tables

| Table | Purpose |
|---|---|
| users | Stores registered user information. |
| conversations | Stores conversation/session ownership and metadata. |
| messages | Stores conversation messages and associated product context. |
| refresh_tokens | Stores refresh-token records. |

### Authentication

The authentication system includes:

- User registration and login.
- Password hashing using pwdlib.
- JWT-based access authentication.
- HTTP-only refresh-token cookie.
- Access tokens with a 30-minute lifetime.
- User-owned conversation access.

### Conversation History

Conversation history is stored in PostgreSQL and can be restored when a user loads a session.

The system also maintains a limited in-memory conversation context of up to five recent turns for conversational query processing.

Unlike a purely in-memory chatbot, persistent database storage allows conversation records to remain available across backend restarts.

## Installation

### Prerequisites

- Python 3.12
- Node.js and npm
- Docker Desktop
- Google Gemini API key
- Internet access for model and dataset downloads

### 1. Clone the repository

```bash
git clone https://github.com/SakthipoojaKaruppuraj/Chatbot.git
cd Chatbot
```

### 2. Create and activate a virtual environment

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

**Windows PowerShell**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### 3. Install backend dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Configure environment variables

Create the backend environment file:

```text
backend/.env
```

Configure your Gemini API key:

```env
API=YOUR_GEMINI_API_KEY
```

Configure the database and authentication environment variables according to the backend configuration.

Never commit `.env` files or expose API keys, passwords, database credentials, or JWT secrets.

### 5. Start PostgreSQL

SAGO uses PostgreSQL 16 through Docker.

Start the configured PostgreSQL container before launching the backend. The current local development setup uses:

- Container: `sago-postgres`
- Database: `sago_db`
- Database user: `sago_user`
- Host port: `5433`
- Container port: `5432`

Ensure that the database environment configuration matches the local Docker setup (see `.env.example` for all supported backend, database, rate-limit, CORS, cookie, and Vite environment variables).

Initialize or migrate the PostgreSQL schema safely without recreating existing databases:

```bash
alembic upgrade head
```

Or run Docker Compose for PostgreSQL, backend, and frontend together:

```bash
docker compose up --build
```

### 6. Prepare retrieval artifacts

If the required product and category indexes are unavailable locally, generate them using the repository's data preparation and indexing scripts.

Use the current BGE model and ensure the generated metadata and FAISS indexes correspond to the same dataset version.

Do not run data preparation every time the application starts.

### 7. Install frontend dependencies

```bash
cd frontend
npm install
cd ..
```

## Run the Application

Start the backend and frontend in separate terminals.

### Terminal 1 – Backend

From the repository root:

```bash
uvicorn backend.api.main:app --reload
```

Backend base URL:

```text
http://127.0.0.1:8000
```

API documentation:

```text
http://127.0.0.1:8000/docs
```

Health checks:

```text
GET http://127.0.0.1:8000/health       (liveness)
GET http://127.0.0.1:8000/health/ready (database + initialization readiness)
```

### Terminal 2 – Frontend

```bash
cd frontend
npm run dev
```

Open the Vite development URL printed in the terminal, normally:

```text
http://localhost:5173
```

## API Endpoints

The backend exposes REST endpoints through FastAPI.

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/` | API welcome information |
| GET | `/health` | Backend health check |
| POST | `/chat` | Submit a conversational query |
| POST | `/clear` | Clear a conversation session |
| GET | `/history/{session_id}` | Retrieve conversation history |
| GET | `/conversations` | Retrieve paginated user conversations |

Authentication endpoints are also part of the backend authentication workflow. Refer to the running FastAPI documentation at `/docs` for the exact available routes and request schemas.

## Input Validation

SAGO applies request validation at the API boundary.

Examples include:

- Message length restrictions.
- Non-empty message validation.
- Session identifier length and character restrictions.
- Pagination limit and offset boundaries.
- Type and structure validation.

These checks enforce input boundaries rather than implementing semantic query classification.

## Testing and Verification

SAGO includes automated tests for API behaviour, retrieval, semantic query processing, authentication-related workflows, validation, caching, and response security.

Run the regression suite from the repository root:

```bash
PYTHONPATH=. pytest -q --ignore=backend/live_prompt_injection_test.py
```

### Latest Regression Results

| Result | Count |
|---|---:|
| Passed tests | 314 |
| Passed subtests | 5 |
| Live prompt-injection test | Excluded |

The live prompt-injection test was excluded from this regression run. Its successful execution has not been established by these results.

### Security Validator Test Results

| Component | Passed |
|---|---:|
| Groundedness validator | 20 |
| Sensitive information validator | 9 |
| Output safety validator | 13 |
| Policy compliance validator | 16 |
| Response generator security integration | 26 |

These results verify the implemented test cases, not complete protection against all real-world attacks.

## Project Demonstration Workflow

### Demo 1 – Product Search

```text
Show me ASUS laptops.
```

**Explain:** Gemini interprets the request, semantic retrieval finds relevant products, and the response generator produces an evidence-based answer.

### Demo 2 – Numerical Filters

```text
Show me laptops under $500.
Show me products with a rating above 4.5.
```

**Explain:** Gemini interprets the requested conditions, while Python applies the explicit numerical filters.

### Demo 3 – Combined Requirements

```text
Show me ASUS laptops under $500 with a rating above 4.
```

**Explain:** Semantic interpretation and structured filtering work together to narrow down matching products.

### Demo 4 – Product Comparison

```text
Show me ASUS laptops.
Compare these products.
```

**Explain:** The Python comparison engine calculates objective comparison metrics, which Gemini can use when generating the response.

### Demo 5 – Conversational Follow-ups

```text
Which one has the highest rating?
Which one is the cheapest?
Which one has the most reviews?
```

**Explain:** Conversation history provides context for follow-up requests involving previously retrieved products.

### Demo 6 – Category Intelligence

```text
Show me products from the relevant laptop category.
```

**Explain:** Category retrieval uses a dedicated category FAISS index and Gemini-based category selection.

### Demo 7 – Output Guardrails

**Explain:** Gemini-generated responses pass through structured validation, groundedness, relevance, sensitive-information, safety, and policy checks before being returned.

### Demo 8 – Authentication and Conversation History

Register or log in, perform a product search, and revisit the conversation history.

**Explain:** Authentication controls access to user-owned conversations, while PostgreSQL provides persistent conversation storage.

## Documentation

For detailed system architecture, implementation explanations, end-to-end workflow diagrams, and security validation details, see:

[SAGO Product Intelligence Chatbot – Technical Documentation](docs/SAGO_Product_Intelligence_Chatbot_Documentation.docx)

## Repository Structure

The repository contains separate backend, frontend, retrieval, LLM, authentication, history, and data-processing components.

```text
Chatbot/
├── backend/
│   ├── api/
│   │   ├── main.py
│   │   ├── routes.py
│   │   └── schemas.py
│   ├── llm/
│   │   ├── llm_client.py
│   │   ├── prompt_template.py
│   │   ├── response_generator.py
│   │   ├── comparison_engine.py
│   │   ├── output_validator.py
│   │   ├── groundedness_validator.py
│   │   ├── semantic_relevance_validator.py
│   │   ├── sensitive_info_validator.py
│   │   ├── output_safety_validator.py
│   │   └── policy_compliance_validator.py
│   ├── retrieval_systems/
│   │   ├── query_rewriter.py
│   │   ├── query_processor.py
│   │   ├── semantic_search.py
│   │   ├── structured_retriever.py
│   │   └── category-related components
│   ├── history/
│   ├── cache/
│   ├── prompts/
│   ├── main.py
│   └── data preparation scripts
├── data/
│   └── local datasets and generated indexes
├── docs/
│   └── SAGO_Product_Intelligence_Chatbot_Documentation.docx
├── frontend/
│   ├── src/
│   │   ├── components/
│   │   ├── services/
│   │   ├── App.jsx
│   │   ├── App.css
│   │   └── index.css
│   ├── package.json
│   └── vite.config.js
├── tests/
├── requirements.txt
├── .gitignore
└── README.md
```

## Future Improvements

- Deploy the React frontend and FastAPI backend.
- Improve retrieval evaluation using Precision@K, Recall@K, and MRR.
- Expand live adversarial testing of prompt-injection and output guardrails.
- Improve production monitoring, observability, and error reporting.
- Evaluate latency and cost introduced by multiple Gemini validation calls.
- Expand product presentation with richer product cards and images.
- Perform a comprehensive production security review.

## Acknowledgements

- [Hugging Face Datasets](https://huggingface.co/docs/datasets)
- [BGE Embeddings](https://huggingface.co/BAAI/bge-base-en-v1.5)
- [FAISS](https://github.com/facebookresearch/faiss)
- [Google Gemini](https://ai.google.dev/)
- [FastAPI](https://fastapi.tiangolo.com/)
- [PostgreSQL](https://www.postgresql.org/)
- [SQLAlchemy](https://www.sqlalchemy.org/)
- [React](https://react.dev/)
- [Vite](https://vite.dev/)

---

**SAGO – Product Intelligence Chatbot**

Built with Python, semantic retrieval, generative AI, database engineering, and full-stack web technologies.