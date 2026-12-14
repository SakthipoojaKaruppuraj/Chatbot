# SAGO – Product Intelligence Chatbot

SAGO is an AI-powered product intelligence chatbot that helps users discover products through natural-language queries. It combines semantic search, structured product filtering, conversational memory, and Google Gemini to provide relevant, context-aware product responses.

**Repository:** https://github.com/SakthipoojaKaruppuraj/Chatbot

## Features

- **Natural-language product search** using semantic similarity.
- **Product retrieval** powered by Sentence Transformers and FAISS.
- **Structured filters** for product keyword, brand/store, category, rating, and price.
- **Combined filtering**, such as ASUS laptops rated above 4 and below $1000.
- **Conversational follow-ups** that retain recent product context.
- **Gemini 2.5 Flash** response generation using retrieved product context.
- **FastAPI REST API** with chat, health-check, and clear-session endpoints.
- **React + Vite interface** for interactive conversations.
- **Automated tests** for filtering, memory, and API behavior.

## Architecture

SAGO has two workflows:

1. **Offline data preparation:** Hugging Face dataset → analysis → preprocessing → document preparation and chunking → embeddings → FAISS index.
2. **Online chat:** React UI → FastAPI → query analysis → semantic retrieval or structured filtering → context construction → Gemini → response → UI.

```mermaid
flowchart TD
    A[Hugging Face Dataset] --> B[Dataset Connection]
    B --> C[Dataset Analysis]
    C --> D[Preprocessing]
    D --> E[Document Preparation]
    E --> F[Embedding Generation]
    F --> G[FAISS Vector Index]

    H[User Query] --> I[React Frontend]
    I --> J[FastAPI]
    J --> K[Conversation Memory]
    K --> L[Conversational Query Analysis]
    L --> M[Semantic Retrieval]
    L --> N[Structured Filtering]
    G --> M
    D --> N
    M --> O[Context Builder]
    N --> O
    O --> P[Gemini 2.5 Flash]
    P --> Q[Chatbot Response]
    Q --> I
```

## Technology Stack

| Area | Technologies |
|---|---|
| Language | Python, JavaScript |
| Dataset | Hugging Face Datasets |
| Data processing | Pandas, NumPy, PyArrow |
| Embeddings | Sentence Transformers, all-MiniLM-L6-v2 |
| Vector search | FAISS |
| LLM | Google Gemini 2.5 Flash |
| Backend | FastAPI, Uvicorn |
| Frontend | React 19, Vite |
| Testing | Pytest, FastAPI TestClient |

## Dataset

SAGO uses the [athrvmrjkr/athrv-review-dataset](https://huggingface.co/datasets/athrvmrjkr/athrv-review-dataset) dataset from Hugging Face. The project reads the `engineered/analytics_products.parquet` file through streaming, so the full dataset does not need to be loaded into memory.

The data preparation run used a maximum sample of **250,000 records**.

| Dataset metric | Result |
|---|---:|
| Records selected for preprocessing | 250,000 |
| Valid processed products | 249,987 |
| Invalid records removed | 13 |
| Processed dataset columns | 15 |
| Prepared document chunks | 250,001 |
| Embedding dimension | 384 |

The processed product data includes fields such as `parent_asin`, `title`, `main_category`, `average_rating`, `rating_number`, `price`, `store`, `categories`, interaction statistics, and interaction dates.

## Data Preparation Pipeline

Run these stages from the **repository root** and in the order shown. These are the actual script paths in the repository.

### 1. Connect to Hugging Face

```bash
python backend/dataset_connection.py
```

Connects to the dataset with streaming enabled, displays its schema and columns, and inspects sample records.

### 2. Analyze the dataset

```bash
python backend/dataset_analysis.py
```

Streams a 10,000-record sample from `engineered/analytics_products.parquet` and reports dataset shape, data types, missing values, duplicates, numerical statistics, categories, brands, ratings, and prices.

### 3. Preprocess product records

```bash
python backend/preprocessing.py
```

Processes up to 250,000 records in batches, cleans text and categories, converts price and numeric fields, standardizes dates, removes records without a product ID or title, and removes duplicate product IDs.

**Output:** `data/processed_products.csv`

### 4. Prepare product documents and chunks

```bash
python backend/document_preparation.py
```

Converts each product row into readable text containing product attributes. Long documents are split into overlapping word-based chunks.

**Output:** `data/prepared_documents.jsonl`

### 5. Generate embeddings

```bash
python backend/embedding_generation.py
```

Uses `sentence-transformers/all-MiniLM-L6-v2` to encode prepared document text into normalized 384-dimensional vectors.

**Outputs:**
- `data/product_embeddings.npy`
- `data/embedding_metadata.jsonl`

### 6. Build the FAISS vector database

```bash
python backend/vector_database.py
```

Builds a FAISS inner-product index from the normalized embeddings and creates byte offsets for retrieving the corresponding metadata records.

**Outputs:**
- `data/product_index.faiss`
- `data/metadata_offsets.npy`

> **Important:** The data preparation pipeline is a one-time setup for a given dataset version. The chatbot reuses the generated index and metadata at startup. Do not rerun these stages every time you launch the application. The generated files are ignored by Git through the repository's `.gitignore`; generate them locally before running the chatbot if they are not otherwise available.

## Retrieval and Chat Flow

The backend is organized into focused components:

| Component | Responsibility |
|---|---|
| `QueryProcessor` | Converts a user query into an embedding. |
| `SemanticSearcher` | Searches the FAISS index for similar vectors. |
| `MetadataRetriever` | Retrieves product metadata for matching vector IDs. |
| `ContextBuilder` | Prepares retrieved product information for the LLM. |
| `ConversationalQueryRewriter` | Interprets the current query using conversation history. |
| `FilterExtractor` | Extracts product filters from natural language. |
| `StructuredRetriever` | Applies filters to the processed product dataset. |
| `ConversationMemory` | Stores recent turns and the latest non-empty product results. |

The chatbot selects a retrieval strategy based on the interpreted intent. Product-search requests use semantic retrieval; filter requests use structured filtering. Follow-up filters can be restricted to products returned earlier in the same conversation.

### Supported filter examples

| Filter | Example query |
|---|---|
| Keyword | `Find laptops` |
| Brand/store | `Find ASUS laptops` |
| Category | `Find laptops in Computers` |
| Minimum rating | `Find laptops rated above 4` |
| Maximum rating | `Find laptops rated below 3.5` |
| Maximum price | `Find headphones below $50` |
| Minimum price | `Find headphones above $50` |
| Price range | `Find laptops between $500 and $1000` |
| Combined | `Find ASUS laptops in Computers rated above 4 and below $1000` |

Rating comparisons support inclusive and exclusive conditions. Price and rating filters can be combined with keyword, brand, and category filters.

## Gemini Configuration

The LLM client uses **Gemini 2.5 Flash** through the Google Gen AI SDK. Create the environment file at:

```text
backend/.env
```

Add your key:

```env
API=YOUR_GEMINI_API_KEY
```

Replace the placeholder with your own API key. Do not commit this file or share the key. The repository's `.gitignore` excludes environment files.

## Installation

### Prerequisites

- Python 3.12
- Node.js and npm
- A Google Gemini API key
- Internet access for Hugging Face model/dataset downloads and Gemini requests

### 1. Clone the repository

```bash
git clone https://github.com/SakthipoojaKaruppuraj/Chatbot.git
cd Chatbot
```

### 2. Create and activate a virtual environment

macOS / Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### 3. Install Python dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Prepare the data artifacts

If the generated files are not already available locally, run the six data preparation commands in the [Data Preparation Pipeline](#data-preparation-pipeline) section in order.

### 5. Configure the Gemini API key

Create `backend/.env` and set `API=YOUR_GEMINI_API_KEY` as described above.

### 6. Install frontend dependencies

```bash
cd frontend
npm install
cd ..
```

## Run the Application

Start the backend and frontend in **two separate terminals**. Keep both processes running while using the chatbot.

### Terminal 1 – FastAPI backend

From the repository root, with the Python virtual environment activated:

```bash
uvicorn backend.api.main:app --reload
```

Backend base URL: http://localhost:8000

- API documentation: http://localhost:8000/docs
- Health check: http://localhost:8000/health

A successful health check returns:

```json
{
  "status": "healthy",
  "message": "Product Chatbot API is running."
}
```

### Terminal 2 – React frontend

```bash
cd frontend
npm run dev
```

Open the Vite URL printed in the terminal (normally http://localhost:5173).

## API Endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/` | API welcome information |
| GET | `/health` | Backend health check |
| POST | `/chat` | Send a chat message |
| POST | `/clear` | Clear conversation memory for a session |

### Example chat request

```json
{
  "message": "Find ASUS laptops rated above 4",
  "session_id": "demo-session"
}
```

### Example clear-memory request

```json
{
  "session_id": "demo-session"
}
```

The API validates that message and session ID values are non-empty. Each session has its own in-memory conversation history, with up to five recent turns.

## Testing

The repository contains four Pytest modules:

| Test file | Coverage | Tests |
|---|---|---:|
| `tests/test_filter_extractor.py` | Keyword, brand, category, rating and price extraction, combined and follow-up filters | 13 |
| `tests/test_structured_retriever.py` | Product filtering, comparisons, combinations, no matches, product-ID restriction and result limits | 14 |
| `tests/test_conversation_memory.py` | Conversation turns, history, product retention, turn limits and clearing memory | 11 |
| `tests/test_api.py` | Root/health/chat/clear endpoints, validation, error handling, session isolation and CORS | 12 |
| **Total** | | **50** |

Run the complete test suite from the repository root:

```bash
python -m pytest tests/ -v
```

**Latest verified project result: 50 tests passed.** API tests use a mocked chatbot for endpoint behavior; they do not make live Gemini calls.

## Project Demonstration Workflow

Use the following sequence for a project walkthrough. Run the backend and frontend first, then enter each query in the SAGO chat interface.

### Demo 1 – Basic product search

**Query**

```text
Find ASUS laptops
```

**Explain:** The user submits a natural-language request. The backend interprets the request, retrieves relevant product information, builds context, and asks Gemini to generate a readable response.

### Demo 2 – Rating filter

**Query**

```text
Find laptops rated above 4
```

**Explain:** The filter extractor identifies the product keyword and strict minimum-rating condition. The structured retriever returns products that satisfy the condition.

### Demo 3 – Price filter

**Query**

```text
Find headphones below $50
```

**Explain:** The system extracts the maximum-price condition and filters the processed product dataset.

### Demo 4 – Combined filters

**Query**

```text
Find ASUS laptops in Computers rated above 4 and below $1000
```

**Explain:** Multiple conditions are extracted and applied together: product keyword, brand/store, category, rating, and price.

### Demo 5 – Contextual follow-up filtering

Enter these messages in the **same conversation**:

```text
Find ASUS laptops
Show only those rated above 4
Show only those below $500
```

**Explain:** Conversation memory retains the earlier product results. The follow-up requests are interpreted in context, and subsequent filters are applied to the previously retrieved product set.

### Demo 6 – Clear conversation

Use the Clear History control in the interface.

**Explain:** The frontend calls the clear-memory API for the current session and clears the visible conversation after the API succeeds.

### Suggested presentation order

1. Introduce the product-discovery problem and SAGO's objective.
2. Show the React chatbot interface.
3. Demonstrate semantic product search.
4. Demonstrate rating and price filters.
5. Demonstrate multiple filters in a single query.
6. Demonstrate follow-up filtering and conversation memory.
7. Briefly explain the dataset-to-FAISS preparation pipeline.
8. Show the FastAPI Swagger page and health endpoint.
9. Finish with the automated test result: **50 passed**.

## Repository Structure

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
│   │   └── response_generator.py
│   ├── memory/
│   │   └── conversation_memory.py
│   ├── retrieval_systems/
│   │   ├── query_processor.py
│   │   ├── semantic_search.py
│   │   ├── metadata_retriever.py
│   │   ├── context_builder.py
│   │   ├── query_rewriter.py
│   │   ├── structured_retriever.py
│   │   └── filter_extractor.py
│   ├── dataset_connection.py
│   ├── dataset_analysis.py
│   ├── preprocessing.py
│   ├── document_preparation.py
│   ├── embedding_generation.py
│   ├── vector_database.py
│   └── main.py
├── data/                       # Local data and generated artifacts
├── frontend/
│   ├── src/
│   │   ├── components/
│   │   ├── services/
│   │   │   └── chatService.js
│   │   ├── App.jsx
│   │   ├── App.css
│   │   └── index.css
│   ├── package.json
│   └── vite.config.js
├── tests/
│   ├── test_filter_extractor.py
│   ├── test_structured_retriever.py
│   ├── test_conversation_memory.py
│   └── test_api.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Future Improvements

- Deploy the React frontend and FastAPI backend.
- Add product comparison and richer recommendation ranking.
- Add persistent conversation storage across server restarts.
- Improve retrieval evaluation and performance monitoring.
- Add product images and richer product cards.

## Acknowledgements

- [Hugging Face Datasets](https://huggingface.co/docs/datasets)
- [Sentence Transformers](https://www.sbert.net/)
- [FAISS](https://github.com/facebookresearch/faiss)
- [Google Gemini](https://ai.google.dev/)
- [FastAPI](https://fastapi.tiangolo.com/)
- [React](https://react.dev/)
- [Vite](https://vite.dev/)

---

**SAGO – Product Intelligence Chatbot**  
Built with Python, NLP, semantic retrieval, generative AI, and full-stack web technologies.
