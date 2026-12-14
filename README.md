# SAGO – Product Intelligence Chatbot

SAGO is an AI-powered product intelligence chatbot that helps users discover, filter, compare, and understand products through natural-language conversations. It combines semantic search, structured filtering, conversational memory, and Google Gemini to generate context-aware product responses.

**Repository:** https://github.com/SakthipoojaKaruppuraj/Chatbot

## Features

- Natural-language product search using semantic similarity.
- Product retrieval using Sentence Transformers and FAISS.
- Structured filters for product keyword, brand/store, category, rating, and price.
- Combined filters, such as ASUS laptops rated above 4 and below $500.
- Product comparisons using retrieved product data.
- Follow-up questions about previously retrieved products, including highest-rated, cheapest, and most-reviewed products.
- Conversation memory for up to five recent turns in the current server process.
- Gemini 2.5 Flash response generation using retrieved product context.
- Limited retry handling for Gemini API failures.
- Safe responses for empty comparisons, unmatched filters, and invalid/random queries.
- FastAPI REST API with chat, health-check, and clear-session endpoints.
- React + Vite interface with copy and clear-chat controls.

## Architecture

SAGO has two main workflows:

1. **Offline data preparation:** Hugging Face dataset → analysis → preprocessing → document preparation and chunking → embeddings → FAISS index.
2. **Online chat:** React UI → FastAPI → conversational query analysis → semantic retrieval or structured filtering → context construction → Gemini → response → UI.

```mermaid
flowchart TD
    A[Hugging Face Dataset] --> B[Dataset Connection]
    B --> C[Dataset Analysis]
    C --> D[Preprocessing]
    D --> E[Document Preparation and Chunking]
    E --> F[Embedding Generation]
    F --> G[FAISS Vector Index]

    H[User Query] --> I[React Frontend]
    I --> J[FastAPI]
    J --> K[Conversation Memory]
    K --> L[Conversational Query Analysis]
    L --> M[Semantic Retrieval]
    L --> N[Structured Filtering]
    L --> O[Follow-up and Comparison Handling]
    G --> M
    D --> N
    M --> P[Context Builder]
    N --> P
    O --> P
    P --> Q[Gemini 2.5 Flash]
    Q --> R[Chatbot Response]
    R --> I
```

## Technology Stack

| Area | Technologies |
|---|---|
| Languages | Python, JavaScript |
| Dataset | Hugging Face Datasets |
| Data processing | Pandas, NumPy, PyArrow |
| Embeddings | Sentence Transformers, `all-MiniLM-L6-v2` |
| Vector search | FAISS |
| LLM | Google Gemini 2.5 Flash |
| Backend | FastAPI, Uvicorn |
| Frontend | React, Vite |
| Testing | Pytest, FastAPI TestClient |

## Dataset

SAGO uses the [athrvmrjkr/athrv-review-dataset](https://huggingface.co/datasets/athrvmrjkr/athrv-review-dataset) dataset from Hugging Face. The project reads `engineered/analytics_products.parquet` through streaming, avoiding the need to load the complete dataset into memory.

The current local data-preparation run used a maximum sample of **250,000 records**.

| Dataset metric | Result |
|---|---:|
| Records selected for preprocessing | 250,000 |
| Valid processed products | 249,987 |
| Invalid records removed | 13 |
| Processed dataset columns | 15 |
| Prepared documents/chunks | 250,001 |
| Embedding dimension | 384 |
| FAISS indexed vectors | 250,001 |

The processed product data includes fields such as `parent_asin`, `title`, `main_category`, `average_rating`, `rating_number`, `price`, `store`, `categories`, interaction statistics, and interaction dates.

## Data Preparation Pipeline

Run these stages from the **repository root** and in the order shown.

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

> **Important:** Data preparation is a one-time setup for a given dataset version. The chatbot reuses the generated index and metadata at startup. Do not rerun these stages every time you launch the application. Generated data and model artifacts are local and may be excluded from Git by `.gitignore`; generate them locally if they are not available.

## Retrieval and Chat Flow

The backend is organized into focused components:

| Component | Responsibility |
|---|---|
| `QueryProcessor` | Converts a user query into an embedding. |
| `SemanticSearcher` | Searches the FAISS index for similar vectors. |
| `MetadataRetriever` | Retrieves product metadata for matching vector IDs. |
| `ContextBuilder` | Prepares retrieved product information for the LLM. |
| `ConversationalQueryRewriter` | Interprets the current query using conversation history. |
| `StructuredRetriever` | Applies structured filters to the processed product dataset. |
| `ConversationMemory` | Stores recent turns and product results in memory. |
| `ProductComparisonEngine` | Calculates objective comparison metrics from product data. |

The chatbot selects a retrieval strategy based on the interpreted intent:

- Product-search requests use semantic retrieval.
- Filter requests use structured filtering.
- Follow-up requests can reuse products from the current conversation.
- Comparison requests use the previously retrieved products when available.
- A comparison without available products returns a prompt to search first rather than retrieving unrelated products.

Conversation memory is process-local and is not persistent across backend restarts.

### Supported query examples

| Capability | Example query |
|---|---|
| Keyword search | `Find laptops` |
| Brand/store | `Find ASUS laptops` |
| Category | `Find laptops in Computers` |
| Minimum rating | `Find laptops rated above 4` |
| Maximum rating | `Find laptops rated below 3.5` |
| Maximum price | `Find headphones below $50` |
| Minimum price | `Find headphones above $50` |
| Price range | `Find laptops between $200 and $500` |
| Combined filters | `Find ASUS laptops rated above 4 and below $500` |
| Product comparison | `Compare these products` |
| Highest-rated follow-up | `Which one has the highest rating?` |
| Cheapest follow-up | `Which one is the cheapest?` |
| Most-reviewed follow-up | `Which one has the most reviews?` |

Rating comparisons support inclusive and exclusive conditions. Price and rating filters can be combined with keyword, brand, and category filters.

## Gemini Configuration

The LLM client uses **Gemini 2.5 Flash** through the Google Gen AI SDK.

Create the environment file at:

```text
backend/.env
```

Add your API key:

```env
API=YOUR_GEMINI_API_KEY
```

Replace the placeholder with your own key. Do not commit this file or share the key. Ensure environment files are excluded by `.gitignore`.

The LLM client includes a limited retry mechanism for API failures. If Gemini remains unavailable after the configured attempts, the application returns a fallback response.

## Installation

### Prerequisites

- Python 3.12
- Node.js and npm
- A Google Gemini API key
- Internet access for Hugging Face dataset/model downloads and Gemini requests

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

### 3. Install Python dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Prepare the data artifacts

If the generated files are not already available locally, run the six commands in the [Data Preparation Pipeline](#data-preparation-pipeline) section in order.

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

Backend base URL: http://127.0.0.1:8000

- API documentation: http://127.0.0.1:8000/docs
- Health check: http://127.0.0.1:8000/health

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

Each session has its own in-memory conversation history, with up to five recent turns. Conversation history is cleared when the session is cleared or the backend process restarts.

## Testing and Verification

The project includes Pytest modules for filter extraction, structured retrieval, conversation memory, and API behavior.

Run the automated test suite from the repository root:

```bash
python -m pytest tests/ -v
```

The test suite previously passed **50 tests** before the latest query-rewriter and comparison-flow fixes. Rerun the command above to reconfirm the automated suite against the current code.

### Latest manual verification

The following end-to-end checks were completed through the running frontend and backend:

- Product search for Bluetooth headphones and ASUS laptops.
- Product comparison using the retrieved product set.
- Follow-up questions for highest rating, lowest price, and most ratings.
- Price, rating, brand, and combined filters.
- No-results handling for an unavailable brand and an impossible price filter.
- Empty comparison handling after clearing the conversation.
- Invalid/random query handling.
- Frontend copy and clear-chat controls.
- Backend health endpoint.

The health endpoint returned:

```json
{
  "status": "healthy",
  "message": "Product Chatbot API is running."
}
```

**Testing scope:** The application has been tested locally. Public deployment, mobile responsiveness, and a dedicated forced-failure test of Gemini's retry behavior have not been verified.

## Project Demonstration Workflow

Run the backend and frontend first, then enter the following queries in the SAGO chat interface.

### Demo 1 – Product search

```text
Show me ASUS laptops.
```

**Explain:** The user submits a natural-language request. The backend interprets it, retrieves relevant product information, builds context, and uses Gemini to generate a readable response.

### Demo 2 – Rating and price filters

```text
Show me laptops under $500.
Show me products with rating above 4.5.
```

**Explain:** The query analyzer extracts the requested conditions and the structured retriever filters the processed product dataset.

### Demo 3 – Combined filters

```text
Show me the cheapest ASUS laptop under $300 with a rating above 4.
```

**Explain:** Multiple constraints are applied together to narrow down the matching products.

### Demo 4 – Product comparison

```text
Show me ASUS laptops.
Compare these products.
```

**Explain:** The chatbot compares the retrieved products using available ratings, rating counts, and prices.

### Demo 5 – Conversational follow-ups

Continue in the same conversation:

```text
Which one has the highest rating?
Which one is the cheapest?
Which one has the most reviews?
```

**Explain:** Conversation memory lets the chatbot interpret follow-up questions in relation to the previously retrieved products.

### Demo 6 – Empty comparison and invalid query handling

Clear the conversation, then enter:

```text
Compare these products.
```

The chatbot should ask the user to search for products first. Then try a random string such as:

```text
asdfghjkl
```

**Explain:** The chatbot handles these edge cases without presenting an unrelated product comparison.

### Demo 7 – Clear conversation and API health

Use the Clear Chat control, then open the health endpoint:

http://127.0.0.1:8000/health

**Explain:** The frontend can clear the current conversation, and the API health endpoint confirms that the backend is running.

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
│   │   ├── response_generator.py
│   │   └── comparison_engine.py
│   ├── memory/
│   │   └── conversation_memory.py
│   ├── retrieval_systems/
│   │   ├── query_processor.py
│   │   ├── semantic_search.py
│   │   ├── metadata_retriever.py
│   │   ├── context_builder.py
│   │   ├── query_rewriter.py
│   │   └── structured_retriever.py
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
- Add persistent conversation storage across server restarts.
- Evaluate retrieval quality with metrics such as Precision@K, Recall@K, and MRR.
- Improve retrieval performance and monitoring.
- Add product images and richer product cards.
- Expand automated tests for live LLM failure and recovery scenarios.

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
