 # AI Contract Clause Finder (RAG, Tool Calling & Model Context Protocol)

An enterprise-grade AI Contract Clause Finder built with Azure OpenAI GPT-5 Mini, Sentence Transformers, ChromaDB, FastAPI, and FastMCP (Model Context Protocol). The system ingests multi-format commercial agreements (PDF and DOCX), indexes clause-level chunks with source and page metadata, answers questions with strict inline citations, compares provisions across agreements, detects missing standard clauses, flags preliminary commercial risks, and enforces input/output security guardrails.

## Key Capabilities

* Semantic RAG Knowledge Base: Parses PDF (pypdf) and DOCX (python-docx) agreements into sentence-boundary overlapping chunks, generates local dense embeddings (all-MiniLM-L6-v2), and persists vectors and metadata in ChromaDB.
* Grounded Question Answering: Enforces strict [Source: <filename>, Page <number>] citations and declines to answer when contract evidence is absent.
* Intelligent Contract Analysis Agent: Normalizes queries across 8 canonical clause categories (payment, confidentiality, intellectual property, termination, liability, renewal, indemnification, dispute resolution), supports multi-turn conversational memory, summarizes contracts, and compares terms side-by-side across agreements.
* FastAPI & FastMCP Integration: Exposes contract tools, resources, and prompt templates over Model Context Protocol (/mcp) alongside REST endpoints (/health, /contracts, /search, /clause/{type}, /compare/{type}, /missing-clauses, /risk, /summary/{document_name}).
* Controlled Execution & Security Guardrails: Validates tool arguments via Pydantic schemas, logs every tool invocation to logs/tool_audit.jsonl, blocks prompt injections and PII inputs, verifies output citations, and benchmarks retrieval, groundedness, tool accuracy, security, regression, and latency.

## Repository Structure
<pre>
ai-contract-clause-finder/
├── contracts/                      # Sample agreements (PDF & DOCX)
│   ├── 01_Mutual_NDA_Apex_Vanguard.pdf
│   ├── 02_Master_Services_Agreement_NovaTech.pdf
│   └── 03_SaaS_Subscription_Agreement_CloudPulse.docx
├── chroma_db/                      # Persistent ChromaDB vector store
├── docs/
│   └── Project_Report.md           # Project documentation
├── eval_reports/                   # Generated Task 5 evaluation outputs
│   ├── security_report.json
│   ├── quality_report.json
│   ├── regression_report.json
│   └── final_evaluation_summary.json
├── logs/
│   └── tool_audit.jsonl            # Controlled MCP tool execution audit trail
├── resources/						# Configuration files
├── screenshots/                    # Required verification screenshots
├── contract_clause_finder.ipynb    # Sequential workflow notebook (Tasks 1–5)
├── server.py                       # Standalone FastAPI + FastMCP server module
├── requirements.txt                # Project Python dependencies
├── .env.example                    # Environment variable template
└── README.md
</pre>

## Setup & Installation

1. Prerequisites
* Python 3.10+
* Visual Studio Code with the Jupyter extension
* An active Google Gemini/Azure OpenAI GPT-5 Mini deployment (endpoint, API key, API version, and deployment name)

2. Clone Repository & Create Virtual Environment


### bash
<pre>
git clone <your-public-repo-url>
cd ai-contract-clause-finder
python -m venv venv
</pre>
### Windows:
<pre>
venv\Scripts\activate
</pre>
### macOS / Linux:
<pre>
source venv/bin/activate
</pre>

3. Install Dependencies

<pre>
#requirements.txt file
jupyter
ipykernel
openai
chromadb
sentence-transformers
pypdf
python-docx
numpy
fastapi
fastmcp
uvicorn
pydantic
pandas
requests
python-dotenv
</pre>

### Model Configuration
.env file (Do not commit to Git). Create a .env file in the project root directory (ensure .env is listed in .gitignore and never exposed in commits or screenshots). This file is read primarily by the strategy class llm_strategy:

#### Azure Provider .env Example
<pre>
# Modify accordingly
AZURE_OPENAI_ENDPOINT="https://azure.com" 
AZURE_OPENAI_API_KEY="your-azure-api-key"
AZURE_OPENAI_API_VERSION="2024-10-21"
AZURE_OPENAI_DEPLOYMENT_NAME="gpt-5-mini"
SERVER_HOST=127.0.0.1
SERVER_PORT=8081
</pre>

#### Google Provider .env Example
<pre>
LLM_PROVIDER=google
GOOGLE_DEPLOYMENT_NAME=gemini-3.5-flash-lite
GOOGLE_API_KEY=your_api_key
SERVER_HOST=127.0.0.1
SERVER_PORT=8081
</pre>


### bash
<pre>
pip install --upgrade pip
pip install -r requirements.txt
</pre>


## Running the Notebook & Server


Option A: End-to-End Execution via Jupyter Notebook (Recommended)

1. Open contract_clause_finder.ipynb in Visual Studio Code and select the venv Python kernel.
2. Run all cells sequentially from Task 1 through Task 5:
	* Task 1: Verifies Azure OpenAI GPT-5 Mini connectivity and inspects contracts/.
	* Task 2: Extracts, chunks, embeds, and indexes contracts into ./chroma_db, then validates grounded QA.
	* Task 3: Initializes ContractAnalysisAgent and runs single-clause, memory follow-up, summary, and cross-contract comparison tests.
	* Task 4: Launches server.py on http://127.0.0.1:8001, inspects FastMCP tools/resources/prompts via an MCP client, and executes missing-clause, risk, summary, and comparison workflows with Pydantic validation and audit logging.
	* Task 5: Executes input/output guardrails, adversarial security tests, retrieval/groundedness/tool benchmarks, and regression checks, saving reports to eval_reports/.

Option B: Standalone Server Execution

To run the FastAPI and FastMCP server independently in a terminal:
bash
uvicorn server:app --host 127.0.0.1 --port 8000
Use code with caution.
* REST API interactive docs: http://127.0.0.1:8001/docs
* FastMCP endpoint: http://127.0.0.1:8001/mcp/
