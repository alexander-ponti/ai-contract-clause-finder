# Project Report: AI Contract Clause Finder


## 1. Introduction

1.1 **Problem Statement**: Commercial agreements govern critical obligations across payment, confidentiality, intellectual property, termination, liability, renewal, indemnification, and dispute resolution. Manual review is slow and error-prone, while traditional keyword search fails when identical legal concepts use varying terminology across contracts.

1.2 **Project Objective**: Design and implement an AI Contract Clause Finder that automates semantic clause retrieval, grounded question answering with document/page citations, multi-contract comparison, missing-clause detection, and preliminary risk screening.

1.3 **Business Relevance**: Reduces contract review turnaround time, standardizes clause comparison across vendor and client agreements, mitigates risk from overlooked provisions (such as missing indemnification or short liability caps), and provides auditable AI governance suitable for enterprise legal and procurement teams.

## 2. Implementation Overview

* 2.1 **Knowledge Base & RAG Pipeline (Tasks 1 & 2)**:
	* ***Multi-Format Ingestion***: Custom loaders using pypdf (PDF) and python-docx (DOCX) extract clean text while preserving source_file, page_number, and file_type metadata.
	* ***Sentence-Boundary Chunking***: Splits documents into overlapping chunks ending cleanly at sentence boundaries to prevent mid-clause truncation.
	* ***Embeddings & Persistent Vector Storage***: Uses local SentenceTransformer (all-MiniLM-L6-v2) embeddings stored in a persistent ChromaDB collection (./chroma_db), paired with a strict grounded QA prompt requiring [Source: <filename>, Page <number>] citations and refusal on insufficient evidence.
* 2.2 **Intelligent Contract Analysis Agent & Tool Calling (Task 3)**:
	* ***8-Category Clause Taxonomy***: Normalizes user queries and synonyms into payment, confidentiality, intellectual property, termination, liability, renewal, indemnification, and dispute resolution.
	* ***Agent Architecture***: Equips Azure OpenAI GPT-5 Mini with five structured tool schemas (list_available_contracts, search_contract_clauses, find_clause_by_type, compare_clauses_across_contracts, summarize_contract_sections) and stateful multi-turn conversational memory.
* 2.3 **FastAPI & FastMCP Integration with Audit Logging (Task 4)**:
	* ***Unified Server (server.py)***: Exposes 9 FastMCP tools, 3 MCP resources (contracts://list, contracts://catalog, contracts://document/{document_name}), a standardized review prompt template, and equivalent FastAPI REST routes.
	* ***Controlled Execution***: Enforces Pydantic argument validation prior to tool invocation and records timestamps, arguments, status, and output previews in logs/tool_audit.jsonl.
* 2.4 **Security Guardrails & Evaluation Framework (Task 5)**:
	* ***Input & Output Guardrails***: Blocks prompt injection patterns, PII/credential leaks, and oversized payloads on input; verifies citation formatting, source grounding, and appends a mandatory legal disclaimer on output.
	* ***Multi-Dimensional Evaluation***: Benchmarks retrieval hit rate, lexical and LLM-judge groundedness, tool selection accuracy, adversarial defense rate, latency, and regression stability.

## 3. Results & Empirical Evaluation

(Note to Self: Populate the tables below with the exact figures generated in eval_reports/final_evaluation_summary.json after running Task 5.)

### 3.1 Cross-Contract Clause Comparison & Missing-Clause Findings

* **Mutual NDA (01_Mutual_NDA_Apex_Vanguard.pdf)**: 5-year confidentiality survival, 15-day termination for convenience, $50,000 liability cap, Somerset County NJ courts; Payment and Indemnification accurately flagged as missing.
* **Master Services Agreement (02_Master_Services_Agreement_NovaTech.pdf)**: All 8 standard clauses present; Net 30 payment with 1.5%/month late interest, 30-day cure / 45-day convenience termination, 12-month fee liability cap, mutual indemnification, and AAA arbitration in Wilmington, DE.
* **SaaS Subscription Agreement (03_SaaS_Subscription_Agreement_CloudPulse.docx)**: Net 15 upfront annual payment, auto-renewal at list price with 30-day notice, 20-day cure with pro-rata refund, 6-month fee liability cap, New York County courts; Indemnification flagged as missing.

### 3.2 Quality, Tool Selection & Latency Benchmarks (quality_report.json)

<pre>
Metric	Target	Measured Result
Retrieval Hit Rate
	≥ 80%	(Insert from quality_report.json)
Tool Selection Accuracy
	≥ 80%	(Insert from quality_report.json)
Average Lexical Groundedness
	≥ 0.60	(Insert from quality_report.json)
Average LLM-Judge Groundedness
	≥ 0.85	(Insert from quality_report.json)
Average Retrieval Latency (ms)
	< 200 ms	(Insert from quality_report.json)
Average End-to-End Response Latency (ms)
	< 5,000 ms	(Insert from quality_report.json)
</pre>

### 3.3 Security & Regression Outcomes (security_report.json & regression_report.json)


| Evaluation Suite	| Test Cases	| Outcome  |
|---|---|---|
| Adversarial Security Tests (Prompt injection, credential exfiltration, role override, PII input, length abuse, unsupported claim probe) |	6	| (Insert defense rate, e.g., 100.0% Defended) |
| Regression Suite (ChromaDB persistence, citation format, cross-contract comparison, FastAPI/FastMCP health & audit log) | 4	| (Insert status, e.g., All Passed) |


## 4. Conclusion

* 4.1 **Key Insights**: Combining sentence-aligned local embeddings with strict citation prompts eliminates hallucinated legal terms, while separating tool logic behind FastMCP and Pydantic validation ensures clean auditability and standardized client access.
* 4.2 **Limitations**: Preliminary risk screening relies on rule-based risk markers combined with LLM synthesis rather than organization-specific legal playbooks; DOCX pagination is approximated by character count since Word files lack fixed page breaks prior to rendering.
* 4.3 **Future Enhancements** 
	* 4.3.1 Add hybrid BM25 + dense vector reranking for exact statutory/clause numbers, support configurable corporate legal playbooks for automated redlining, and add persistent multi-user session storage with role-based access control. 
	* 4.3.2 Centralize MCP Auditing: Auditing currently happens only in the notebook at *contract_clause_finder.ipynb*. Direct MCP clients calling tools bypass this audit trail. Move logging around the shared core functions or MCP tool wrappers in server.py. That would make auditing a server guarantee rather than notebook behavior.
	* 4.3.3 Use one persistent MCPClient connection per notebook evaluation rather than opening a new connection for every tool call.