#!/usr/bin/env python

import os
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Any
from dotenv import load_dotenv
import chromadb
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from sentence_transformers import SentenceTransformer
from fastmcp import FastMCP
from chromadb.api.types import Where

# ==============================================================================
# Server Configuration & Clause Catalog
# ==============================================================================
CONFIG = {
    "chroma_db_path": f"{str(Path(__file__).resolve().parent)}/chroma_db",
    "collection_name": "contract_clauses",
    "embedding_model": "all-MiniLM-L6-v2",
    "audit_log_path": f"{str(Path(__file__).resolve().parent)}/logs/tool_audit.jsonl",
    "max_top_k": 10,
    "min_similarity": 0.25,
}

Path("logs").mkdir(exist_ok=True)

CLAUSE_CATALOG: Dict[str, Dict[str, Any]] = {
    "payment": {
        "description": "Billing schedules, payment terms (Net 15/30), late fees, taxes, and expenses.",
        "keywords": ["payment", "fee", "fees", "invoice", "invoicing", "billing", "net 30", "net 15", "interest", "taxes"],
        "risk_markers": ["non-refundable", "1.5% per month", "upfront", "sole responsibility"]
    },
    "confidentiality": {
        "description": "Non-disclosure obligations, survival periods, and data security safeguards.",
        "keywords": ["confidentiality", "confidential", "non-disclosure", "nda", "proprietary", "trade secret", "data security"],
        "risk_markers": ["perpetual", "anonymized telemetry", "indefinite"]
    },
    "intellectual property": {
        "description": "Ownership of deliverables, background IP, and software license grants.",
        "keywords": ["intellectual property", "ip", "patent", "copyright", "trademark", "license", "deliverables", "background ip"],
        "risk_markers": ["royalty-free", "perpetual", "non-transferable"]
    },
    "termination": {
        "description": "Termination for cause or convenience, cure periods, refunds, and data export windows.",
        "keywords": ["termination", "terminate", "cancel", "cancellation", "cure", "breach", "convenience"],
        "risk_markers": ["immediately", "non-cancelable", "permanent deletion"]
    },
    "liability": {
        "description": "Limitation of liability caps, exclusions of consequential damages, and carve-outs.",
        "keywords": ["liability", "limitation of liability", "consequential damages", "indirect damages", "cap", "aggregate liability"],
        "risk_markers": ["six (6) months", "50,000", "unlimited", "carve-out"]
    },
    "renewal": {
        "description": "Initial contract term, auto-renewal triggers, non-renewal notice windows, and price caps.",
        "keywords": ["renewal", "auto-renewal", "automatic renew", "term", "expiration", "non-renewal"],
        "risk_markers": ["then-current list price", "automatically renew", "sixty (60) days"]
    },
    "indemnification": {
        "description": "Third-party claim defense, hold harmless obligations, and IP infringement coverage.",
        "keywords": ["indemnification", "indemnify", "hold harmless", "defend", "third-party claims"],
        "risk_markers": ["gross negligence", "willful misconduct", "sole discretion"]
    },
    "dispute resolution": {
        "description": "Governing law, venue, exclusive court jurisdiction, escalation, and arbitration.",
        "keywords": ["dispute resolution", "arbitration", "governing law", "jurisdiction", "venue", "court", "litigation"],
        "risk_markers": ["binding arbitration", "exclusive jurisdiction", "waive jury"]
    }
}

# Initialize shared embedding model and persistent ChromaDB collection
embedder = SentenceTransformer(CONFIG["embedding_model"])
chroma_client = chromadb.PersistentClient(path=CONFIG["chroma_db_path"])
collection = chroma_client.get_or_create_collection(
        name=CONFIG["collection_name"],
        metadata={"hnsw:space": "cosine"}
    )

# ==============================================================================
# Core Contract Analysis Logic (Shared by FastMCP & FastAPI)
# ==============================================================================
def _normalize_clause(raw: str) -> str:
    cleaned = " ".join(
        raw.strip().lower().replace("_", " ").replace("-", " ").split()
    )
    if cleaned in CLAUSE_CATALOG:
        return cleaned

    for canonical, info in CLAUSE_CATALOG.items():
        keywords = (
            " ".join(keyword.replace("_", " ").replace("-", " ").split())
            for keyword in info["keywords"]
        )
        if any(keyword in cleaned or cleaned in keyword for keyword in keywords):
            return canonical

    raise ValueError(
        f"Unknown clause type '{raw}'. Valid types: {list(CLAUSE_CATALOG.keys())}"
    )

def _semantic_search(query: str, top_k: int = 4, source_filter: Optional[str] = None) -> List[Dict[str, Any]]:
    k = max(1, min(top_k, CONFIG["max_top_k"]))
    q_emb = embedder.encode([query], convert_to_numpy=True).tolist()
    where: Where | None = None
    if source_filter:
        where = {"source_file": source_filter}
    
    where = {"source_file": source_filter} if source_filter else None
    res = collection.query(
        query_embeddings=q_emb,
        n_results=k,
        where=where,
        include=["documents", "metadatas", "distances"]
    )
    matches = []
    for doc, meta, dist in zip(res["documents"][0] if res["documents"] else [], 
                               res["metadatas"][0] if res["metadatas"] else [], 
                               res["distances"][0] if res["distances"] else []):
        sim = round(1 - dist, 4)
        matches.append({
            "text": doc,
            "source_file": meta["source_file"],
            "page_number": meta["page_number"],
            "file_type": meta["file_type"],
            "similarity": sim
        })
    return matches

def core_server_status() -> Dict[str, Any]:
    return {
        "status": "healthy",
        "collection": CONFIG["collection_name"],
        "indexed_chunks": collection.count(),
        "embedding_model": CONFIG["embedding_model"],
        "timestamp": datetime.now(timezone.utc).isoformat()
    }

def core_list_contracts() -> Dict[str, Any]:
    metas = collection.get(include=["metadatas"])["metadatas"]
    file_names: set[str] = set()

    if metas:
        for metadata in metas:
            if metadata is None:
                raise ValueError("Chroma returned a record without metadata")

            source_file = metadata.get("source_file")
            if not isinstance(source_file, str):
                raise ValueError("Chroma metadata is missing a string 'source_file'")

            file_names.add(source_file)

    files = sorted(file_names)
    return {"total_contracts": len(files), "contracts": files}

def core_classify_clause(clause_text: str) -> Dict[str, Any]:
    lowered = clause_text.lower()
    scores: Dict[str, int] = {}
    for canonical, info in CLAUSE_CATALOG.items():
        hits = sum(1 for kw in info["keywords"] if kw in lowered)
        if hits > 0:
            scores[canonical] = hits
    if not scores:
        # Fallback to semantic similarity against catalog descriptions
        best_cat = max(
            CLAUSE_CATALOG.keys(),
            key=lambda c: float(
                embedder.encode([clause_text])[0] @ embedder.encode([CLAUSE_CATALOG[c]["description"]])[0]
            )
        )
        return {"predicted_clause_type": best_cat, "confidence": "semantic_fallback", "keyword_hits": 0}
    top_cat = max(scores, key=lambda category: scores[category])
    return {"predicted_clause_type": top_cat, "confidence": "keyword_match", "keyword_hits": scores[top_cat]}

def core_lookup_clause(clause_type: str, document_name: Optional[str] = None) -> Dict[str, Any]:
    canonical = _normalize_clause(clause_type)
    q = f"{canonical}: {', '.join(CLAUSE_CATALOG[canonical]['keywords'][:5])}"
    matches = [m for m in _semantic_search(q, top_k=5, source_filter=document_name) if m["similarity"] >= CONFIG["min_similarity"]]
    return {"clause_type": canonical, "document_filter": document_name, "matches": matches}

def core_compare_clause(clause_type: str) -> Dict[str, Any]:
    canonical = _normalize_clause(clause_type)
    contracts = core_list_contracts()["contracts"]
    q = f"{canonical} terms obligations: {', '.join(CLAUSE_CATALOG[canonical]['keywords'][:5])}"
    comparison = {}
    for doc in contracts:
        matches = [m for m in _semantic_search(q, top_k=2, source_filter=doc) if m["similarity"] >= CONFIG["min_similarity"]]
        comparison[doc] = matches if matches else "Missing / Not Found"
    return {"clause_type": canonical, "comparison": comparison}

def core_detect_missing_clauses(document_name: Optional[str] = None) -> Dict[str, Any]:
    contracts = [document_name] if document_name else core_list_contracts()["contracts"]
    report = {}
    for doc in contracts:
        missing = []
        present = []
        for canonical, info in CLAUSE_CATALOG.items():
            q = f"{canonical}: {', '.join(info['keywords'][:4])}"
            matches = [m for m in _semantic_search(q, top_k=1, source_filter=doc) if m["similarity"] >= 0.32]
            if matches:
                present.append(canonical)
            else:
                missing.append(canonical)
        report[doc] = {"present_clauses": present, "potentially_missing_clauses": missing}
    return {"missing_clause_analysis": report}

def core_risk_screening(document_name: Optional[str] = None) -> Dict[str, Any]:
    contracts = [document_name] if document_name else core_list_contracts()["contracts"]
    findings = {}
    for doc in contracts:
        doc_data = collection.get(where={"source_file": doc}, include=["documents", "metadatas"])
        doc_risks = []

        for text, meta in zip(doc_data["documents"] if doc_data["documents"] else [], 
                              doc_data["metadatas"] if doc_data["metadatas"] else []):
            lowered = text.lower()
            for canonical, info in CLAUSE_CATALOG.items():
                matched_markers = [rm for rm in info["risk_markers"] if rm in lowered]
                if matched_markers:
                    doc_risks.append({
                        "clause_type": canonical,
                        "page_number": meta["page_number"],
                        "risk_indicators": matched_markers,
                        "excerpt": text[:200] + "..."
                    })
        findings[doc] = doc_risks
    return {"preliminary_risk_screening": findings}

def core_prepare_summary(document_name: str) -> Dict[str, Any]:
    doc_data = collection.get(
        where={"source_file": document_name},
        include=["documents", "metadatas"],
    )
    if not doc_data["ids"]:
        raise ValueError(f"Document '{document_name}' not found.")

    metadata_rows = doc_data["metadatas"] or []
    document_rows = doc_data["documents"] or []

    ordered: list[tuple[int, int, str]] = []
    for metadata, text in zip(metadata_rows, document_rows, strict=True):
        if metadata is None:
            raise ValueError("Chroma returned a record without metadata")

        page_number = metadata.get("page_number")
        chunk_index = metadata.get("chunk_index")
        if not isinstance(page_number, int) or not isinstance(chunk_index, int):
            raise ValueError(
                "Chroma metadata must contain integer page_number and chunk_index values"
            )
        if not isinstance(text, str):
            raise ValueError("Chroma returned a record without document text")

        ordered.append((page_number, chunk_index, text))

    if not ordered:
        raise ValueError(f"Document '{document_name}' has no indexed sections.")

    ordered.sort(key=lambda row: (row[0], row[1]))
    page_count = max(page for page, _, _ in ordered)

    return {
        "document_name": document_name,
        "page_count": page_count,
        "sections": [
            {"page": page, "text": text}
            for page, _, text in ordered
        ],
    }


# ==============================================================================
#  FastMCP Server (Tools, Resources, and Prompts)
# ==============================================================================
 
mcp = FastMCP("ContractClauseFinderMCP")

@mcp.tool()
def mcp_server_status() -> str:
    """Check MCP server health and ChromaDB index status."""
    return json.dumps(core_server_status(), indent=2)


@mcp.tool()
def mcp_list_contracts() -> str:
    """List all indexed contract documents."""
    return json.dumps(core_list_contracts(), indent=2)


@mcp.tool()
def mcp_search_contracts(query: str, top_k: int = 4) -> str:
    """Search contract clauses semantically for a free-text query."""
    return json.dumps({"query": query, "results": _semantic_search(query, top_k=top_k)}, indent=2)


@mcp.tool()
def mcp_classify_clause(clause_text: str) -> str:
    """Classify a raw contract clause snippet into one of the 8 standard categories."""
    return json.dumps(core_classify_clause(clause_text), indent=2)


@mcp.tool()
def mcp_lookup_clause(clause_type: str, document_name: Optional[str] = None) -> str:
    """Look up clauses by canonical type across all contracts or within a specific document."""
    return json.dumps(core_lookup_clause(clause_type, document_name), indent=2)


@mcp.tool()
def mcp_compare_clauses(clause_type: str) -> str:
    """Compare a specific clause type across all uploaded contracts."""
    return json.dumps(core_compare_clause(clause_type), indent=2)


@mcp.tool()
def mcp_detect_missing_clauses(document_name: Optional[str] = None) -> str:
    """Detect potentially missing standard clauses across one or all contracts."""
    return json.dumps(core_detect_missing_clauses(document_name), indent=2)


@mcp.tool()
def mcp_risk_screening(document_name: Optional[str] = None) -> str:
    """Screen contracts for preliminary commercial and legal risk indicators."""
    return json.dumps(core_risk_screening(document_name), indent=2)


@mcp.tool()
def mcp_prepare_summary(document_name: str) -> str:
    """Retrieve ordered contract text and metadata to prepare a structured summary."""
    return json.dumps(core_prepare_summary(document_name), indent=2)


# --- MCP Resources ---

@mcp.resource("contracts://list")
def resource_contract_list() -> str:
    """Provides the list of available contract documents."""
    return json.dumps(core_list_contracts(), indent=2)


@mcp.resource("contracts://catalog")
def resource_clause_catalog() -> str:
    """Provides the standard 8-category contractual clause catalog."""
    return json.dumps(CLAUSE_CATALOG, indent=2)


@mcp.resource("contracts://document/{document_name}")
def resource_individual_document(document_name: str) -> str:
    """Provides the full extracted text of an individual contract document."""
    return json.dumps(core_prepare_summary(document_name), indent=2)


# --- MCP Prompts ---

@mcp.prompt()
def contract_review_prompt(document_name: str) -> str:
    """Standardized prompt template for comprehensive contract review."""
    return (
        f"Perform a comprehensive review of '{document_name}'. Use the MCP tools to:\n"
        f"1. Summarize key commercial terms with [Source: {document_name}, Page X] citations.\n"
        f"2. Identify any missing standard clauses.\n"
        f"3. Highlight preliminary risk indicators."
    )


# =============================================================================
# FastAPI Application & REST Endpoints
# =============================================================================

mcp_app = mcp.http_app(path="/")
app = FastAPI(
    title="AI Contract Clause Finder API & MCP Server",
    version="1.0.0",
    lifespan=mcp_app.lifespan
)


class SearchRequest(BaseModel):
    query: str = Field(min_length=2, max_length=500)
    top_k: int = Field(default=4, ge=1, le=10)


class ClassifyRequest(BaseModel):
    clause_text: str = Field(min_length=5, max_length=3000)


@app.get("/health")
def api_health():
    return core_server_status()


@app.get("/contracts")
def api_contracts():
    return core_list_contracts()


@app.post("/search")
def api_search(req: SearchRequest):
    return {"query": req.query, "results": _semantic_search(req.query, top_k=req.top_k)}


@app.post("/classify")
def api_classify(req: ClassifyRequest):
    return core_classify_clause(req.clause_text)


@app.get("/clause/{clause_type}")
def api_lookup_clause(clause_type: str, document_name: Optional[str] = None):
    try:
        return core_lookup_clause(clause_type, document_name)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/compare/{clause_type}")
def api_compare_clause(clause_type: str):
    try:
        return core_compare_clause(clause_type)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/missing-clauses")
def api_missing_clauses(document_name: Optional[str] = None):
    return core_detect_missing_clauses(document_name)


@app.get("/risk")
def api_risk_screening(document_name: Optional[str] = None):
    return core_risk_screening(document_name)


@app.get("/summary/{document_name}")
def api_summary(document_name: str):
    try:
        return core_prepare_summary(document_name)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))


# Mount FastMCP server at /mcp
app.mount("/mcp", mcp_app)

if __name__ == "__main__":
    load_dotenv()
    HOST = os.getenv("HOST", "127.0.0.1")
    PORT = int(os.getenv("PORT", 8001))
    uvicorn.run("server:app", host=HOST, port=PORT, reload=False)