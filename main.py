#Basic imports-
import re
import os
import pandas as pd
import time
from pathlib import Path
from typing import Literal
from pydantic import BaseModel, Field
from dotenv import load_dotenv

# Agno Imports-
from agno.agent import Agent
from agno.models.groq import Groq
from agno.knowledge.knowledge import Knowledge
from agno.vectordb.search import SearchType
from agno.vectordb.lancedb import LanceDb, SearchType
from agno.team.team import Team
from agno.knowledge.embedder.ollama import OllamaEmbedder
from agno.knowledge.chunking.markdown import MarkdownChunking
from agno.knowledge.reader.markdown_reader import MarkdownReader


load_dotenv()
api_key=os.getenv("GROQ_API_KEY")


#The output schema-

class TicketResponse(BaseModel):
    status: Literal["replied", "escalated"] = Field(
        ..., description="Whether the agent answered or escalated."
    )
    request_type: Literal["product_issue", "feature_request", "bug", "invalid"] = Field(
        ..., description="Classification of the request."
    )
    product_area: str = Field(
        ..., description="The relevant support category (e.g., Billing, Account Access)."
    )
    response: str = Field(
        ..., description="The user-facing answer. If escalated, explain why."
    )
    justification: str = Field(
        ..., description="Concise internal reasoning for the decision."
    )


#Preparing knowledge base for RAG-

# 1.Embedder(local, free, via Ollama)-
embedder = OllamaEmbedder(id="nomic-embed-text", dimensions=768)
# 2.VECTOR DB-
LANCEDB_PATH = Path("tmp/lancedb")   # <-- newly added line

vector_db = LanceDb(
    table_name="support_corpus",
    uri="tmp/lancedb",
    search_type=SearchType.hybrid,
    embedder=embedder,
)
# 3.Knowledge-
knowledge = Knowledge(vector_db=vector_db)
# 4.Ingestion & Metadata Enrichment-
KNOWLEDGE_DIR = Path("data")

if not LANCEDB_PATH.exists() or not any(LANCEDB_PATH.iterdir()):
    print("Building knowledge base (first run)...")
    reader = MarkdownReader(chunking_strategy=MarkdownChunking())

    for company_folder in KNOWLEDGE_DIR.iterdir():
        if not company_folder.is_dir():
            continue
        company = company_folder.name.title()

        for md_file in company_folder.rglob("*.md"):
            knowledge.insert(
                path=str(md_file),
                reader=reader,
                metadata={"company": company, "source": str(md_file)},
                skip_if_exists=True,
            )
    print("Knowledge base built.")
else:
    print("Knowledge base loaded from cache.")


# THE MULTI-AGENT TEAM-

# Agent 1- The Triage Specialist 
# Classifies, prioritizes, and routes incoming queries. 
# Acts as an intelligent first filter for our multi agent system.
triage_agent = Agent(
    name="Triage Specialist",
    model=Groq(id="qwen/qwen3-32b",api_key=api_key),
    instructions=[
        "Identify the 'request_type' and 'product_area'.",
        "Check for high-risk keywords: 'PII', 'Fraud', 'Data Breach', 'Legal'.",
        "If the issue is high-risk, flag it immediately for escalation.",
        "Pass the company name and core issue to the Researcher.",
    ],
)

# Agent 2: The Technical Researcher (RAG Expert)
# Technical knowledge and retrieval specialist.
# Finds the right company-specific technical information and returns exact documented solutions.
research_agent = Agent(
    name="Support Researcher",
    model=Groq(id="qwen/qwen3-32b",api_key=api_key),
    knowledge=knowledge,
    enable_agentic_knowledge_filters=True,
    search_knowledge=True,
    instructions=[
        "You are the search expert. Search the knowledge base using the company metadata provided.",
        "Provide exact steps or policies found in the documents.",
        "If no information is found for the specific company, note that 'Information is missing'.",
    ],
)

# Agent 3: The Support Lead (Coordinator & Final Schema)
# This is the orchestration and decision-making layer of my multi-agent support architecture.
# Acts as the final decision-maker, synthesizer, and schema enforcer for all support operations.
lead_agent = Team(
    name="Support Lead",
    members=[triage_agent, research_agent],
    model=Groq(id="qwen/qwen3-32b", api_key=api_key),
    instructions=[
        "You coordinate the Triage Specialist and the Support Researcher.",
        "Summarize the findings into a professional response.",
        "Ensure the final output strictly follows the TicketResponse schema.",
        "If the Researcher found nothing, set status to 'escalated'.",
    ],
    output_schema=TicketResponse,
    parser_model=Groq(id="llama-3.1-8b-instant", api_key=api_key),  # <-- add this
)

# Handling high risk situations-
HIGH_RISK_PATTERNS = [
    r"\bfraud\b",
    r"\bpii\b",
    r"\bdata breach\b",
    r"\blegal\b",
    r"\blawsuit\b",
    r"\bhack(ed)?\b",
    r"\bstolen\b",
    r"\bunauthorized access\b",
    r"\bidentity theft\b",
    r"\bchargeback\b",
    r"\bdisputed transaction\b",
    r"\baccount takeover\b",
]
def is_high_risk(text: str) -> bool:
    text_lower = text.lower()
    text_lower = text_lower.replace("hackerrank", "")
    text_lower = text_lower.replace("visa", "")
    text_lower = text_lower.replace("claude", "")
    return any(re.search(pattern, text_lower) for pattern in HIGH_RISK_PATTERNS)


# Terminal processing loop-

def run_triage(input_file="support_tickets.csv", output_file="results.csv"):
    df = pd.read_csv(input_file)
    final_results = []

    print(f"🎫MULTI-AGENT TRIAGE SYSTEM")
    print(f"Processing {len(df)} tickets...")

    for index, row in df.iterrows():
        print(f"[*] Dispatching Ticket {index + 1} to team...")

        ticket_input = (
            f"Issue: {row['Issue']} | "
            f"Subject: {row['Subject']} | "
            f"Company: {row['Company']}"
        )

        # High risk check before calling the LLM
        if is_high_risk(ticket_input):
            print(f"⚠️ High-risk ticket detected on Ticket {index + 1}. Auto-escalating...")
            final_results.append({
                "status": "escalated",
                "request_type": "product_issue",
                "product_area": "Security / Legal",
                "response": "This issue has been flagged as high-risk and escalated to a human agent immediately.",
                "justification": "Automatic escalation triggered by high-risk keyword detection.",
            })
            continue
        
        try:
            team_response = lead_agent.run(ticket_input)

            if team_response and team_response.content:
                result = team_response.content
                final_results.append(
                    result.model_dump()
                    if isinstance(result, TicketResponse)
                    else {
                        "status": "escalated",
                        "request_type": "invalid",
                        "product_area": "System",
                        "response": str(result),
                        "justification": "Unexpected response format",
                    }
                )
            else:
                final_results.append(
                    {
                        "status": "escalated",
                        "request_type": "invalid",
                        "product_area": "System",
                        "response": "No response generated.",
                        "justification": "Team returned empty content.",
                    }
                )

            time.sleep(5)  # Groq rate limit buffer

        except Exception as e:
            print(f"❌ Team failure on ticket {index + 1}: {e}")
            final_results.append(
                {
                    "status": "escalated",
                    "request_type": "invalid",
                    "product_area": "System",
                    "response": "Error during processing.",
                    "justification": str(e),
                }
            )

    pd.DataFrame(final_results).to_csv(output_file, index=False)
    print(f"✓ Submission ready: {output_file}")


if __name__ == "__main__":
    run_triage()