"""
agents/crew.py  (component 1 — CrewAI implementation)
-------------------------------------------------------------------
Wraps the NOC agents as a CrewAI crew whose LLM is the local fine-tuned model
served by vLLM on the MI300X. Use this when USE_CREWAI=1; otherwise the
deterministic Orchestrator in pipeline.py runs the identical tools.

  pip install crewai crewai-tools
  export NOC_LLM_BASE=http://localhost:8001/v1
  export USE_CREWAI=1
  python agents/crew.py

The crew shares agents/tools.py, so classification, RAG, device APIs and
ticketing behave identically to the deterministic path — CrewAI adds LLM-driven
reasoning, delegation and natural-language task orchestration on top.
"""
from __future__ import annotations
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from agents import tools                              # noqa: E402

LLM_BASE = os.environ.get("NOC_LLM_BASE", "http://localhost:8001/v1")
LLM_MODEL = os.environ.get("NOC_LLM_MODEL", "noc-copilot")


def build_crew(cluster_text: str, site: str, metrics: dict):
    from crewai import LLM, Agent, Crew, Process, Task
    from crewai.tools import tool

    llm = LLM(model=f"openai/{LLM_MODEL}", base_url=LLM_BASE, api_key="EMPTY",
              temperature=0.2)

    # ---- shared tools (delegate to agents/tools.py) -----------------------
    @tool("classify_incident")
    def classify_incident(text: str) -> str:
        """Classify alarm text into one of the 25 catalog incident types."""
        cid, conf = tools.ml_classify_type(text, metrics)
        return json.dumps({"catalog_id": cid, "confidence": conf})

    @tool("rag_runbook")
    def rag_runbook(text: str) -> str:
        """Retrieve grounding runbook chunks for an incident description."""
        return json.dumps(tools.rag_lookup(text, k=4))

    @tool("run_device_diagnostic")
    def run_device_diagnostic(action_type: str, target: str) -> str:
        """Run a READ-ONLY network device diagnostic (no approval needed)."""
        if action_type in tools.NetworkDeviceAPI.STATE_CHANGING:
            return json.dumps({"error": "state-changing action needs human approval"})
        return json.dumps(tools.DEVICE.call(action_type, target))

    @tool("raise_ticket")
    def raise_ticket(title: str, priority: str, description: str) -> str:
        """Create a ticket in the incident portal and return the ticket number."""
        num = tools.create_ticket(title, priority, site, description, incident_id="crew")
        return json.dumps({"ticket_number": num})

    # ---- agents (one per pipeline step) -----------------------------------
    triage = Agent(role="Triage & Correlation Engineer",
                   goal="Correlate the alarm cluster and reduce noise.",
                   backstory="20y NOC veteran who collapses alarm storms fast.",
                   llm=llm, tools=[classify_incident], verbose=True)
    rca = Agent(role="RCA Analyst",
                goal="Find the most probable root cause, grounded in runbooks.",
                backstory="Forensic network analyst; cites evidence.",
                llm=llm, tools=[rag_runbook, run_device_diagnostic], verbose=True)
    remediation = Agent(role="Remediation Planner",
                        goal="Propose safe automated actions and human follow-ups.",
                        backstory="SRE who never makes risky changes without approval.",
                        llm=llm, tools=[run_device_diagnostic], verbose=True)
    ticketing = Agent(role="Incident Coordinator",
                      goal="Open a correctly-prioritized ticket.",
                      backstory="ITSM specialist.", llm=llm,
                      tools=[raise_ticket], verbose=True)

    # ---- tasks ------------------------------------------------------------
    t_triage = Task(description=f"Alarms at {site}: {cluster_text}. Classify the "
                                "incident type and state confidence.",
                    expected_output="Incident type + confidence.", agent=triage)
    t_rca = Task(description="Using rag_runbook and read-only diagnostics, write a "
                             "3-sentence RCA grounded in the runbook context.",
                 expected_output="RCA paragraph with cited catalog ids.",
                 agent=rca, context=[t_triage])
    t_fix = Task(description="List the next automated action (read-only only), the "
                             "next human action, and the permanent fix.",
                 expected_output="Three labelled bullet points.",
                 agent=remediation, context=[t_rca])
    t_ticket = Task(description="Open a ticket with the right priority and the RCA "
                                "as description; return the ticket number.",
                    expected_output="Ticket number.", agent=ticketing,
                    context=[t_rca, t_fix])

    return Crew(agents=[triage, rca, remediation, ticketing],
                tasks=[t_triage, t_rca, t_fix, t_ticket],
                process=Process.sequential, verbose=True)


if __name__ == "__main__":
    crew = build_crew(
        cluster_text="bgp neighbor down, prefix missing, route withdrawal, traffic blackhole",
        site="MUM-DC", metrics={"bgp_neighbors_down": 2, "packet_loss_pct": 80})
    print(crew.kickoff())
