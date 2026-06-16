-- ============================================================================
-- NOC Agentic Copilot — SQLite schema (component 9)
-- ============================================================================

-- The 25-row incident matrix becomes the catalog / knowledge base.
CREATE TABLE IF NOT EXISTS incident_catalog (
    id                    INTEGER PRIMARY KEY,
    issue                 TEXT NOT NULL,
    type                  TEXT,
    symptoms              TEXT,
    business_impact       TEXT,
    likely_rca            TEXT,
    next_automated_action TEXT,
    next_human_action     TEXT,
    ticket_priority       TEXT,
    triage                TEXT,
    noise_reduction       TEXT,
    algorithm             TEXT,
    permanent_fix         TEXT
);

-- Raw telemetry pushed in by the log-generation engine / device collectors (component 2).
CREATE TABLE IF NOT EXISTS raw_events (
    event_id      TEXT PRIMARY KEY,
    ts            TEXT NOT NULL,
    device        TEXT,
    site          TEXT,
    severity      TEXT,
    source        TEXT,           -- syslog | snmp | netflow | probe | weather | siem
    signal        TEXT,           -- short signal/alarm name
    message       TEXT,           -- full log line
    metrics_json  TEXT,           -- JSON blob of numeric KPIs
    catalog_hint  INTEGER,        -- ground-truth catalog id (for synthetic data only)
    processed     INTEGER DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_events_ts ON raw_events(ts);
CREATE INDEX IF NOT EXISTS idx_events_site ON raw_events(site);
CREATE INDEX IF NOT EXISTS idx_events_processed ON raw_events(processed);

-- Output of the triage / correlation / noise-reduction stage (component 3).
CREATE TABLE IF NOT EXISTS correlated_alerts (
    alert_id        TEXT PRIMARY KEY,
    created_ts      TEXT NOT NULL,
    site            TEXT,
    window_start    TEXT,
    window_end      TEXT,
    event_count     INTEGER,
    raw_event_ids   TEXT,          -- JSON list of collapsed raw_events
    top_signal      TEXT,
    dedup_ratio     REAL,          -- realized noise reduction for this cluster
    status          TEXT DEFAULT 'new'
);

-- Materialized incidents the copilot is actively working (components 7, 8).
CREATE TABLE IF NOT EXISTS incidents (
    incident_id          TEXT PRIMARY KEY,
    created_ts           TEXT NOT NULL,
    site                 TEXT,
    alert_id             TEXT,
    catalog_id           INTEGER,         -- predicted incident type (1..25)
    catalog_confidence   REAL,
    predicted_priority   TEXT,            -- P1 | P2 | P3
    triage_label         TEXT,
    rca_summary          TEXT,            -- RCA from RAG + LLM
    next_automated_action TEXT,
    next_human_action    TEXT,
    permanent_fix        TEXT,
    rag_citations        TEXT,            -- JSON list of grounding sources
    ticket_number        TEXT,            -- returned by incident portal
    status               TEXT DEFAULT 'open',  -- open | auto-remediating | awaiting-approval | resolved
    FOREIGN KEY (catalog_id) REFERENCES incident_catalog(id)
);
CREATE INDEX IF NOT EXISTS idx_incidents_status ON incidents(status);

-- The independent incident-management portal's ticket table (component 6, 7).
CREATE TABLE IF NOT EXISTS tickets (
    ticket_number   TEXT PRIMARY KEY,
    created_ts      TEXT NOT NULL,
    title           TEXT,
    priority        TEXT,
    site            TEXT,
    description     TEXT,
    source          TEXT DEFAULT 'noc-copilot',  -- noc-copilot | manual
    status          TEXT DEFAULT 'Open',
    incident_id     TEXT
);

-- Audit trail of every agent step (component 1) — explainability for the demo.
CREATE TABLE IF NOT EXISTS agent_runs (
    run_id        TEXT PRIMARY KEY,
    incident_id   TEXT,
    ts            TEXT NOT NULL,
    agent         TEXT,            -- TriageAgent | ClassifierAgent | RCAAgent | ...
    input_json    TEXT,
    output_json   TEXT,
    duration_ms   INTEGER
);

-- Automated actions actually pushed to network devices (component 3 / executor).
CREATE TABLE IF NOT EXISTS action_log (
    action_id     TEXT PRIMARY KEY,
    incident_id   TEXT,
    ts            TEXT NOT NULL,
    action_type   TEXT,            -- health_check | route_check | switch_traffic | qos | rollback ...
    target        TEXT,            -- device / api endpoint
    requires_approval INTEGER DEFAULT 0,
    approved      INTEGER DEFAULT 0,
    status        TEXT,            -- executed | skipped | awaiting-approval | failed
    result_json   TEXT
);
