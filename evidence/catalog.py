"""What evidence the platform can use, and which insight needs which evidence.

This follows the project brief ("AI-Native SDLC ROI Agent"): no single tool or AI
agent is mandatory, and every insight carries a confidence level based on which
evidence is actually available.

`weight` = how much each source matters for overall trust (sums to 100).
`INSIGHTS[...]["requires"]` = the sources a given insight needs to be reliable.
"""

EVIDENCE_SOURCES = {
    "source_control": {
        "label": "Source control (GitHub, GitLab, Bitbucket)", "weight": 20,
        "how_to_add": "Connect pull requests and commits from GitHub or GitLab"},
    "ci_cd": {
        "label": "CI/CD pipelines", "weight": 15,
        "how_to_add": "Connect build and deployment logs (GitHub Actions, Jenkins, Azure DevOps)"},
    "testing": {
        "label": "Testing (results, coverage, defects)", "weight": 15,
        "how_to_add": "Connect test results and coverage reports"},
    "llm_platform": {
        "label": "LLM platform (token usage, latency, model cost)", "weight": 15,
        "how_to_add": "Connect the LLM gateway or billing export for real token usage and cost"},
    "project_mgmt": {
        "label": "Project management (Jira, Azure Boards)", "weight": 10,
        "how_to_add": "Connect Jira or Azure Boards stories and sprint data"},
    "business_kpi": {
        "label": "Business systems (project cost, velocity, KPIs)", "weight": 10,
        "how_to_add": "Provide project cost and business KPIs (CSV or API)"},
    "code_quality": {
        "label": "Code quality (SonarQube, CodeQL)", "weight": 5,
        "how_to_add": "Connect SonarQube or CodeQL reports"},
    "security": {
        "label": "Security (Snyk, Checkmarx, Defender)", "weight": 5,
        "how_to_add": "Connect security scan findings"},
    "cloud": {
        "label": "Cloud platforms (Azure, AWS, GCP)", "weight": 3,
        "how_to_add": "Connect cloud runtime metrics"},
    "ai_agents": {
        "label": "AI SDLC agents", "weight": 2,
        "how_to_add": "Connect telemetry from AI agents, if the team uses any (optional)"},
}

INSIGHTS = {
    "engineering_outcome": {
        "label": "Engineering outcome (share accepted)",
        "requires": ["source_control"]},
    "delivery_speed": {
        "label": "Delivery speed",
        "requires": ["source_control", "project_mgmt", "ci_cd"]},
    "ai_cost": {
        "label": "AI cost per accepted task",
        "requires": ["source_control", "llm_platform"]},
    "engineering_roi": {
        "label": "Business ROI",
        "requires": ["source_control", "llm_platform", "business_kpi"]},
    "root_cause": {
        "label": "Root cause of failures",
        "requires": ["source_control", "ci_cd", "testing", "llm_platform"]},
    "quality_risk": {
        "label": "Quality and security risk",
        "requires": ["testing", "code_quality", "security"]},
}

# (minimum confidence, meaning). Same bands as the project brief.
BANDS = [
    (95, "Strong evidence from multiple systems"),
    (80, "Good evidence with minor gaps"),
    (60, "Partial evidence, some inferred metrics"),
    (40, "Limited evidence, recommendations only"),
    (0, "Insufficient evidence for reliable ROI"),
]

# Named situations from the brief ("Handling Missing or Incomplete Data").
SCENARIOS = {
    "full_telemetry": {
        "description": "Everything is connected",
        "sources": list(EVIDENCE_SOURCES)},
    "no_business_kpi": {
        "description": "No business KPIs: engineering ROI only, business ROI is estimated",
        "sources": [s for s in EVIDENCE_SOURCES if s != "business_kpi"]},
    "no_test_results": {
        "description": "Testing agent not used: test evidence is missing",
        "sources": ["ai_agents", "source_control", "project_mgmt", "ci_cd", "llm_platform", "code_quality"]},
    "no_requirements_docs": {
        "description": "No design documents: requirements are inferred from commits and tickets",
        "sources": ["source_control", "project_mgmt", "ci_cd", "testing", "llm_platform"]},
    "coding_agent_only": {
        "description": "Only a coding agent is used: code, git history and build logs",
        "sources": ["ai_agents", "source_control", "ci_cd", "llm_platform"]},
    "no_ai_agents": {
        "description": "Developers work manually: commits, tickets, CI and tests only",
        "sources": ["source_control", "project_mgmt", "ci_cd", "testing"]},
}
