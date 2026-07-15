from src.orchestration.graph import run_pipeline


def test_pipeline_runs_end_to_end_and_produces_audit_trail():
    claims = [
        "Der EU AI Act verfolgt einen risikobasierten Ansatz zur Regulierung von KI-Systemen.",
        "In Muenchen gibt es eine gesetzliche Pflicht fuer vegane Kantinen in allen Schulen.",
    ]
    report, audit = run_pipeline(claims)

    assert len(report.claims) == 2
    assert "# Editorial Fact-Check Report" in report.markdown

    summary = audit.summary()
    assert summary["total_entries"] > 0
    assert "fact_check" in summary["steps"]

    path = audit.write()
    with open(path, encoding="utf-8") as f:
        lines = f.readlines()
    assert len(lines) == summary["total_entries"]
