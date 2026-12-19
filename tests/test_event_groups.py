"""One rolling update per object and UTC day, including retries."""

from llm_summary import db
from llm_summary.graph import run_pipeline
from llm_summary.metrics import MetricsCollector

from conftest import FakeGithubClient, FakeSummarizer, make_issue, make_pr


class Recorder(FakeSummarizer):
    def __init__(self, fail=False):
        self.calls = []
        self.fail = fail

    def update_object_summary(self, prev, events, obj):
        self.calls.append((obj["kind"], prev, [e["id"] for e in events]))
        if self.fail and obj["kind"] == "pr":
            raise ValueError("unavailable")
        return super().update_object_summary(prev, events, obj)


def run(config, llm, metrics):
    pr = make_pr()
    # Normalization inserts comments before reviews, even for later days.
    pr["comments"] = [
        {"id": 111, "created_at": "2026-06-28T00:00:00Z", "body": "Next day"},
        {"id": 112, "created_at": "2026-06-27T11:00:00Z", "body": "Same time"},
    ]
    gh = FakeGithubClient(config.github.repo, {("pr", 1234): pr, ("issue", 999): make_issue()})
    result = run_pipeline(
        config, since="2026-06-27T00:00:00Z", until="2026-06-29T00:00:00Z",
        gh=gh, summarizer=llm, metrics=metrics,
    )
    assert not result.get("errors")


def test_order_grouping_and_rerun(config):
    llm = Recorder()
    metrics = MetricsCollector()
    run(config, llm, metrics)
    assert metrics.tasks_received == metrics.tasks_processed == 6
    assert metrics.llm_requests == 4  # three object-days and one view model
    assert len(llm.calls) == 3
    c = db.connect(config.storage.db_path)
    ids = [r[0] for r in c.execute(
        "SELECT id FROM events WHERE object_kind='pr' ORDER BY created_at,id"
    )]
    assert [call for call in llm.calls if call[0] == "pr"] == [
        ("pr", "", ids[:3]),
        ("pr", "Initial summary for pr #1234. [opened] [commented] [reviewed]", ids[3:]),
    ]
    assert c.execute("SELECT last_event_id FROM object_summaries WHERE object_kind='pr'").fetchone()[0] == ids[-1]
    c.close()
    run(config, llm, metrics)
    assert len(llm.calls) == 3
    assert metrics.tasks_processed == 6


def test_failure_keeps_whole_group_and_later_days_pending(config):
    llm = Recorder(fail=True)
    metrics = MetricsCollector()
    run(config, llm, metrics)
    assert [kind for kind, _, _ in llm.calls] == ["pr", "issue"]
    assert metrics.tasks_received == 6
    assert metrics.tasks_processed == 2
    c = db.connect(config.storage.db_path)
    assert c.execute("SELECT count(*) FROM events WHERE processed=0").fetchone()[0] == 4
    assert not c.execute("SELECT 1 FROM object_summaries WHERE object_kind='pr'").fetchone()
    llm = Recorder()
    run(config, llm, metrics)
    assert [len(events) for _, _, events in llm.calls] == [3, 1]
    assert not c.execute("SELECT 1 FROM events WHERE processed=0").fetchone()
    c.close()


def test_sql_failure_rolls_back_summary_and_all_flags(config):
    c = db.connect(config.storage.db_path)
    db.init_db(c)
    c.execute("""
        CREATE TRIGGER reject_review BEFORE UPDATE OF processed ON events
        WHEN NEW.event_type='reviewed'
        BEGIN SELECT RAISE(ABORT, 'test failure'); END
    """)
    run(config, Recorder(), MetricsCollector())
    assert c.execute("SELECT count(*) FROM events WHERE processed=0").fetchone()[0] == 4
    assert not c.execute("SELECT 1 FROM object_summaries WHERE object_kind='pr'").fetchone()
    assert c.execute("SELECT 1 FROM object_summaries WHERE object_kind='issue'").fetchone()
    c.close()


def test_resume_partial_day_without_refetch(config):
    # Simulate the old per-event worker stopping after the first event.
    run(config, Recorder(fail=True), MetricsCollector())
    c = db.connect(config.storage.db_path)
    with c:
        c.execute("UPDATE events SET processed=1 WHERE object_kind='pr' AND event_type='opened'")
        c.execute("""
            INSERT INTO object_summaries(repo,object_kind,object_number,summary,updated_at,last_event_id)
            SELECT repo,object_kind,object_number,'saved',created_at,id FROM events
            WHERE object_kind='pr' AND event_type='opened'
        """)
    pending = [row[0] for row in c.execute(
        "SELECT id FROM events WHERE processed=0 ORDER BY created_at,id"
    )]
    llm = Recorder()
    result = run_pipeline(
        config, since="2026-06-29T00:00:00Z", until="2026-06-30T00:00:00Z",
        gh=FakeGithubClient(config.github.repo, {}), summarizer=llm,
    )
    assert not result.get("errors")
    assert llm.calls == [
        ("pr", "saved", pending[:2]),
        ("pr", "saved [commented] [reviewed]", pending[2:]),
    ]
    assert not c.execute("SELECT 1 FROM events WHERE processed=0").fetchone()
    c.close()
