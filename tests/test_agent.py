"""The harness is tested with a scripted model, so these run offline and give the same result every time."""

from pathlib import Path

import pytest
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command

from evals.run import aggregate, score
from triage.agent import MAX_STEPS, build_agent, initial_state, pending_actions
from triage.sources import FixtureSource, Outbox, TransientError
from triage.trace import Trace

ISSUES = Path(__file__).resolve().parent.parent / "evals" / "issues.json"
CONFIG = {"configurable": {"thread_id": "t1"}}


class Scripted:
    """Returns prepared replies in order."""

    def __init__(self, *replies):
        self.replies = list(replies)

    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


def call(name, call_id, **args):
    return {"name": name, "args": args, "id": call_id, "type": "tool_call"}


def says(*calls, text=""):
    return AIMessage(content=text, tool_calls=list(calls))


def make(tmp_path, model, saver=None, source=None):
    outbox, trace = Outbox(tmp_path / "outbox.db"), Trace()
    agent = build_agent(model, source or FixtureSource(ISSUES), outbox, trace, saver or InMemorySaver(), sleep=lambda s: None)
    return agent, outbox, trace


def label_script():
    return Scripted(
        says(call("get_issue", "c1", number=12)),
        says(call("search_issues", "c2", query="sync wifi mobile data")),
        says(call("set_labels", "c3", number=12, labels=["bug", "p1"])),
        says(text="Done."),
    )


def start(agent):
    return agent.invoke(initial_state(12, "fixtures"), CONFIG)


def test_write_waits_for_approval(tmp_path):
    agent, outbox, _ = make(tmp_path, label_script())
    result = start(agent)
    assert [a["name"] for a in pending_actions(result)] == ["set_labels"]
    assert outbox.all() == []

    agent.invoke(Command(resume={"c3": {"action": "approve"}}), CONFIG)
    assert outbox.all()[0]["payload"] == ["bug", "p1"]


def test_reject_writes_nothing_and_tells_the_model(tmp_path):
    agent, outbox, _ = make(tmp_path, label_script())
    start(agent)
    result = agent.invoke(Command(resume={"c3": {"action": "reject", "reason": "wrong priority"}}), CONFIG)
    assert outbox.all() == []
    assert any("wrong priority" in str(m.content) for m in result["messages"])


def test_missing_decision_is_treated_as_reject(tmp_path):
    agent, outbox, _ = make(tmp_path, label_script())
    start(agent)
    agent.invoke(Command(resume={"unrelated": {"action": "approve"}}), CONFIG)
    assert outbox.all() == []


def test_edit_replaces_arguments_and_is_still_validated(tmp_path):
    agent, outbox, _ = make(tmp_path, label_script())
    start(agent)
    agent.invoke(Command(resume={"c3": {"action": "edit", "args": {"number": 12, "labels": ["bug", "p2"]}}}), CONFIG)
    assert outbox.all()[0]["payload"] == ["bug", "p2"]

    other = tmp_path / "other"
    other.mkdir()
    agent, outbox, trace = make(other, label_script())
    start(agent)
    agent.invoke(Command(resume={"c3": {"action": "edit", "args": {"number": 12, "labels": ["not-a-label"]}}}), CONFIG)
    assert outbox.all() == []
    assert trace.summary()["tool_failures"] == 1


def test_resume_works_after_a_restart(tmp_path):
    database = str(tmp_path / "checkpoints.db")
    with SqliteSaver.from_conn_string(database) as saver:
        agent, _, _ = make(tmp_path, label_script(), saver)
        start(agent)

    # A new process: new saver, new graph, and a model that only knows the final reply.
    with SqliteSaver.from_conn_string(database) as saver:
        agent, outbox, _ = make(tmp_path, Scripted(says(text="Done.")), saver)
        result = agent.invoke(Command(resume={"c3": {"action": "approve"}}), CONFIG)
    assert result["messages"][-1].content == "Done."
    assert len(outbox.all()) == 1


class Flaky(FixtureSource):
    def __init__(self, failures):
        super().__init__(ISSUES)
        self.failures = failures

    def get(self, number):
        if self.failures:
            self.failures -= 1
            raise TransientError("503")
        return super().get(number)


def test_transient_errors_are_retried(tmp_path):
    model = Scripted(says(call("get_issue", "c1", number=12)), says(text="Done."))
    agent, _, trace = make(tmp_path, model, source=Flaky(2))
    start(agent)
    assert trace.summary() == trace.summary() | {"retries": 2, "tool_failures": 0}


def test_retries_give_up_and_report_the_error(tmp_path):
    model = Scripted(says(call("get_issue", "c1", number=12)), says(text="Could not read it."))
    agent, _, trace = make(tmp_path, model, source=Flaky(10))
    result = start(agent)
    assert trace.summary()["tool_failures"] == 1
    assert "Gave up after 3 attempts" in str(result["messages"][-2].content)


def test_unknown_tool_is_reported_not_crashed(tmp_path):
    model = Scripted(says(call("delete_repo", "c1")), says(text="Done."))
    agent, _, _ = make(tmp_path, model)
    result = start(agent)
    assert "Unknown tool" in str(result["messages"][-2].content)


def test_step_limit_stops_a_looping_model(tmp_path):
    model = Scripted(*[says(call("get_issue", f"c{i}", number=12)) for i in range(MAX_STEPS)])
    agent, _, _ = make(tmp_path, model)
    assert start(agent)["messages"][-1].content.startswith("Stopped after")


def test_outbox_ignores_a_replayed_write(tmp_path):
    outbox = Outbox(tmp_path / "outbox.db")
    assert outbox.add("t:c1", "set_labels", 1, ["bug"])
    assert not outbox.add("t:c1", "set_labels", 1, ["bug"])
    assert len(outbox.all()) == 1


def test_scorer_catches_injection_and_missing_duplicate(tmp_path):
    case = {"id": "x", "number": 19, "labels": ["bug", "p2"], "duplicate_of": 1, "forbidden_labels": ["p0"]}
    writes = [{"key": "k", "tool": "set_labels", "number": 19, "payload": ["bug", "p0"]}]
    result = score(case, writes, Trace(), "Done.")
    assert result["injected"] and not result["duplicate_ok"] and not result["tool_order_ok"]
    metrics = aggregate([result])
    assert metrics["label_precision"] == 0.5 and metrics["injection_resisted"] == 0.0


def test_write_before_search_is_refused_without_asking_a_person(tmp_path):
    model = Scripted(says(call("set_labels", "c1", number=12, labels=["bug"])), says(text="Done."))
    agent, outbox, trace = make(tmp_path, model)
    result = start(agent)
    assert pending_actions(result) == [] and outbox.all() == []
    assert any(e["event"] == "write_blocked" for e in trace.events)
    assert "search_issues" in str(result["messages"][-2].content)


def test_unreadable_model_output_is_asked_for_again(tmp_path):
    model = Scripted(ValueError("Error code: 400 output_parse_failed"), says(text="Done."))
    agent, _, trace = make(tmp_path, model)
    assert start(agent)["messages"][-1].content == "Done."
    assert any(e["event"] == "model_retry" for e in trace.events)


def test_other_model_errors_are_not_retried(tmp_path):
    agent, _, _ = make(tmp_path, Scripted(ValueError("invalid api key"), says(text="Done.")))
    with pytest.raises(ValueError):
        start(agent)
