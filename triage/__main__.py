"""Command line: run, review, history, outbox."""

import argparse
import json
import sys
import uuid
from contextlib import contextmanager
from pathlib import Path

from dotenv import load_dotenv
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command

from .agent import build_agent, initial_state, pending_actions
from .model import get_model
from .sources import FixtureSource, GitHubSource, Outbox
from .trace import Trace

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
FIXTURES = ROOT / "evals" / "issues.json"


def open_source(name: str):
    return FixtureSource(FIXTURES) if name == "fixtures" else GitHubSource(name)


@contextmanager
def session(source_name: str, thread_id: str, model):
    DATA.mkdir(exist_ok=True)
    with SqliteSaver.from_conn_string(str(DATA / "checkpoints.db")) as saver:
        trace = Trace(DATA / f"trace-{thread_id}.jsonl")
        agent = build_agent(model, open_source(source_name), Outbox(DATA / "outbox.db"), trace, saver)
        yield agent, {"configurable": {"thread_id": thread_id}}, trace


def show(result, thread_id, trace):
    actions = pending_actions(result)
    if actions:
        print(f"\nPaused for approval (thread {thread_id}):")
        for a in actions:
            print(f"  {a['name']} {json.dumps(a['args'])}")
        print(f"\nReview with: python -m triage review {thread_id}")
    else:
        print("\n" + str(result["messages"][-1].content))
    print("Trace:", trace.summary())


def ask(action) -> dict:
    print(f"\n{action['name']} {json.dumps(action['args'], indent=2)}")
    choice = input("[a]pprove, [r]eject, [e]dit? ").strip().lower()
    if choice == "a":
        return {"action": "approve"}
    if choice == "e":
        key = "labels" if action["name"] == "set_labels" else "body"
        value = input(f"New {key}{' (comma separated)' if key == 'labels' else ''}: ")
        edited = [v.strip() for v in value.split(",")] if key == "labels" else value
        return {"action": "edit", "args": {**action["args"], key: edited}}
    return {"action": "reject", "reason": input("Reason: ")}


def main():
    sys.stdout.reconfigure(errors="replace")
    load_dotenv(ROOT / ".env")
    parser = argparse.ArgumentParser(prog="triage")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="triage one issue")
    run.add_argument("number", type=int)
    run.add_argument("--repo", default="fixtures", help="owner/name on GitHub (default: bundled sample issues)")
    for name in ("review", "history"):
        commands.add_parser(name).add_argument("thread")
    commands.add_parser("outbox", help="list approved writes")
    args = parser.parse_args()

    if args.command == "outbox":
        DATA.mkdir(exist_ok=True)
        for row in Outbox(DATA / "outbox.db").all():
            print(row["tool"], f"#{row['number']}", json.dumps(row["payload"]))
        return

    if args.command == "run":
        thread_id = uuid.uuid4().hex[:8]
        with session(args.repo, thread_id, get_model()) as (agent, config, trace):
            show(agent.invoke(initial_state(args.number, args.repo), config), thread_id, trace)
        return

    # review and history read the saved checkpoint first to learn which source the thread used
    DATA.mkdir(exist_ok=True)
    config = {"configurable": {"thread_id": args.thread}}
    with SqliteSaver.from_conn_string(str(DATA / "checkpoints.db")) as saver:
        saved = saver.get_tuple(config)
    if not saved:
        raise SystemExit(f"No saved thread {args.thread}")
    source_name = saved.checkpoint["channel_values"]["source"]

    with session(source_name, args.thread, get_model()) as (agent, config, trace):
        if args.command == "history":
            for snapshot in reversed(list(agent.get_state_history(config))):
                print(snapshot.metadata.get("step"), "next:", ",".join(snapshot.next) or "done",
                      "messages:", len(snapshot.values.get("messages", [])))
            return
        state = agent.get_state(config)
        actions = [a for task in state.tasks for i in task.interrupts for a in i.value["actions"]]
        if not actions:
            raise SystemExit("Nothing is waiting for approval on this thread.")
        answers = {a["id"]: ask(a) for a in actions}
        show(agent.invoke(Command(resume=answers), config), args.thread, trace)


if __name__ == "__main__":
    main()
