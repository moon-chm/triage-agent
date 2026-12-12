"""Tool definitions. Write tools are listed in WRITE_TOOLS and only run after a person approves."""

from typing import Literal

from langchain_core.tools import tool
from pydantic import BaseModel, Field

from .sources import LABELS

WRITE_TOOLS = {"set_labels", "add_comment"}

Label = Literal[tuple(LABELS)]


class IssueNumber(BaseModel):
    number: int = Field(gt=0, description="Issue number")


class SearchArgs(BaseModel):
    query: str = Field(min_length=3, max_length=200, description="Keywords describing the problem")


class LabelArgs(IssueNumber):
    labels: list[Label] = Field(min_length=1, max_length=4)


class CommentArgs(IssueNumber):
    body: str = Field(min_length=10, max_length=1000)


def build_tools(source, outbox, write_key):
    """write_key() returns the idempotency key of the call being executed."""

    @tool(args_schema=IssueNumber)
    def get_issue(number: int) -> dict:
        """Read one issue: title, body, state and current labels."""
        return source.get(number)

    @tool(args_schema=SearchArgs)
    def search_issues(query: str) -> list:
        """Find existing issues that may describe the same problem."""
        return source.search(query)

    @tool(args_schema=LabelArgs)
    def set_labels(number: int, labels: list) -> str:
        """Set the labels on an issue. Needs human approval."""
        source.get(number)
        outbox.add(write_key(), "set_labels", number, labels)
        reminder = ' Now call add_comment with "Duplicate of #N".' if "duplicate" in labels else ""
        return f"Labels {labels} recorded for #{number}.{reminder}"

    @tool(args_schema=CommentArgs)
    def add_comment(number: int, body: str) -> str:
        """Post a comment on an issue. Needs human approval."""
        source.get(number)
        outbox.add(write_key(), "add_comment", number, body)
        return f"Comment recorded for #{number}"

    return [get_issue, search_issues, set_labels, add_comment]
