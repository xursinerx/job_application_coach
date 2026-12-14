"""Tool: approve the cover letter and stop the letter loop."""

from google.adk.tools.tool_context import ToolContext


def approve_letter(tool_context: ToolContext) -> dict:
    """Approves the current cover letter draft and ends the revision loop.

    Call this only when the draft meets every criterion and you have no revision notes.
    """
    tool_context.actions.escalate = True
    tool_context.state["letter_approved"] = True
    return {"status": "success", "message": "Cover letter approved."}
