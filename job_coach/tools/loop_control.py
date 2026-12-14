"""Loop control for the writer/critic loop (Person B)."""

from google.adk.tools.tool_context import ToolContext


def approve_letter(tool_context: ToolContext) -> dict:
    """Approves the current cover letter draft and ends the revision loop.

    Call this only when the draft meets every criterion. Do not call it if you
    have any revision notes.
    """
    # escalate=True is how ADK ends a LoopAgent before max_iterations.
    tool_context.actions.escalate = True
    # Let report_writer tell an approved letter from a last unapproved draft.
    tool_context.state["letter_approved"] = True
    return {"status": "approved", "message": "Cover letter approved; the revision loop will stop."}
