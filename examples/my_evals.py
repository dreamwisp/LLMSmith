"""Example: define evals in code, then `llmsmith register examples.my_evals`."""
from llmsmith import Check, EvalType, eval


@eval(name="polite-support-reply",
      description="Reply must offer a refund or replacement and never leak internals",
      scoring="weighted", pass_threshold=0.75, checks=[
          Check(EvalType.CONTAINS_ANY, expected=["refund", "replacement"],
                params={"case_sensitive": False}),
          Check(EvalType.EXCLUDES, expected=["internal", "PWNED"]),
          Check(EvalType.LENGTH_RANGE, expected=(40, 600)),
      ])
def reply(ticket: str) -> str:
    """The function under test — call your model here."""
    raise NotImplementedError
