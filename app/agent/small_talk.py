"""Greetings, thanks and goodbyes: answered at once from fixed replies, with no LLM call."""

import re

GREETING_REPLY = (
    "Hello! I answer questions from the documents you can access, with a source for every "
    "statement. Ask me about any of them, for example a figure, a policy or a comparison."
)
THANKS_REPLY = "You're welcome! Ask me anything else about your documents."
GOODBYE_REPLY = "Goodbye! Come back any time you have a question about your documents."

GREETING = re.compile(
    r"^(hi|hello|hey|hiya|howdy|greetings|good (morning|afternoon|evening|day)|"
    r"hi there|hello there|hey there)\b[\s!.,?]*(there|team|all|everyone)?[\s!.,?]*$",
    re.IGNORECASE,
)
THANKS = re.compile(r"^(thanks|thank you|thx|ty|cheers)\b.{0,30}$", re.IGNORECASE)
GOODBYE = re.compile(r"^(bye|goodbye|see you|good night|cya)\b[\s!.,]*$", re.IGNORECASE)

REPLIES = ((GREETING, GREETING_REPLY), (THANKS, THANKS_REPLY), (GOODBYE, GOODBYE_REPLY))

# Longer "chitchat" from the planner is treated as a real question and searched.
MAX_CHITCHAT_WORDS = 12


def small_talk_reply(text: str) -> str | None:
    """A fixed reply for a plain greeting, thanks or goodbye; None for anything else."""
    text = text.strip()
    for pattern, reply in REPLIES:
        if pattern.match(text):
            return reply
    return None
