\# Nemotron 3 Ultra Editing Rules

\- Always run `read` on the target file right before calling `edit`.

\- Never pass arrays or JSON objects to `edit` or `write`—pass raw strings only.

\- Keep `oldString` to 3–5 lines maximum. Break large refactors into multiple small `edit` calls.

\- Copy `oldString` character-for-character from the `read` tool output, preserving exact spaces, tabs, and line breaks.

\- If `edit` fails once with an `oldString` mismatch, re-read the file or use `write` to overwrite the file cleanly instead of retrying the same `edit`.

\-

