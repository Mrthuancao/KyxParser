# Code conventions

For code created or substantially changed in this repository:

- Write short, clean, readable, self-documenting code. Use descriptive names and straightforward control flow.
- Aim for functions of 20 lines or fewer, with a maximum of 40 lines, counting the signature, blank lines, and docstrings.
- Split longer functions into cohesive, clearly named helpers. Do not compress statements or create unnecessary indirection just to meet the limit.
- Prefer simple solutions and reuse existing code and patterns. Preserve behavior when refactoring.
- Add comments or docstrings when they clarify intent or non-obvious behavior; do not restate what the code already says.
- Do not refactor unrelated existing code solely to satisfy these conventions.
