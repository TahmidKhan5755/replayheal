"""Real UI drift: TimeWarp's Shop environment (six historical UI versions of one store).

TimeWarp (Paul et al., 2026; MIT licence) serves the same product catalogue under
six themes modelled on different eras of the web. A script recorded on one
version and replayed on another faces real, designer-made UI change rather than
our synthetic mutations. ``evaluators.py`` and ``normalization.py`` are vendored
unchanged from github.com/sparklabutah/timewarp (deterministic answer checkers);
``webshop_tasks.json`` holds its 64 Shop tasks.

Shop tasks are questions about products ("What is the maximum length of ...?").
A compiled script therefore replays the *navigation* (search, open product,
switch tabs, go back) and ends with an ``answer`` step: one cheap LLM call that
answers from the text of the pages the replay visited.
"""
