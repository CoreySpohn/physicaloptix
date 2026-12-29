# Running tests during development

From the source checkout, use `pytest tests/ -m "not slow"` for a shorter
run. This omits the slow checks. Run `pytest tests/` for the full suite.
Some optical paths hold large double-precision arrays. Each worker needs
its own copy, so avoid `-n auto` when memory is limited.
