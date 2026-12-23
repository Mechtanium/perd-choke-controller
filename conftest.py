"""Pytest settings for the whole repository.

Three test files of the original study run as scripts and not under pytest. ``test_spec_compliance.py`` passes values between its functions, and ``test_service.py`` and ``test_app.py`` need FastAPI and Streamlit from ``docs/UPSTREAM_requirements.txt``. Run them as ``python tests/<name>.py``.
"""

collect_ignore = ["tests/test_spec_compliance.py", "tests/test_service.py", "tests/test_app.py"]
