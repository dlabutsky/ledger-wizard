"""pytest plugin: every test must carry exactly one category marker.

Loaded from conftest.py (``pytest_plugins``). Collection fails with a list of offending
tests, so a test can neither silently join nor silently escape the unit coverage gate.
"""

import pytest

CATEGORIES = ("unit", "integration", "ui", "smoke")


def categories_of(item: pytest.Item) -> list[str]:
    return sorted({m.name for m in item.iter_markers() if m.name in CATEGORIES})


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    bad = [f"{item.nodeid}: {categories_of(item) or 'none'}" for item in items if len(categories_of(item)) != 1]
    if bad:
        raise pytest.UsageError(
            f"each test needs exactly one category marker {CATEGORIES}; found:\n  " + "\n  ".join(bad)
        )
