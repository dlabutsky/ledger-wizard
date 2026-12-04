"""The marker policy plugin rejects tests without exactly one category marker."""

import pytest

pytestmark = pytest.mark.integration

CONFIG = """
[pytest]
markers =
    unit: u
    integration: i
    ui: ui
    smoke: s
"""


@pytest.mark.parametrize(
    "decorators, ok",
    [
        ("@pytest.mark.unit", True),
        ("@pytest.mark.smoke", True),
        ("", False),
        ("@pytest.mark.unit\n@pytest.mark.integration", False),
    ],
)
def test_marker_policy(pytester, decorators, ok):
    pytester.makeini(CONFIG)
    pytester.makepyfile(test_sample_policy=f"import pytest\n\n{decorators}\ndef test_x():\n    pass\n")
    result = pytester.runpytest("-p", "marker_policy")
    if ok:
        result.assert_outcomes(passed=1)
    else:
        assert result.ret != 0
        result.stderr.fnmatch_lines(["*each test needs exactly one category marker*", "*test_x*"])
