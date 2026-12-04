"""Keeps Phase 0 CI green; real suites land with Phase 1."""

import ontology


def test_package_version_is_exposed():
    assert ontology.__version__ == "0.1.0"
