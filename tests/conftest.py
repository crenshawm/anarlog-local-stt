"""Shared test setup.

Unit tests need no models and run in a second or two.
Integration tests (marked `integration`) need the server running and the public test
clips downloaded with scripts/download_test_clips.py; they are skipped otherwise.
"""
import json
import os
import sys
import urllib.request

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

CLIPS = os.path.join(ROOT, "tests", "clips")


def pytest_configure(config):
    config.addinivalue_line("markers", "integration: needs a running server and the test clips")


@pytest.fixture(scope="session")
def base_url():
    with open(os.path.join(ROOT, "config.json"), encoding="utf-8") as f:
        cfg = json.load(f)
    root = "http://%s:%s" % (cfg["host"], cfg["port"])
    try:
        urllib.request.urlopen(root + "/health", timeout=2).read()
    except OSError:
        pytest.skip("server is not running on %s" % root)
    return root + "/v1"


@pytest.fixture(scope="session")
def clip():
    def find(name):
        path = os.path.join(CLIPS, name)
        if not os.path.exists(path):
            pytest.skip("missing %s, run scripts/download_test_clips.py" % name)
        return path
    return find
