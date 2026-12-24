"""External observer for an isolated audit. Load via PYTEST_PLUGINS on both arms."""
import json
import os
from pathlib import Path
import pytest

def pytest_configure(config):
    if not hasattr(config, "workerinput"):
        config.pluginmanager.register(Observer(config))

class Observer:
    def __init__(self, config):
        self.config = config
        self.events = []
        self.skips = []
        self.ids = []

    def pytest_collectreport(self, report):
        if report.skipped or report.failed:
            self.skips.append(report.nodeid)

    def pytest_collection_finish(self, session):
        if self.config.option.collectonly:
            for item in session.items:
                has = item.get_closest_marker
                lane = 'multi' if has('multi_gpu') else 'serial' if has('serial') else 'parallel'
                self.ids.append((item.nodeid, lane))

    def pytest_runtest_logreport(self, report):
        self.events.append([report.nodeid, report.when, report.outcome, hasattr(report, 'wasxfail')])

    def pytest_sessionfinish(self, exitstatus):
        device = os.environ.get("CUDA_VISIBLE_DEVICES","")
        if self.config.option.collectonly:
            key = "reference"
        elif self.config.getoption("--auto-partition-id", default=None) is None:
            key = "multi"
        else:
            lane = 'parallel' if 'not serial' in self.config.option.markexpr else 'serial'
            key = f'{self.config.getoption("--auto-partition-id")}-{lane}'
        with (Path(os.environ["AUDIT_ROOT"]) / (key+'.json')).open('x') as f:
            json.dump(dict(devices=device,exit=int(exitstatus),errors=self.skips,expected=self.ids,events=self.events), f)
