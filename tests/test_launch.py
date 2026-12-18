import sys
from types import SimpleNamespace

import pytest

import launch
from launch import plan


def test_default():
    assert plan([]) == [["main.py"], ["tune.py"], ["hybrid.py"], ["summary.py"]]
    assert plan(["--hybrid"]) == [["hybrid.py"]]
    assert plan(["--ranking"]) == [["tune.py"]]
    assert plan(["--smoke-rows", "100000"]) == [["main.py", "--smoke-rows", "100000"]]


def test_test_mode_runs_pytest_only():
    assert plan(["--test"]) == [["-m", "pytest", "tests", "-q"]]


def test_base_mode_runs_only_main():
    assert plan(["--base"]) == [["main.py"]]


@pytest.mark.parametrize(
    "args", [["--ranking", "--hybrid"], ["--smoke-rows", "-1"], ["--hybrid", "--minio"]]
)
def test_bad_flags(args):
    with pytest.raises(SystemExit):
        plan(args)


def test_run_stops_on_first_error():
    calls = []

    def runner(cmd, **kwargs):
        calls.append(cmd)
        return SimpleNamespace(returncode=1)

    assert launch.run([["first.py"], ["second.py"]], runner=runner) == 1
    assert calls == [[sys.executable, "-u", "first.py"]]


def test_run_success_runs_all_steps():
    calls = []

    def runner(cmd, **kwargs):
        calls.append(cmd)
        return SimpleNamespace(returncode=0)

    assert launch.run([["first.py"], ["second.py"]], runner=runner) == 0
    assert calls == [
        [sys.executable, "-u", "first.py"],
        [sys.executable, "-u", "second.py"],
    ]
