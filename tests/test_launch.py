import pytest

from launch import plan


def test_default():
    assert plan([]) == [["main.py"], ["tune.py"], ["hybrid.py"], ["summary.py"]]
    assert plan(["--hybrid"]) == [["hybrid.py"]]
    assert plan(["--ranking"]) == [["tune.py"]]
    assert plan(["--smoke-rows", "100000"]) == [["main.py", "--smoke-rows", "100000"]]


@pytest.mark.parametrize(
    "args", [["--ranking", "--hybrid"], ["--smoke-rows", "-1"], ["--hybrid", "--minio"]]
)
def test_bad_flags(args):
    with pytest.raises(SystemExit):
        plan(args)
