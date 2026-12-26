from scripts.canary_gate import decide


def test_waits_for_enough_traffic():
    assert decide(requests=10, errors=0, p95=0.1)[0] == "WAIT"
    assert decide(requests=None, errors=None, p95=None)[0] == "WAIT"
    assert decide(requests=100, errors=0, p95=float("nan"))[0] == "WAIT"


def test_promotes_healthy_canary():
    assert decide(requests=100, errors=0, p95=0.1)[0] == "PROMOTE"


def test_rolls_back_on_errors_or_latency():
    assert decide(requests=100, errors=5, p95=0.1)[0] == "ROLLBACK"
    assert decide(requests=100, errors=0, p95=2.0)[0] == "ROLLBACK"
