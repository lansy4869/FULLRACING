from pathlib import Path


PACKAGE_ROOT = Path(__file__).resolve().parents[1]


def test_highspeed_candidate_has_a_separate_method_identity_and_entry_point():
    source = (
        PACKAGE_ROOT
        / "spaceracing_2026"
        / "mapless_rh_highspeed_node.py"
    ).read_text(encoding="utf-8")
    setup_source = (PACKAGE_ROOT / "setup.py").read_text(encoding="utf-8")

    assert 'METHOD_ID = "mapless_rh_highspeed_hybrid"' in source
    assert "_implementation.print = _discard_legacy_print" in source
    assert "_implementation.main(args=args)" in source
    assert (
        "mapless_rh_highspeed = "
        "spaceracing_2026.mapless_rh_highspeed_node:main"
    ) in setup_source


def test_highspeed_wrapper_does_not_modify_the_reactive_callback_source():
    source = (
        PACKAGE_ROOT
        / "spaceracing_2026"
        / "mapless_rh_highspeed_node.py"
    ).read_text(encoding="utf-8")

    assert "middle_line_callback" not in source
    assert "create_subscription" not in source
    assert "create_publisher" not in source
