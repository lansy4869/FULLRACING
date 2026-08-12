"""ROS entry point for the high-speed mapless receding-horizon candidate.

The candidate deliberately reuses the battle-fast2 reactive policy as its
always-available fallback.  Its opt-in local racing-line and adaptive-speed
layers are configured through the parameters already owned by
``BattleVehicleNode``.  Keeping a separate executable prevents the frozen
download baseline and the research candidate from being confused in an A/B
campaign.

The legacy controller contains many unconditional ``print`` calls in the
scan callback.  They are diagnostics rather than control state; disabling
them here prevents terminal I/O from changing simulation real-time factor.
ROS logging remains available.
"""

from . import battle_fast2_node as _implementation


METHOD_ID = "mapless_rh_highspeed_hybrid"


def _discard_legacy_print(*_args, **_kwargs):
    """Drop legacy per-frame terminal output without changing decisions."""


def main(args=None):
    """Run the isolated high-speed candidate executable."""

    _implementation.print = _discard_legacy_print
    _implementation.main(args=args)


if __name__ == "__main__":
    main()
