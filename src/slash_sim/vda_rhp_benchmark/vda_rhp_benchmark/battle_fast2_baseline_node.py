"""ROS entry point for the authenticated Download battle_fast2 baseline."""

from .frozen_battle_fast2 import load_frozen_controller_module


def main(args=None) -> None:
    """Run the frozen node without its high-rate terminal ``print`` calls."""
    frozen_module = load_frozen_controller_module()
    frozen_module.main(args=args)


if __name__ == "__main__":
    main()
