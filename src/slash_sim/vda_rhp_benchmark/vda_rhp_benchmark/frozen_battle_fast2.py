"""Load and authenticate the byte-exact frozen battle_fast2 controller."""

import base64
import binascii
import hashlib
from importlib import resources
from types import ModuleType


FROZEN_BATTLE_FAST2_PACKAGE = "vda_rhp_benchmark.frozen"
FROZEN_BATTLE_FAST2_RESOURCE = "battle_fast2_node.py.b64"
FROZEN_BATTLE_FAST2_PROVENANCE_RESOURCE = (
    "battle_fast2_node.provenance.yaml"
)
FROZEN_BATTLE_FAST2_SHA256 = (
    "0e348d4218b8ccf924a65a6fb35a98addd6ce5918926520c3a566fe1cbe0b69c"
)
FROZEN_BATTLE_FAST2_SIZE_BYTES = 28040
FROZEN_BATTLE_FAST2_RUNTIME_MODULE = (
    "vda_rhp_benchmark._frozen_battle_fast2_runtime"
)


def load_frozen_source_bytes() -> bytes:
    """Return the authenticated original bytes or fail closed."""
    encoded = resources.read_binary(
        FROZEN_BATTLE_FAST2_PACKAGE,
        FROZEN_BATTLE_FAST2_RESOURCE,
    )
    try:
        payload = base64.b64decode(b"".join(encoded.split()), validate=True)
    except (ValueError, binascii.Error) as error:
        raise RuntimeError("frozen battle_fast2 payload is not valid base64") from error
    observed_sha256 = hashlib.sha256(payload).hexdigest()
    if (
        len(payload) != FROZEN_BATTLE_FAST2_SIZE_BYTES
        or observed_sha256 != FROZEN_BATTLE_FAST2_SHA256
    ):
        raise RuntimeError(
            "frozen battle_fast2 payload failed size/SHA256 authentication"
        )
    return payload


def load_frozen_provenance_bytes() -> bytes:
    """Return the packaged human-readable capture record."""
    return resources.read_binary(
        FROZEN_BATTLE_FAST2_PACKAGE,
        FROZEN_BATTLE_FAST2_PROVENANCE_RESOURCE,
    )


def _silent_print(*_args, **_kwargs) -> None:
    """Discard the original controller's high-rate console diagnostics."""


def load_frozen_controller_module() -> ModuleType:
    """Execute the authenticated source with only ``print`` suppressed."""
    source = load_frozen_source_bytes()
    module = ModuleType(FROZEN_BATTLE_FAST2_RUNTIME_MODULE)
    module.__file__ = "<frozen battle_fast2_node.py sha256={}>".format(
        FROZEN_BATTLE_FAST2_SHA256
    )
    module.__package__ = ""
    module.__dict__["print"] = _silent_print
    exec(compile(source, module.__file__, "exec"), module.__dict__)
    if not callable(module.__dict__.get("main")):
        raise RuntimeError("frozen battle_fast2 payload has no callable main")
    return module


__all__ = [
    "FROZEN_BATTLE_FAST2_PROVENANCE_RESOURCE",
    "FROZEN_BATTLE_FAST2_RESOURCE",
    "FROZEN_BATTLE_FAST2_SHA256",
    "FROZEN_BATTLE_FAST2_SIZE_BYTES",
    "load_frozen_controller_module",
    "load_frozen_provenance_bytes",
    "load_frozen_source_bytes",
]
