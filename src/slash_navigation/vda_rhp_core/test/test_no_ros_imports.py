import ast
import subprocess
import xml.etree.ElementTree as ElementTree
from pathlib import Path


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
CORE_MODULE = PACKAGE_ROOT / "vda_rhp_core"
FORBIDDEN_IMPORT_ROOTS = {
    "ackermann_msgs",
    "geometry_msgs",
    "nav_msgs",
    "rclpy",
    "sensor_msgs",
    "tf2_ros",
    "vda_rhp_msgs",
}


def _python_files():
    files = tuple(sorted(CORE_MODULE.rglob("*.py")))
    assert files, "core Python modules must exist"
    return files


def _root_name(module_name):
    return module_name.split(".", 1)[0]


def test_core_modules_have_no_ros_imports():
    violations = []
    for path in _python_files():
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                roots = tuple(_root_name(alias.name) for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                roots = (_root_name(node.module),)
            else:
                continue
            for root in roots:
                if root in FORBIDDEN_IMPORT_ROOTS:
                    violations.append("{}:{} imports {}".format(path, node.lineno, root))
    assert not violations, "\n".join(violations)


def test_core_modules_compile_with_the_python_3_8_grammar():
    for path in _python_files():
        source = path.read_text(encoding="utf-8")
        ast.parse(source, filename=str(path), feature_version=8)
        subprocess.run(
            ("python3", "-m", "py_compile", str(path)),
            check=True,
            capture_output=True,
            text=True,
        )


def test_core_manifest_is_ros_independent_ament_python():
    root = ElementTree.parse(str(PACKAGE_ROOT / "package.xml")).getroot()
    build_tools = tuple(
        (element.text or "").strip()
        for element in root.findall("buildtool_depend")
    )
    runtime_dependencies = tuple(
        (element.text or "").strip() for element in root.findall("exec_depend")
    )

    assert build_tools == ("ament_python",)
    assert runtime_dependencies == (
        "python3-numpy",
        "python3-osqp",
        "python3-scipy",
        "python3-yaml",
    )
    build_types = tuple(
        (element.text or "").strip()
        for element in root.findall("export/build_type")
    )
    assert build_types == ("ament_python",)
    assert not (set(runtime_dependencies) & FORBIDDEN_IMPORT_ROOTS)


def test_core_manifest_declares_all_test_dependencies():
    root = ElementTree.parse(str(PACKAGE_ROOT / "package.xml")).getroot()
    test_dependencies = tuple(
        (element.text or "").strip() for element in root.findall("test_depend")
    )

    assert test_dependencies == ("python3-pytest", "python3-yaml")


def test_core_setup_registers_no_executable():
    setup_source = (PACKAGE_ROOT / "setup.py").read_text(encoding="utf-8")
    setup_tree = ast.parse(
        setup_source,
        filename=str(PACKAGE_ROOT / "setup.py"),
        feature_version=8,
    )

    assert any(isinstance(node, ast.Call) for node in ast.walk(setup_tree))
    assert '"PyYAML"' in setup_source
    assert '"osqp==0.6.7.post3"' in setup_source
    assert "console_scripts" not in setup_source
