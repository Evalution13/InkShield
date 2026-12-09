"""Dependency-free checks for the public release layout."""

from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_required_public_entrypoints_exist():
    expected = [
        "scripts/build_target_pool.sh",
        "scripts/run_protection.sh",
        "scripts/run_generation.sh",
        "scripts/run_evaluation.sh",
        "scripts/run_main.sh",
        "inkshield/protection/protect_references.py",
        "inkshield/protection/build_target_pool.py",
        "inkshield/generation/generate_onedm.py",
        "inkshield/evaluation/cli.py",
        "configs/inkshield_p95.env",
        "configs/inkshield_p95.yaml",
    ]
    missing = [path for path in expected if not (ROOT / path).is_file()]
    assert not missing, missing


def test_no_legacy_package_imports():
    forbidden = ("from sap.", "import sap.", "from evaluation.", "import evaluation.")
    offenders = []
    for path in (ROOT / "inkshield").rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        if any(marker in text for marker in forbidden):
            offenders.append(path.relative_to(ROOT).as_posix())
    assert not offenders, offenders


def test_main_pipeline_invokes_stages_through_bash():
    """Copied repositories must not depend on executable mode bits."""
    text = (ROOT / "scripts/run_main.sh").read_text(encoding="utf-8")
    for stage in ("run_protection.sh", "run_generation.sh", "run_evaluation.sh"):
        assert f'bash "${{ROOT}}/scripts/{stage}"' in text


def test_generation_stage_passes_stable_diffusion_path():
    text = (ROOT / "scripts/run_generation.sh").read_text(encoding="utf-8")
    assert '--stable_dif_path "${STABLE_DIFFUSION_PATH}"' in text


def test_public_release_has_no_machine_paths_or_legacy_output_roots():
    """Public files must use portable placeholders or repository-relative paths."""
    forbidden = (
        "/home/",
        "C:\\\\Users\\\\",
        "D:\\\\",
        "./sap/",
        "sap/outputs/",
    )
    scanned_roots = ("README.md", "configs", "docs", "inkshield", "scripts", ".idea")
    offenders = []
    for relative_root in scanned_roots:
        root = ROOT / relative_root
        paths = [root] if root.is_file() else root.rglob("*")
        for path in paths:
            if not path.is_file() or "__pycache__" in path.parts:
                continue
            try:
                text = path.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                continue
            matches = [marker for marker in forbidden if marker in text]
            if matches:
                offenders.append((path.relative_to(ROOT).as_posix(), matches))
    assert not offenders, offenders


def test_requirements_pin_every_runtime_dependency():
    lines = (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
    packages = [line.strip() for line in lines if line.strip() and not line.startswith(("#", "--"))]
    unpinned = [line for line in packages if "==" not in line]
    assert packages
    assert not unpinned, unpinned
