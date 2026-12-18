# Copyright (c) 2026 NVIDIA CORPORATION
# SPDX-License-Identifier: MIT
"""Trusted external converter loading, isolation and source fingerprint checks."""

import hashlib
import json
import sys
from types import SimpleNamespace

import pytest


@pytest.fixture(autouse=True)
def isolate_helper_pins(monkeypatch):
    """Synthetic converters must not inherit the installed converter's pins."""
    monkeypatch.delenv("OPENFE_CUPO_HELPERS_SHA256", raising=False)


def test_converter_hash_mismatch_is_rejected(tmp_path, monkeypatch):
    from openfe.protocols.openmm_utils.cupo_backend import load_converter

    (tmp_path / "data").mkdir()
    (tmp_path / "data/tyk2_alchemical.py").write_text('raise AssertionError("must not execute")')
    monkeypatch.setenv("OPENFE_CUPO_SOURCE", str(tmp_path))
    monkeypatch.setenv("OPENFE_CUPO_CONVERTER_SHA256", "incorrect")
    with pytest.raises(RuntimeError, match="SHA256"):
        load_converter()


@pytest.mark.parametrize("fingerprint", [None, ""])
def test_converter_requires_fingerprint_before_execution(tmp_path, monkeypatch, fingerprint):
    from openfe.protocols.openmm_utils.cupo_backend import load_converter

    (tmp_path / "data").mkdir()
    (tmp_path / "data/tyk2_alchemical.py").write_text('raise AssertionError("must not execute")')
    monkeypatch.setenv("OPENFE_CUPO_SOURCE", str(tmp_path))
    if fingerprint is None:
        monkeypatch.delenv("OPENFE_CUPO_CONVERTER_SHA256", raising=False)
    else:
        monkeypatch.setenv("OPENFE_CUPO_CONVERTER_SHA256", fingerprint)
    with pytest.raises(RuntimeError, match="CONVERTER_SHA256"):
        load_converter()


def test_converter_loads_verified_source_and_rechecks_changes(tmp_path, monkeypatch):
    from openfe.protocols.openmm_utils.cupo_backend import load_converter

    (tmp_path / "data").mkdir()
    path = tmp_path / "data/tyk2_alchemical.py"
    path.write_text("VERIFIED_TEST_VALUE = 42")
    monkeypatch.setenv("OPENFE_CUPO_SOURCE", str(tmp_path))
    expected = hashlib.sha256(path.read_bytes()).hexdigest()
    monkeypatch.setenv("OPENFE_CUPO_CONVERTER_SHA256", expected)
    module, metadata = load_converter()
    assert module.VERIFIED_TEST_VALUE == 42
    assert metadata["sha256"] == expected
    assert load_converter()[0] is module
    path.write_text('raise AssertionError("modified source must not execute")')
    with pytest.raises(RuntimeError, match="SHA256"):
        load_converter()


def pin_test_helpers(monkeypatch, source):
    benchmark = source / "plugins/openmm/python/nv_openmm_plugin/_benchmark_systems.py"
    if not benchmark.exists():
        benchmark.parent.mkdir(parents=True, exist_ok=True)
        benchmark.write_text("# Synthetic benchmark helper.\n")
    paths = ("data/datasets.py", "plugins/openmm/python/nv_openmm_plugin/_benchmark_systems.py")
    monkeypatch.setenv(
        "OPENFE_CUPO_HELPERS_SHA256",
        json.dumps(
            {
                name: hashlib.sha256((source / name).read_bytes()).hexdigest()
                for name in paths
                if (source / name).is_file()
            }
        ),
    )


def test_converter_relative_imports_are_source_scoped(tmp_path, monkeypatch):
    """Public converter relative imports must not reuse another checkout."""
    from openfe.protocols.openmm_utils.cupo_backend import load_converter

    text = "from .datasets import VALUE\n"
    monkeypatch.setenv("OPENFE_CUPO_CONVERTER_SHA256", hashlib.sha256(text.encode()).hexdigest())
    modules = []
    sentinel = SimpleNamespace(VALUE=-1)
    monkeypatch.setitem(sys.modules, "_cupo_data_benchmark_systems", sentinel)
    for value in (11, 22, 11):
        source = tmp_path / str(value)
        (source / "data").mkdir(parents=True, exist_ok=True)
        (source / "data/tyk2_alchemical.py").write_text(text)
        (source / "data/datasets.py").write_text(
            "import sys, types\n"
            "helper = sys.modules.setdefault('_cupo_data_benchmark_systems', "
            f"types.SimpleNamespace(VALUE={value}))\n"
            "VALUE = helper.VALUE\n"
        )
        monkeypatch.setenv("OPENFE_CUPO_SOURCE", str(source))
        pin_test_helpers(monkeypatch, source)
        benchmark = source / "plugins/openmm/python/nv_openmm_plugin/_benchmark_systems.py"
        benchmark.write_text(f"VALUE = {value}\n")
        pin_test_helpers(monkeypatch, source)
        module, metadata = load_converter()
        modules.append(module)
        assert module.VALUE == value
        assert sys.modules["_cupo_data_benchmark_systems"] is sentinel
        assert (
            metadata["helpers"]["data/datasets.py"]
            == hashlib.sha256((source / "data/datasets.py").read_bytes()).hexdigest()
        )
        assert load_converter()[0] is module
    assert modules[0] is not modules[1]
    assert modules[0] is modules[2]


def test_converter_helper_change_and_failed_import_are_not_cached(tmp_path, monkeypatch):
    from openfe.protocols.openmm_utils.cupo_backend import load_converter

    directory = tmp_path / "data"
    directory.mkdir()
    text = "from .datasets import VALUE\n"
    (directory / "tyk2_alchemical.py").write_text(text)
    helper = directory / "datasets.py"
    helper.write_text('raise RuntimeError("helper failure")\n')
    monkeypatch.setenv("OPENFE_CUPO_SOURCE", str(tmp_path))
    monkeypatch.setenv("OPENFE_CUPO_CONVERTER_SHA256", hashlib.sha256(text.encode()).hexdigest())
    sentinel = object()
    monkeypatch.setitem(sys.modules, "_cupo_data_benchmark_systems", sentinel)
    pin_test_helpers(monkeypatch, tmp_path)
    with pytest.raises(RuntimeError, match="helper failure"):
        load_converter()
    assert sys.modules["_cupo_data_benchmark_systems"] is sentinel
    helper.write_text("VALUE = 123\n")
    pin_test_helpers(monkeypatch, tmp_path)
    first, first_metadata = load_converter()
    assert first.VALUE == 123
    helper.write_text("VALUE = 456789\n")
    pin_test_helpers(monkeypatch, tmp_path)
    second, second_metadata = load_converter()
    assert second.VALUE == 456789
    assert first is not second
    assert first_metadata["helpers"] != second_metadata["helpers"]
    assert sys.modules["_cupo_data_benchmark_systems"] is sentinel


@pytest.mark.parametrize("changed_module", ["converter", "datasets", "benchmark"])
def test_converter_executes_hashed_bytes_despite_stale_pyc(tmp_path, monkeypatch, changed_module):
    """Equal-size/mtime source replacements must execute the newly pinned bytes."""
    import os
    import py_compile

    from openfe.protocols.openmm_utils.cupo_backend import load_converter

    data = tmp_path / "data"
    data.mkdir()
    plugin = tmp_path / "plugins/openmm/python/nv_openmm_plugin"
    plugin.mkdir(parents=True)
    files = {
        "converter": data / "tyk2_alchemical.py",
        "datasets": data / "datasets.py",
        "benchmark": plugin / "_benchmark_systems.py",
    }
    text = {
        "converter": "from .datasets import VALUE\n",
        "datasets": "import sys\nVALUE = sys.modules['_cupo_data_benchmark_systems'].VALUE\n",
        "benchmark": "VALUE = 0\n",
    }
    if changed_module == "converter":
        text["converter"] += "VALUE += 111\n"
    else:
        text[changed_module] = "VALUE = 111\n"
    for key, path in files.items():
        path.write_text(text[key])
        os.utime(path, (1700000000, 1700000000))
        py_compile.compile(str(path), doraise=True)
    monkeypatch.setenv("OPENFE_CUPO_SOURCE", str(tmp_path))
    monkeypatch.setenv(
        "OPENFE_CUPO_CONVERTER_SHA256", hashlib.sha256(files["converter"].read_bytes()).hexdigest()
    )
    sentinel = object()
    monkeypatch.setitem(sys.modules, "_cupo_data_benchmark_systems", sentinel)
    pin_test_helpers(monkeypatch, tmp_path)
    first, first_metadata = load_converter()
    assert first.VALUE == 111
    changed = files[changed_module]
    changed.write_text(text[changed_module].replace("111", "222"))
    os.utime(changed, (1700000000, 1700000000))
    monkeypatch.setenv(
        "OPENFE_CUPO_CONVERTER_SHA256", hashlib.sha256(files["converter"].read_bytes()).hexdigest()
    )
    pin_test_helpers(monkeypatch, tmp_path)
    second, second_metadata = load_converter()
    assert second.VALUE == 222
    assert first is not second
    assert first_metadata != second_metadata
    assert sys.modules["_cupo_data_benchmark_systems"] is sentinel


@pytest.mark.parametrize("manifest", [None, "{}", "[]", "not json"])
def test_converter_rejects_missing_or_invalid_helper_pins_before_execution(
    tmp_path, monkeypatch, manifest
):
    from openfe.protocols.openmm_utils.cupo_backend import load_converter

    data = tmp_path / "data"
    data.mkdir()
    converter = data / "tyk2_alchemical.py"
    converter.write_text("from .datasets import VALUE\n")
    (data / "datasets.py").write_text("raise AssertionError('must not execute')\n")
    monkeypatch.setenv("OPENFE_CUPO_SOURCE", str(tmp_path))
    monkeypatch.setenv(
        "OPENFE_CUPO_CONVERTER_SHA256", hashlib.sha256(converter.read_bytes()).hexdigest()
    )
    pin_test_helpers(monkeypatch, tmp_path)
    if manifest is None:
        monkeypatch.delenv("OPENFE_CUPO_HELPERS_SHA256", raising=False)
    else:
        monkeypatch.setenv("OPENFE_CUPO_HELPERS_SHA256", manifest)
    with pytest.raises(RuntimeError, match="helper|HELPERS"):
        load_converter()


@pytest.mark.parametrize(
    "helper_name",
    ["data/datasets.py", "plugins/openmm/python/nv_openmm_plugin/_benchmark_systems.py"],
)
def test_converter_rejects_changed_helpers_even_after_success(tmp_path, monkeypatch, helper_name):
    from openfe.protocols.openmm_utils.cupo_backend import load_converter

    data = tmp_path / "data"
    data.mkdir()
    converter = data / "tyk2_alchemical.py"
    converter.write_text("from .datasets import VALUE\n")
    for name in (
        "data/datasets.py",
        "plugins/openmm/python/nv_openmm_plugin/_benchmark_systems.py",
    ):
        helper = tmp_path / name
        helper.parent.mkdir(parents=True, exist_ok=True)
        helper.write_text("VALUE = 1\n")
    monkeypatch.setenv("OPENFE_CUPO_SOURCE", str(tmp_path))
    monkeypatch.setenv(
        "OPENFE_CUPO_CONVERTER_SHA256", hashlib.sha256(converter.read_bytes()).hexdigest()
    )
    pin_test_helpers(monkeypatch, tmp_path)
    assert load_converter()[0].VALUE == 1
    (tmp_path / helper_name).write_text("raise AssertionError('must not execute')\n")
    with pytest.raises(RuntimeError, match="helper SHA256"):
        load_converter()


def test_converter_does_not_import_unpinned_relative_modules(tmp_path, monkeypatch):
    from openfe.protocols.openmm_utils.cupo_backend import load_converter

    data = tmp_path / "data"
    data.mkdir()
    converter = data / "tyk2_alchemical.py"
    converter.write_text("from .rogue import VALUE\n")
    (data / "rogue.py").write_text("raise AssertionError('must not execute')\n")
    monkeypatch.setenv("OPENFE_CUPO_SOURCE", str(tmp_path))
    monkeypatch.setenv(
        "OPENFE_CUPO_CONVERTER_SHA256", hashlib.sha256(converter.read_bytes()).hexdigest()
    )
    monkeypatch.delenv("OPENFE_CUPO_HELPERS_SHA256", raising=False)
    with pytest.raises(ModuleNotFoundError, match="rogue"):
        load_converter()


@pytest.mark.parametrize(
    "missing", ["data/datasets.py", "plugins/openmm/python/nv_openmm_plugin/_benchmark_systems.py"]
)
def test_converter_requires_all_helper_files_before_execution(tmp_path, monkeypatch, missing):
    from openfe.protocols.openmm_utils.cupo_backend import load_converter

    data = tmp_path / "data"
    data.mkdir()
    converter = data / "tyk2_alchemical.py"
    converter.write_text("from .datasets import VALUE\n")
    (data / "datasets.py").write_text("raise AssertionError('must not execute')\n")
    monkeypatch.setenv("OPENFE_CUPO_SOURCE", str(tmp_path))
    monkeypatch.setenv(
        "OPENFE_CUPO_CONVERTER_SHA256", hashlib.sha256(converter.read_bytes()).hexdigest()
    )
    pin_test_helpers(monkeypatch, tmp_path)
    (tmp_path / missing).unlink()
    with pytest.raises(RuntimeError, match="requires helper source"):
        load_converter()


@pytest.mark.parametrize("exception_name", ["KeyboardInterrupt", "SystemExit"])
@pytest.mark.parametrize("interrupted_module", ["converter", "datasets", "benchmark"])
def test_interrupted_converter_import_is_not_cached(
    tmp_path, monkeypatch, exception_name, interrupted_module
):
    from openfe.protocols.openmm_utils.cupo_backend import load_converter

    files = {
        "converter": tmp_path / "data/tyk2_alchemical.py",
        "datasets": tmp_path / "data/datasets.py",
        "benchmark": tmp_path / "plugins/openmm/python/nv_openmm_plugin/_benchmark_systems.py",
    }
    bodies = {
        "converter": "from .datasets import VALUE\n",
        "datasets": "import sys\nVALUE = sys.modules['_cupo_data_benchmark_systems'].VALUE\n",
        "benchmark": "VALUE = 123\n",
    }
    interruption = (
        "import sys\n"
        "if not sys._cupo_test_ran:\n"
        "    sys._cupo_test_ran = True\n"
        f"    raise {exception_name}('interrupted import')\n"
    )
    for name, path in files.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text((interruption if name == interrupted_module else "") + bodies[name])
    monkeypatch.setattr(sys, "_cupo_test_ran", False, raising=False)
    sentinel = object()
    monkeypatch.setitem(sys.modules, "_cupo_data_benchmark_systems", sentinel)
    monkeypatch.setenv("OPENFE_CUPO_SOURCE", str(tmp_path))
    monkeypatch.setenv(
        "OPENFE_CUPO_CONVERTER_SHA256", hashlib.sha256(files["converter"].read_bytes()).hexdigest()
    )
    pin_test_helpers(monkeypatch, tmp_path)
    before = {name for name in sys.modules if name.startswith("_openfe_cupo_source_")}
    exception_type = KeyboardInterrupt if exception_name == "KeyboardInterrupt" else SystemExit
    with pytest.raises(exception_type, match="interrupted import"):
        load_converter()
    after = {name for name in sys.modules if name.startswith("_openfe_cupo_source_")}
    assert after == before
    assert sys.modules["_cupo_data_benchmark_systems"] is sentinel
    assert load_converter()[0].VALUE == 123
    assert sys.modules["_cupo_data_benchmark_systems"] is sentinel


def test_missing_module_spec_cleans_private_import_namespace(tmp_path, monkeypatch):
    from openfe.protocols.openmm_utils import cupo_backend

    converter = tmp_path / "data/tyk2_alchemical.py"
    converter.parent.mkdir()
    converter.write_text("VALUE = 123\n")
    monkeypatch.setenv("OPENFE_CUPO_SOURCE", str(tmp_path))
    monkeypatch.setenv(
        "OPENFE_CUPO_CONVERTER_SHA256", hashlib.sha256(converter.read_bytes()).hexdigest()
    )
    monkeypatch.setattr(cupo_backend.importlib.util, "spec_from_file_location", lambda *args: None)
    before = {name for name in sys.modules if name.startswith("_openfe_cupo_source_")}
    with pytest.raises(AssertionError, match="Could not create cuPO module spec"):
        cupo_backend.load_converter()
    assert {name for name in sys.modules if name.startswith("_openfe_cupo_source_")} == before
