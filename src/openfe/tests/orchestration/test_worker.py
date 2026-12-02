from pathlib import Path
from unittest import mock

import exorcist
import gufe
import networkx as nx
import pytest
from gufe.protocols.protocolunit import ProtocolUnit
from gufe.storage.externalresource import MemoryStorage

from openfe.orchestration import Worker
from openfe.orchestration.exorcist_utils import setup_task_campaign
from openfe.storage.warehouse import FileSystemWarehouse, WarehouseBaseClass, WarehouseStores


def _get_result_store_files(warehouse: FileSystemWarehouse) -> set[str]:
    result_root = Path(warehouse.result_store.root_dir)
    return {str(path.relative_to(result_root)) for path in result_root.rglob("*") if path.is_file()}


def _contains_protocol_unit(value) -> bool:
    if isinstance(value, ProtocolUnit):
        return True
    if isinstance(value, dict):
        return any(_contains_protocol_unit(item) for item in value.values())
    if isinstance(value, list):
        return any(_contains_protocol_unit(item) for item in value)
    return False


class _ToyProtocolUnit(ProtocolUnit):
    @staticmethod
    def _execute(ctx, **inputs) -> dict[str, int]:
        increment = inputs["increment"]
        upstream = inputs.get("upstream")
        base = 0 if upstream is None else upstream.outputs["value"]
        return {"value": base + increment}


class _FileWritingUnit(ProtocolUnit):
    @staticmethod
    def _execute(ctx, **inputs) -> dict[str, str]:
        shared_file = ctx.shared / "simulation.nc"
        shared_file.parent.mkdir(parents=True, exist_ok=True)
        shared_file.write_text("unit output", encoding="utf-8")
        return {"shared_file": str(shared_file)}


@pytest.fixture
def worker_with_empty_db(tmp_path) -> Worker:
    warehouse_root = tmp_path / "warehouse"
    db_path = tmp_path / "tasks.db"
    warehouse = FileSystemWarehouse(warehouse_root)
    _ = exorcist.TaskStatusDB.from_filename(db_path)
    worker = Worker(warehouse=warehouse, task_db_path=db_path)
    return worker


@pytest.fixture
def worker_with_real_db(tmp_path, dummy_abfe_transformation) -> Worker:
    warehouse_root = tmp_path / "warehouse"
    db_path = tmp_path / "tasks.db"
    network = gufe.AlchemicalNetwork([dummy_abfe_transformation])
    db, warehouse = setup_task_campaign(network, warehouse_root, db_path=db_path)
    worker = Worker(warehouse=warehouse, task_db_path=db_path)
    return worker


@pytest.fixture
def worker_with_executable_unit(tmp_path, dummy_abfe_transformation):
    warehouse_root = tmp_path / "warehouse"
    db_path = tmp_path / "tasks.db"
    warehouse = FileSystemWarehouse(warehouse_root)

    def _get_dependency_free_unit(dummy_abfe_transformation):
        for unit in dummy_abfe_transformation.create().protocol_units:
            if not _contains_protocol_unit(unit.inputs):
                return unit
        raise ValueError("No dependency-free protocol unit found for execution test setup.")

    unit = _get_dependency_free_unit(dummy_abfe_transformation)
    warehouse.store_task(unit)

    taskid = unit.key
    task_graph = nx.DiGraph()
    task_graph.add_node(taskid)

    db = exorcist.TaskStatusDB.from_filename(db_path)
    db.add_task_network(task_graph, max_tries=1)

    worker = Worker(warehouse=warehouse, task_db_path=db_path)
    return worker, warehouse, db, unit


def test_execute_unit_stores_real_result(worker_with_executable_unit, tmp_path):
    "Tests that all the expected files are created when a unit is successfully executed."

    worker, warehouse, db, _ = worker_with_executable_unit
    before = _get_result_store_files(warehouse)
    execution = worker.execute_unit(scratch=tmp_path / "scratch")
    assert execution is not None
    taskid, protocol_unit_result = execution

    after = _get_result_store_files(warehouse)
    assert len(after) > len(before)
    assert warehouse.result_store.exists(protocol_unit_result.key)

    # TODO: this should be easier to access
    assert (warehouse.shared_store.root_dir / "protocol_unit_results" / taskid).exists()
    assert (warehouse.shared_store.root_dir / "task_workdirs" / taskid).exists()
    rows = list(db.get_all_tasks())
    status_by_taskid = {row.taskid: row.status for row in rows}

    assert status_by_taskid[taskid] == exorcist.TaskStatus.COMPLETED.value


def test_execute_unit_catch_invalid_scratch_up_front(worker_with_executable_unit, tmp_path):
    worker, warehouse, db, _ = worker_with_executable_unit
    before = _get_result_store_files(warehouse)

    with pytest.raises(FileNotFoundError, match="not/a/path"):
        execution = worker.execute_unit(scratch="not/a/path/")

    rows = list(db.get_all_tasks())
    assert {row.status for row in rows} == {exorcist.TaskStatus.AVAILABLE.value}


def test_execute_unit_propagates_execute_error_without_store(worker_with_executable_unit, tmp_path):
    worker, warehouse, db, unit = worker_with_executable_unit
    before = _get_result_store_files(warehouse)
    taskid = list(db.get_all_tasks())[0].taskid

    with mock.patch.object(
        type(unit),
        "execute",
        autospec=True,
        side_effect=RuntimeError("unit execution failed"),
    ):
        with pytest.raises(RuntimeError, match="unit execution failed"):
            worker.execute_unit(scratch=tmp_path / "scratch")

    after = _get_result_store_files(warehouse)
    assert after == before

    # TODO: this should be easier to access
    assert (warehouse.shared_store.root_dir / "task_workdirs" / taskid).exists()
    assert not (warehouse.shared_store.root_dir / "protocol_unit_results" / taskid).exists()

    rows = list(db.get_all_tasks())
    status_by_taskid = {row.taskid: row.status for row in rows}
    assert status_by_taskid[taskid] == exorcist.TaskStatus.TOO_MANY_RETRIES.value


def test_execute_unit_cannot_store_results_failure(worker_with_executable_unit, tmp_path):
    """If the results tokenizable cannot be stored, the task should fail,
    and the results should not be written to `shared/`.  # TODO: flip this behavior
    """
    worker, warehouse, db, unit = worker_with_executable_unit
    before = _get_result_store_files(warehouse)
    taskid = list(db.get_all_tasks())[0].taskid

    with mock.patch.object(
        WarehouseBaseClass,
        "store_results_tokenizable",
        autospec=True,
        side_effect=RuntimeError("unable to write"),
    ):
        with pytest.raises(RuntimeError, match="unable to write"):
            worker.execute_unit(scratch=tmp_path / "scratch")

    # task should be marked as failed
    rows = list(db.get_all_tasks())
    status_by_taskid = {row.taskid: row.status for row in rows}
    assert status_by_taskid[taskid] == exorcist.TaskStatus.TOO_MANY_RETRIES.value

    # result tokenizable should _not_ be stored
    after = _get_result_store_files(warehouse)
    assert after == before

    # unit results should not be in `shared/` store
    # TODO: this should be easier to access
    assert (warehouse.shared_store.root_dir / "task_workdirs" / taskid).exists()
    assert not (warehouse.shared_store.root_dir / "protocol_unit_results" / taskid).exists()


def test_execute_unit_cannot_store_shared_results_failure(worker_with_executable_unit, tmp_path):
    """If the results cannot be written to `shared/`, the task should fail,
    and the result tokenizable should still be written.
    """
    worker, warehouse, db, unit = worker_with_executable_unit
    before = _get_result_store_files(warehouse)
    taskid = list(db.get_all_tasks())[0].taskid

    with mock.patch.object(
        Worker,
        "_store_result_index",
        autospec=True,
        side_effect=RuntimeError("unable to write"),
    ):
        with pytest.raises(RuntimeError, match="unable to write"):
            worker.execute_unit(scratch=tmp_path / "scratch")

    # task should be marked as failed
    rows = list(db.get_all_tasks())
    status_by_taskid = {row.taskid: row.status for row in rows}
    assert status_by_taskid[taskid] == exorcist.TaskStatus.TOO_MANY_RETRIES.value

    # result tokenizable should _not_ be stored
    after = _get_result_store_files(warehouse)
    assert len(after) - len(before) == 1

    # # unit results should not be in `shared/` store
    # TODO: this should be easier to access
    assert (warehouse.shared_store.root_dir / "task_workdirs" / taskid).exists()
    assert not (warehouse.shared_store.root_dir / "protocol_unit_results" / taskid).exists()


def test_checkout_task_returns_none_when_no_available_tasks(worker_with_empty_db, tmp_path):
    db, taskid = worker_with_empty_db._checkout_task()
    assert isinstance(db, exorcist.TaskStatusDB)
    assert taskid is None


def test_execute_unit_returns_none_when_no_available_tasks(worker_with_empty_db, tmp_path):
    assert worker_with_empty_db.execute_unit(scratch=tmp_path / "scratch") is None


def test_execute_unit_resolves_dependency_results(tmp_path):
    warehouse_root = tmp_path / "warehouse"
    db_path = tmp_path / "tasks.db"
    warehouse = FileSystemWarehouse(warehouse_root)

    first_unit = _ToyProtocolUnit(name="first", increment=1)
    second_unit = _ToyProtocolUnit(name="second", upstream=first_unit, increment=2)

    warehouse.store_task(first_unit)
    warehouse.store_task(second_unit)

    first_taskid = first_unit.key
    second_taskid = second_unit.key

    task_graph = nx.DiGraph()
    task_graph.add_edge(first_taskid, second_taskid)

    db = exorcist.TaskStatusDB.from_filename(db_path)
    db.add_task_network(task_graph, max_tries=1)

    worker = Worker(warehouse=warehouse, task_db_path=db_path)

    first_execution = worker.execute_unit(scratch=tmp_path / "scratch")
    second_execution = worker.execute_unit(scratch=tmp_path / "scratch")

    assert first_execution is not None
    assert first_execution[0] == first_taskid
    assert second_execution is not None
    assert second_execution[0] == second_taskid
    assert second_execution[1].outputs["value"] == 3

    status_by_taskid = {row.taskid: row.status for row in db.get_all_tasks()}
    assert status_by_taskid[first_taskid] == exorcist.TaskStatus.COMPLETED.value
    assert status_by_taskid[second_taskid] == exorcist.TaskStatus.COMPLETED.value


def test_execute_unit_marks_missing_dependency_as_failed(tmp_path):
    warehouse_root = tmp_path / "warehouse"
    db_path = tmp_path / "tasks.db"
    warehouse = FileSystemWarehouse(str(warehouse_root))

    missing_upstream = _ToyProtocolUnit(name="missing", increment=1)
    dependent_unit = _ToyProtocolUnit(name="dependent", upstream=missing_upstream, increment=2)
    warehouse.store_task(dependent_unit)

    taskid = dependent_unit.key
    task_graph = nx.DiGraph()
    task_graph.add_node(taskid)

    db = exorcist.TaskStatusDB.from_filename(db_path)
    db.add_task_network(task_graph, max_tries=1)

    worker = Worker(warehouse=warehouse, task_db_path=db_path)

    with pytest.raises(RuntimeError, match="Missing ProtocolUnitResult"):
        worker.execute_unit(scratch=tmp_path / "scratch")

    status_by_taskid = {row.taskid: row.status for row in db.get_all_tasks()}
    assert status_by_taskid[taskid] == exorcist.TaskStatus.TOO_MANY_RETRIES.value


def test_execute_unit_uses_isolated_shared_workspace_per_task(tmp_path):
    warehouse_root = tmp_path / "warehouse"
    db_path = tmp_path / "tasks.db"
    warehouse = FileSystemWarehouse(str(warehouse_root))

    first_unit = _FileWritingUnit(name="first")
    second_unit = _FileWritingUnit(name="second")

    warehouse.store_task(first_unit)
    warehouse.store_task(second_unit)

    first_taskid = first_unit.key
    second_taskid = second_unit.key

    task_graph = nx.DiGraph()
    task_graph.add_node(first_taskid)
    task_graph.add_node(second_taskid)

    db = exorcist.TaskStatusDB.from_filename(db_path)
    db.add_task_network(task_graph, max_tries=1)

    worker = Worker(warehouse=warehouse, task_db_path=db_path)

    first_execution = worker.execute_unit(scratch=tmp_path / "scratch")
    second_execution = worker.execute_unit(scratch=tmp_path / "scratch")

    assert first_execution is not None
    assert second_execution is not None

    first_path = Path(first_execution[1].outputs["shared_file"])
    second_path = Path(second_execution[1].outputs["shared_file"])

    assert first_path != second_path
    assert first_path.name == "simulation.nc"
    assert second_path.name == "simulation.nc"
    assert first_path.parent != second_path.parent


def test_invalid_warehouse_type():
    memory_stores = WarehouseStores(
        setup=MemoryStorage(),
        results=MemoryStorage(),
        shared=MemoryStorage(),
        tasks=MemoryStorage(),
        protocol_dags=MemoryStorage(),
    )
    warehouse = WarehouseBaseClass(memory_stores, name="test_warehouse")

    with pytest.raises(TypeError, match="must be a FileSystemWarehouse"):
        worker = Worker(warehouse=warehouse, task_db_path="not_a_file.txt")
