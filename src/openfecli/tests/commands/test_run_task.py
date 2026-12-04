import os
import signal
from multiprocessing import Process, Pipe
from pathlib import Path
from unittest import mock

from click.testing import CliRunner

from openfecli.commands.run_task import run_task

from ..utils import assert_click_success


class _SuccessfulResult:
    def ok(self):
        return True


class _FailedResult:
    def ok(self):
        return False


class _FailedResultWithDetails:
    source_key = "HybridTopologyMultiStateSimulationUnit-deadbeef"
    exception = ("RuntimeError", ("simulation blew up",))
    traceback = 'Traceback (most recent call last):\n  File "sim.py", line 1\nRuntimeError: simulation blew up'

    def ok(self):
        return False


def test_worker_no_available_task_exits_zero():
    runner = CliRunner()
    with runner.isolated_filesystem():
        warehouse_path = Path("warehouse")
        warehouse_path.mkdir()
        taskdb_path = Path("tasks.db")
        taskdb_path.touch()

        result = runner.invoke(run_task, ["--warehouse", "warehouse", "--task-db", "tasks.db"])

        assert_click_success(result)
        assert "No available task in task graph." in result.output
        assert Path("scratch").is_dir()


def test_worker_executes_one_task_and_reports_completion():
    runner = CliRunner()
    with runner.isolated_filesystem():
        warehouse_path = Path("warehouse")
        warehouse_path.mkdir()
        taskdb_path = Path("tasks.db")
        taskdb_path.touch()

        mock_worker = mock.Mock()
        mock_worker.execute_unit.return_value = (
            "Transformation-abc:ProtocolUnit-def",
            _SuccessfulResult(),
        )

        with mock.patch("openfecli.commands.run_task._build_worker", return_value=mock_worker):
            result = runner.invoke(
                run_task,
                ["--warehouse", "warehouse", "--task-db", "tasks.db", "--scratch", "scratch"],
            )

        assert result.exit_code == 0
        assert "Completed task: Transformation-abc:ProtocolUnit-def" in result.output
        assert Path("scratch").is_dir()
        kwargs = mock_worker.execute_unit.call_args.kwargs
        assert kwargs["scratch"] == Path("scratch")


def test_worker_raises_when_result_is_failure():
    runner = CliRunner()
    with runner.isolated_filesystem():
        warehouse_path = Path("warehouse")
        warehouse_path.mkdir()
        Path("tasks.db").touch()

        mock_worker = mock.Mock()
        mock_worker.execute_unit.return_value = (
            "Transformation-abc:ProtocolUnit-def",
            _FailedResult(),
        )

        with mock.patch("openfecli.commands.run_task._build_worker", return_value=mock_worker):
            result = runner.invoke(run_task, ["--warehouse", "warehouse", "--task-db", "tasks.db"])

        assert result.exit_code == 1
        assert "returned a failure result" in result.output


def test_worker_prints_failure_result_details_when_available():
    runner = CliRunner()
    with runner.isolated_filesystem():
        warehouse_path = Path("warehouse")
        warehouse_path.mkdir()
        Path("tasks.db").touch()

        mock_worker = mock.Mock()
        mock_worker.execute_unit.return_value = (
            "Transformation-abc:ProtocolUnit-def",
            _FailedResultWithDetails(),
        )

        with mock.patch("openfecli.commands.run_task._build_worker", return_value=mock_worker):
            result = runner.invoke(run_task, ["--warehouse", "warehouse", "--task-db", "tasks.db"])

        assert result.exit_code == 1
        assert (
            "Failed unit source key: HybridTopologyMultiStateSimulationUnit-deadbeef"
            in result.output
        )
        assert "Protocol unit exception: RuntimeError: ('simulation blew up',)" in result.output
        assert "Protocol unit traceback:" in result.output


def test_worker_raises_when_execution_throws():
    runner = CliRunner()
    with runner.isolated_filesystem():
        warehouse_path = Path("warehouse")
        warehouse_path.mkdir()
        Path("tasks.db").touch()

        mock_worker = mock.Mock()
        mock_worker.execute_unit.side_effect = SystemExit("boom")

        with mock.patch("openfecli.commands.run_task._build_worker", return_value=mock_worker):
            result = runner.invoke(run_task, ["--warehouse", "warehouse", "--task-db", "tasks.db"])

        assert result.exit_code == 1
        assert "Traceback (most recent call last):" in result.output
        assert "SystemExit: boom" in result.output
        assert "Task execution failed: boom" in result.output


def _send_sigterm(*args, **kwargs):
    os.kill(os.getpid(), signal.SIGTERM)


def _test_worker_sigterm(warehouse_path, taskdb_path, conn):
    runner = CliRunner()

    mock_worker = mock.Mock()
    mock_worker.execute_unit.side_effect = _send_sigterm

    with mock.patch("openfecli.commands.run_task._build_worker", return_value=mock_worker):
        result = runner.invoke(
            run_task, ["--warehouse", str(warehouse_path), "--task-db", str(taskdb_path)]
        )

    conn.send((result.exit_code, result.output))
    conn.close()


def test_worker_raises_when_sigterm(tmp_path):
    warehouse_path = tmp_path / "warehouse"
    warehouse_path.mkdir()
    taskdb_path = tmp_path / "tasks.db"
    taskdb_path.touch()

    parent_conn, child_conn = Pipe(duplex=False)
    process = Process(target=_test_worker_sigterm, args=(warehouse_path, taskdb_path, child_conn))
    process.start()
    process.join(timeout=30)

    if process.is_alive():
        process.kill()
        raise RuntimeError("child process did not finish")

    # the child process itself should exit cleanly (-15 would mean SIGTERM killed it)
    assert process.exitcode == 0, f"child exited with {process.exitcode}"

    assert parent_conn.poll(), "child did not report a result"
    exit_code, output = parent_conn.recv()
    assert exit_code == 1
    assert "SystemExit" in output
    assert "Task execution failed" in output
