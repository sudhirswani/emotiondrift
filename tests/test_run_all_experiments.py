from __future__ import annotations

import json
from pathlib import Path
from subprocess import CompletedProcess

import pytest

from run_all_experiments import (
    ExperimentPipelineRunner,
    PipelineStage,
)


def test_pipeline_stage_from_mapping() -> None:
    stage = PipelineStage.from_mapping(
        {
            "name": "Statistical Comparisons",
            "script": (
                "generate_statistical_comparisons.py"
            ),
            "enabled": True,
        }
    )

    assert (
        stage.name
        == "Statistical Comparisons"
    )

    assert (
        stage.script
        == Path(
            "generate_statistical_comparisons.py"
        )
    )

    assert stage.enabled is True


def test_pipeline_stage_defaults_to_enabled() -> None:
    stage = PipelineStage.from_mapping(
        {
            "name": "Generate Report",
            "script": "generate_report.py",
        }
    )

    assert stage.enabled is True


def test_pipeline_stage_requires_name() -> None:
    with pytest.raises(
        ValueError,
        match="Pipeline stage name cannot be empty",
    ):
        PipelineStage.from_mapping(
            {
                "script": "generate_report.py",
            }
        )


def test_pipeline_stage_requires_script() -> None:
    with pytest.raises(
        ValueError,
        match="Pipeline stage script cannot be empty",
    ):
        PipelineStage.from_mapping(
            {
                "name": "Generate Report",
            }
        )


def test_runner_uses_explicit_configuration(
    tmp_path: Path,
) -> None:
    stages = [
        PipelineStage(
            name="Stage One",
            script=Path("stage_one.py"),
            enabled=True,
        ),
    ]

    manifest_path = (
        tmp_path
        / "manifest.json"
    )

    runner = ExperimentPipelineRunner(
        stages=stages,
        project_root=tmp_path,
        manifest_path=manifest_path,
        stop_on_failure=False,
    )

    assert runner.stages == stages

    assert (
        runner.project_root
        == tmp_path
    )

    assert (
        runner.manifest_path
        == manifest_path
    )

    assert (
        runner.stop_on_failure
        is False
    )


def test_runner_requires_at_least_one_stage(
    tmp_path: Path,
) -> None:
    with pytest.raises(
        ValueError,
        match=(
            "At least one experiment pipeline "
            "stage is required"
        ),
    ):
        ExperimentPipelineRunner(
            stages=[],
            project_root=tmp_path,
            manifest_path=(
                tmp_path
                / "manifest.json"
            ),
        )


def test_enabled_stages_excludes_disabled_stages(
    tmp_path: Path,
) -> None:
    runner = ExperimentPipelineRunner(
        stages=[
            PipelineStage(
                name="Enabled",
                script=Path("enabled.py"),
                enabled=True,
            ),
            PipelineStage(
                name="Disabled",
                script=Path("disabled.py"),
                enabled=False,
            ),
        ],
        project_root=tmp_path,
        manifest_path=(
            tmp_path
            / "manifest.json"
        ),
    )

    assert [
        stage.name
        for stage in runner.enabled_stages()
    ] == [
        "Enabled",
    ]


def test_validate_scripts_rejects_missing_script(
    tmp_path: Path,
) -> None:
    runner = ExperimentPipelineRunner(
        stages=[
            PipelineStage(
                name="Missing Stage",
                script=Path("missing.py"),
                enabled=True,
            ),
        ],
        project_root=tmp_path,
        manifest_path=(
            tmp_path
            / "manifest.json"
        ),
    )

    with pytest.raises(
        FileNotFoundError,
        match=(
            "Experiment pipeline script "
            "was not found"
        ),
    ):
        runner.validate_scripts()


def test_validate_scripts_ignores_disabled_script(
    tmp_path: Path,
) -> None:
    existing_script = (
        tmp_path
        / "existing.py"
    )

    existing_script.write_text(
        "print('ok')\n",
        encoding="utf-8",
    )

    runner = ExperimentPipelineRunner(
        stages=[
            PipelineStage(
                name="Existing",
                script=Path("existing.py"),
                enabled=True,
            ),
            PipelineStage(
                name="Disabled Missing",
                script=Path("missing.py"),
                enabled=False,
            ),
        ],
        project_root=tmp_path,
        manifest_path=(
            tmp_path
            / "manifest.json"
        ),
    )

    runner.validate_scripts()


def test_dry_run_does_not_execute_subprocess(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    script_path = (
        tmp_path
        / "stage.py"
    )

    script_path.write_text(
        "print('stage')\n",
        encoding="utf-8",
    )

    def fail_if_called(*args, **kwargs):
        raise AssertionError(
            "Subprocess must not run during dry-run."
        )

    monkeypatch.setattr(
        "run_all_experiments.subprocess.run",
        fail_if_called,
    )

    runner = ExperimentPipelineRunner(
        stages=[
            PipelineStage(
                name="Stage",
                script=Path("stage.py"),
                enabled=True,
            ),
        ],
        project_root=tmp_path,
        manifest_path=(
            tmp_path
            / "manifest.json"
        ),
    )

    results = runner.run(
        dry_run=True
    )

    assert len(results) == 1

    assert (
        results[0]["status"]
        == "dry_run"
    )

    assert (
        results[0]["return_code"]
        is None
    )


def test_run_executes_enabled_stage(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    script_path = (
        tmp_path
        / "stage.py"
    )

    script_path.write_text(
        "print('stage')\n",
        encoding="utf-8",
    )

    captured_command: list[str] = []

    def fake_run(
        command,
        cwd,
        check,
    ):
        captured_command.extend(
            command
        )

        assert cwd == tmp_path
        assert check is False

        return CompletedProcess(
            args=command,
            returncode=0,
        )

    monkeypatch.setattr(
        "run_all_experiments.subprocess.run",
        fake_run,
    )

    runner = ExperimentPipelineRunner(
        stages=[
            PipelineStage(
                name="Stage",
                script=Path("stage.py"),
                enabled=True,
            ),
        ],
        project_root=tmp_path,
        manifest_path=(
            tmp_path
            / "manifest.json"
        ),
    )

    results = runner.run()

    assert (
        captured_command[-1]
        == str(script_path)
    )

    assert (
        results[0]["status"]
        == "completed"
    )

    assert (
        results[0]["return_code"]
        == 0
    )


def test_run_skips_disabled_stage(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    enabled_script = (
        tmp_path
        / "enabled.py"
    )

    enabled_script.write_text(
        "print('enabled')\n",
        encoding="utf-8",
    )

    commands: list[list[str]] = []

    def fake_run(
        command,
        cwd,
        check,
    ):
        commands.append(
            command
        )

        return CompletedProcess(
            args=command,
            returncode=0,
        )

    monkeypatch.setattr(
        "run_all_experiments.subprocess.run",
        fake_run,
    )

    runner = ExperimentPipelineRunner(
        stages=[
            PipelineStage(
                name="Enabled",
                script=Path("enabled.py"),
                enabled=True,
            ),
            PipelineStage(
                name="Disabled",
                script=Path("missing.py"),
                enabled=False,
            ),
        ],
        project_root=tmp_path,
        manifest_path=(
            tmp_path
            / "manifest.json"
        ),
    )

    results = runner.run()

    assert len(commands) == 1

    statuses = {
        row["stage_name"]: row["status"]
        for row in results
    }

    assert statuses == {
        "Enabled": "completed",
        "Disabled": "disabled",
    }


def test_run_stops_after_failure(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    for filename in [
        "first.py",
        "second.py",
    ]:
        (
            tmp_path
            / filename
        ).write_text(
            "print('stage')\n",
            encoding="utf-8",
        )

    calls: list[str] = []

    def fake_run(
        command,
        cwd,
        check,
    ):
        calls.append(
            Path(
                command[-1]
            ).name
        )

        return CompletedProcess(
            args=command,
            returncode=1,
        )

    monkeypatch.setattr(
        "run_all_experiments.subprocess.run",
        fake_run,
    )

    runner = ExperimentPipelineRunner(
        stages=[
            PipelineStage(
                name="First",
                script=Path("first.py"),
            ),
            PipelineStage(
                name="Second",
                script=Path("second.py"),
            ),
        ],
        project_root=tmp_path,
        manifest_path=(
            tmp_path
            / "manifest.json"
        ),
        stop_on_failure=True,
    )

    results = runner.run()

    assert calls == [
        "first.py",
    ]

    statuses = {
        row["stage_name"]: row["status"]
        for row in results
    }

    assert statuses == {
        "First": "failed",
        "Second": "not_run",
    }


def test_run_continues_after_failure_when_configured(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    for filename in [
        "first.py",
        "second.py",
    ]:
        (
            tmp_path
            / filename
        ).write_text(
            "print('stage')\n",
            encoding="utf-8",
        )

    return_codes = iter(
        [
            1,
            0,
        ]
    )

    def fake_run(
        command,
        cwd,
        check,
    ):
        return CompletedProcess(
            args=command,
            returncode=next(
                return_codes
            ),
        )

    monkeypatch.setattr(
        "run_all_experiments.subprocess.run",
        fake_run,
    )

    runner = ExperimentPipelineRunner(
        stages=[
            PipelineStage(
                name="First",
                script=Path("first.py"),
            ),
            PipelineStage(
                name="Second",
                script=Path("second.py"),
            ),
        ],
        project_root=tmp_path,
        manifest_path=(
            tmp_path
            / "manifest.json"
        ),
        stop_on_failure=False,
    )

    results = runner.run()

    assert [
        row["status"]
        for row in results
    ] == [
        "failed",
        "completed",
    ]


def test_run_writes_manifest(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    script_path = (
        tmp_path
        / "stage.py"
    )

    script_path.write_text(
        "print('stage')\n",
        encoding="utf-8",
    )

    def fake_run(
        command,
        cwd,
        check,
    ):
        return CompletedProcess(
            args=command,
            returncode=0,
        )

    monkeypatch.setattr(
        "run_all_experiments.subprocess.run",
        fake_run,
    )

    manifest_path = (
        tmp_path
        / "reports"
        / "pipeline_manifest.json"
    )

    runner = ExperimentPipelineRunner(
        stages=[
            PipelineStage(
                name="Stage",
                script=Path("stage.py"),
            ),
        ],
        project_root=tmp_path,
        manifest_path=manifest_path,
    )

    runner.run()

    assert manifest_path.exists()

    manifest = json.loads(
        manifest_path.read_text(
            encoding="utf-8"
        )
    )

    assert (
        manifest["overall_status"]
        == "completed"
    )

    assert len(
        manifest["stages"]
    ) == 1

    assert (
        manifest["stages"][0]["stage_name"]
        == "Stage"
    )


def test_manifest_reports_failure(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    script_path = (
        tmp_path
        / "stage.py"
    )

    script_path.write_text(
        "print('stage')\n",
        encoding="utf-8",
    )

    def fake_run(
        command,
        cwd,
        check,
    ):
        return CompletedProcess(
            args=command,
            returncode=1,
        )

    monkeypatch.setattr(
        "run_all_experiments.subprocess.run",
        fake_run,
    )

    manifest_path = (
        tmp_path
        / "manifest.json"
    )

    runner = ExperimentPipelineRunner(
        stages=[
            PipelineStage(
                name="Stage",
                script=Path("stage.py"),
            ),
        ],
        project_root=tmp_path,
        manifest_path=manifest_path,
    )

    runner.run()

    manifest = json.loads(
        manifest_path.read_text(
            encoding="utf-8"
        )
    )

    assert (
        manifest["overall_status"]
        == "failed"
    )


def test_from_config_rejects_missing_stages(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_config_get(
        key: str,
        default=None,
    ):
        return default

    monkeypatch.setattr(
        "run_all_experiments.Config.get",
        fake_config_get,
    )

    with pytest.raises(
        ValueError,
        match=(
            "No experiment pipeline stages "
            "are configured"
        ),
    ):
        ExperimentPipelineRunner.from_config()