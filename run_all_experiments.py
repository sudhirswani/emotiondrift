from __future__ import annotations

import argparse
import json
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import Any

from src.utils.config import Config
from src.utils.logger import Logger


logger = Logger.get_logger(__name__)


@dataclass(frozen=True)
class PipelineStage:
    """
    Describe one executable stage in the experiment pipeline.

    Attributes
    ----------
    name:
        Human-readable stage name used in logs and manifests.

    script:
        Python script path relative to the project root, unless an
        absolute path is supplied.

    enabled:
        Whether the stage should be executed.
    """

    name: str
    script: Path
    enabled: bool = True

    @classmethod
    def from_mapping(
        cls,
        settings: dict[str, Any],
    ) -> PipelineStage:
        """
        Build a pipeline stage from configuration data.
        """

        name = str(
            settings.get(
                "name",
                "",
            )
        ).strip()

        if not name:
            raise ValueError(
                "Pipeline stage name cannot be empty."
            )

        script_value = str(
            settings.get(
                "script",
                "",
            )
        ).strip()

        if not script_value:
            raise ValueError(
                "Pipeline stage script cannot be empty."
            )

        enabled = bool(
            settings.get(
                "enabled",
                True,
            )
        )

        return cls(
            name=name,
            script=Path(
                script_value
            ),
            enabled=enabled,
        )


class ExperimentPipelineRunner:
    """
    Execute the complete research experiment workflow.

    This class is intentionally a thin orchestration layer. It does
    not duplicate training, evaluation, reporting or analysis logic.
    Each configured stage is executed through its existing Python
    entry-point script.

    The runner:

    - executes enabled stages sequentially;
    - uses the active Python interpreter;
    - validates configured scripts before execution;
    - supports dry-run execution;
    - stops after failure when configured;
    - records stage status and duration;
    - writes a JSON execution manifest.
    """

    def __init__(
        self,
        stages: list[PipelineStage],
        project_root: str | Path,
        manifest_path: str | Path,
        stop_on_failure: bool = True,
    ) -> None:
        if not stages:
            raise ValueError(
                "At least one experiment pipeline "
                "stage is required."
            )

        self.stages = list(
            stages
        )

        self.project_root = Path(
            project_root
        )

        self.manifest_path = Path(
            manifest_path
        )

        self.stop_on_failure = bool(
            stop_on_failure
        )

    @classmethod
    def from_config(
        cls,
    ) -> ExperimentPipelineRunner:
        """
        Build the pipeline runner from config.yaml.
        """

        configured_stages = Config.get(
            "experiment_pipeline.stages",
            [],
        )

        if not configured_stages:
            raise ValueError(
                "No experiment pipeline stages are configured."
            )

        if not isinstance(
            configured_stages,
            list,
        ):
            raise ValueError(
                "experiment_pipeline.stages must be a list."
            )

        stages = [
            PipelineStage.from_mapping(
                dict(
                    stage_settings
                )
            )
            for stage_settings in configured_stages
        ]

        configured_project_root = Config.get(
            "experiment_pipeline.project_root",
            ".",
        )

        configured_manifest_path = Config.get(
            "experiment_pipeline.manifest_path",
            (
                "data/reports/experiment_pipeline/"
                "pipeline_manifest.json"
            ),
        )

        stop_on_failure = bool(
            Config.get(
                "experiment_pipeline.stop_on_failure",
                True,
            )
        )

        return cls(
            stages=stages,
            project_root=configured_project_root,
            manifest_path=configured_manifest_path,
            stop_on_failure=stop_on_failure,
        )

    def enabled_stages(
        self,
    ) -> list[PipelineStage]:
        """
        Return only stages enabled for execution.
        """

        return [
            stage
            for stage in self.stages
            if stage.enabled
        ]

    def resolve_script_path(
        self,
        stage: PipelineStage,
    ) -> Path:
        """
        Resolve one stage script against the project root.
        """

        if stage.script.is_absolute():
            return stage.script

        return (
            self.project_root
            / stage.script
        )

    def validate_scripts(
        self,
    ) -> None:
        """
        Verify that every enabled stage script exists.
        """

        for stage in self.enabled_stages():
            script_path = (
                self.resolve_script_path(
                    stage
                )
            )

            if not script_path.exists():
                raise FileNotFoundError(
                    "Experiment pipeline script "
                    f"was not found: {script_path}"
                )

            if not script_path.is_file():
                raise FileNotFoundError(
                    "Experiment pipeline script "
                    f"is not a file: {script_path}"
                )

    @staticmethod
    def _utc_timestamp() -> str:
        """
        Return an ISO-formatted UTC timestamp.
        """

        return datetime.now(
            timezone.utc
        ).isoformat()

    @staticmethod
    def _stage_result(
        stage: PipelineStage,
        status: str,
        script_path: Path,
        return_code: int | None = None,
        started_at: str | None = None,
        finished_at: str | None = None,
        duration_seconds: float = 0.0,
    ) -> dict[str, Any]:
        """
        Create one serializable stage execution record.
        """

        return {
            "stage_name": stage.name,
            "script": str(
                script_path
            ),
            "enabled": stage.enabled,
            "status": status,
            "return_code": return_code,
            "started_at": started_at,
            "finished_at": finished_at,
            "duration_seconds": round(
                float(
                    duration_seconds
                ),
                6,
            ),
        }

    @staticmethod
    def _overall_status(
        results: list[dict[str, Any]],
        dry_run: bool,
    ) -> str:
        """
        Calculate the overall pipeline status.
        """

        if any(
            row["status"] == "failed"
            for row in results
        ):
            return "failed"

        if dry_run:
            return "dry_run"

        return "completed"

    def write_manifest(
        self,
        results: list[dict[str, Any]],
        pipeline_started_at: str,
        pipeline_finished_at: str,
        pipeline_duration_seconds: float,
        dry_run: bool,
    ) -> Path:
        """
        Write the complete pipeline execution manifest.
        """

        self.manifest_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        manifest = {
            "overall_status": (
                self._overall_status(
                    results=results,
                    dry_run=dry_run,
                )
            ),
            "dry_run": bool(
                dry_run
            ),
            "stop_on_failure": (
                self.stop_on_failure
            ),
            "python_executable": (
                sys.executable
            ),
            "project_root": str(
                self.project_root
            ),
            "started_at": (
                pipeline_started_at
            ),
            "finished_at": (
                pipeline_finished_at
            ),
            "duration_seconds": round(
                float(
                    pipeline_duration_seconds
                ),
                6,
            ),
            "stage_count": len(
                self.stages
            ),
            "enabled_stage_count": len(
                self.enabled_stages()
            ),
            "stages": results,
        }

        self.manifest_path.write_text(
            json.dumps(
                manifest,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

        logger.info(
            "Saved experiment pipeline manifest to: %s",
            self.manifest_path,
        )

        return self.manifest_path

    def run(
        self,
        dry_run: bool = False,
    ) -> list[dict[str, Any]]:
        """
        Execute configured experiment stages.

        Parameters
        ----------
        dry_run:
            When true, validate and list stages without executing
            subprocesses.

        Returns
        -------
        list[dict[str, Any]]
            One execution record for every configured stage,
            including disabled and unexecuted stages.
        """

        logger.info("=" * 70)
        logger.info(
            "Experiment Pipeline Started"
        )
        logger.info("=" * 70)

        pipeline_started_at = (
            self._utc_timestamp()
        )

        pipeline_start_time = (
            perf_counter()
        )

        self.validate_scripts()

        results: list[
            dict[str, Any]
        ] = []

        failure_encountered = False

        for stage_number, stage in enumerate(
            self.stages,
            start=1,
        ):
            script_path = (
                self.resolve_script_path(
                    stage
                )
            )

            if not stage.enabled:
                logger.info(
                    "Stage %d/%d disabled: %s",
                    stage_number,
                    len(
                        self.stages
                    ),
                    stage.name,
                )

                results.append(
                    self._stage_result(
                        stage=stage,
                        status="disabled",
                        script_path=script_path,
                    )
                )

                continue

            if (
                failure_encountered
                and self.stop_on_failure
            ):
                logger.warning(
                    "Stage %d/%d not run after failure: %s",
                    stage_number,
                    len(
                        self.stages
                    ),
                    stage.name,
                )

                results.append(
                    self._stage_result(
                        stage=stage,
                        status="not_run",
                        script_path=script_path,
                    )
                )

                continue

            if dry_run:
                logger.info(
                    "Stage %d/%d dry run: %s -> %s",
                    stage_number,
                    len(
                        self.stages
                    ),
                    stage.name,
                    script_path,
                )

                results.append(
                    self._stage_result(
                        stage=stage,
                        status="dry_run",
                        script_path=script_path,
                    )
                )

                continue

            logger.info("-" * 70)
            logger.info(
                "Stage %d/%d started: %s",
                stage_number,
                len(
                    self.stages
                ),
                stage.name,
            )
            logger.info(
                "Script: %s",
                script_path,
            )

            stage_started_at = (
                self._utc_timestamp()
            )

            stage_start_time = (
                perf_counter()
            )

            completed_process = (
                subprocess.run(
                    [
                        sys.executable,
                        str(
                            script_path
                        ),
                    ],
                    cwd=self.project_root,
                    check=False,
                )
            )

            stage_duration = (
                perf_counter()
                - stage_start_time
            )

            stage_finished_at = (
                self._utc_timestamp()
            )

            return_code = int(
                completed_process.returncode
            )

            if return_code == 0:
                status = "completed"

                logger.info(
                    "Stage completed: %s in %.2f seconds",
                    stage.name,
                    stage_duration,
                )

            else:
                status = "failed"
                failure_encountered = True

                logger.error(
                    "Stage failed: %s "
                    "(return code %d, %.2f seconds)",
                    stage.name,
                    return_code,
                    stage_duration,
                )

            results.append(
                self._stage_result(
                    stage=stage,
                    status=status,
                    script_path=script_path,
                    return_code=return_code,
                    started_at=(
                        stage_started_at
                    ),
                    finished_at=(
                        stage_finished_at
                    ),
                    duration_seconds=(
                        stage_duration
                    ),
                )
            )

        pipeline_duration = (
            perf_counter()
            - pipeline_start_time
        )

        pipeline_finished_at = (
            self._utc_timestamp()
        )

        self.write_manifest(
            results=results,
            pipeline_started_at=(
                pipeline_started_at
            ),
            pipeline_finished_at=(
                pipeline_finished_at
            ),
            pipeline_duration_seconds=(
                pipeline_duration
            ),
            dry_run=dry_run,
        )

        overall_status = (
            self._overall_status(
                results=results,
                dry_run=dry_run,
            )
        )

        logger.info("=" * 70)
        logger.info(
            "Experiment Pipeline Finished: "
            "status=%s, duration=%.2f seconds",
            overall_status,
            pipeline_duration,
        )
        logger.info("=" * 70)

        return results


def build_argument_parser() -> argparse.ArgumentParser:
    """
    Build the command-line argument parser.
    """

    parser = argparse.ArgumentParser(
        description=(
            "Run the configured Emotion Drift "
            "experiment pipeline."
        )
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
        help=(
            "Validate and display the configured "
            "pipeline without executing scripts."
        ),
    )

    parser.add_argument(
        "--continue-on-failure",
        action="store_true",
        help=(
            "Continue executing later stages after "
            "a stage fails."
        ),
    )

    return parser


def main() -> int:
    """
    Command-line entry point.
    """

    parser = build_argument_parser()

    arguments = parser.parse_args()

    try:
        runner = (
            ExperimentPipelineRunner
            .from_config()
        )

        if arguments.continue_on_failure:
            runner.stop_on_failure = False

        results = runner.run(
            dry_run=arguments.dry_run
        )

    except (
        FileNotFoundError,
        ValueError,
        OSError,
    ) as exc:
        logger.exception(
            "Experiment pipeline failed before completion: %s",
            exc,
        )

        return 1

    if any(
        row["status"] == "failed"
        for row in results
    ):
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(
        main()
    )