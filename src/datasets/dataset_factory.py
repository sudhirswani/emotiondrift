from src.datasets.abcd_loader import ABCDLoader
from src.datasets.multiwoz_loader import MultiWOZLoader
from src.datasets.taskmaster_loader import TaskmasterLoader


class DatasetFactory:

    @staticmethod
    def create(
        name: str,
        dataset_path: str,
        taskmaster_versions: list[str] | None = None,
    ):
        normalized_name = name.strip().lower()

        if normalized_name == "abcd":
            return ABCDLoader(dataset_path)

        if normalized_name in {
            "multiwoz",
            "multiwoz24",
            "multiwoz2.4",
        }:
            return MultiWOZLoader(dataset_path)

        if normalized_name in {
            "taskmaster",
            "tm",
            "tm1",
            "tm2",
            "tm3",
            "tm4",
        }:
            return TaskmasterLoader(
                dataset_path=dataset_path,
                versions=taskmaster_versions,
            )

        raise ValueError(
            f"Unsupported dataset: {name}. "
            "Supported datasets: abcd, multiwoz24, taskmaster."
        )