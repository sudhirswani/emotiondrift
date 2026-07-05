from pathlib import Path
import yaml


class Config:

    _config = None

    @classmethod
    def load(cls, config_path=None):

        if cls._config is None:

            if config_path is None:
                project_root = Path(__file__).resolve().parents[2]
                config_path = project_root / "configs" / "config.yaml"

            with open(config_path, "r", encoding="utf-8") as f:
                cls._config = yaml.safe_load(f)

            project_root = Path(__file__).resolve().parents[2]

            for key, value in cls._config.get("paths", {}).items():
                cls._config["paths"][key] = project_root / value

        return cls._config

    @classmethod
    def get(cls, key, default=None):
        """
        Retrieve nested config values using dot notation.

        Example:
            Config.get("emotion_model.model_name")
        """

        config = cls.load()

        for part in key.split("."):
            if isinstance(config, dict):
                config = config.get(part)
            else:
                return default

            if config is None:
                return default

        return config