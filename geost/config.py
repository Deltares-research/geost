from __future__ import annotations

import json
from pathlib import Path

from platformdirs import user_config_dir

CONFIG_DIR = Path(user_config_dir("config", ensure_exists=True))
CONFIG_FILE = CONFIG_DIR / "column_aliases.json"


class ValidationSettings:
    """
    Settings for validation behavior.

    SKIP: If True, validation will be skipped entirely.
    VERBOSE: If True, validation errors will be printed to the console.
    DROP_INVALID: If True, invalid rows will automatically be dropped from (Geo)DataFrames.
    FLAG_INVALID: If True, invalid rows will be flagged in (Geo)DataFrames. Note: only works if DROP_INVALID is False.
    AUTO_ALIGN: If True, collection headers and data tables will automatically be aligned.
    """

    SKIP = False
    VERBOSE = True
    _DROP_INVALID = True
    _FLAG_INVALID = False
    AUTO_ALIGN = True

    user_set_drop_invalid = True

    def reset_settings(self):
        """
        Reset all settings to their default values.

        """
        self.SKIP = False
        self.VERBOSE = True
        self._DROP_INVALID = True
        self._FLAG_INVALID = False
        self.user_set_drop_invalid = True
        self.AUTO_ALIGN = True

    @property
    def FLAG_INVALID(self) -> bool:  # noqa: N802
        return self._FLAG_INVALID

    @FLAG_INVALID.setter
    def FLAG_INVALID(self, value: bool):  # noqa: N802
        if value:
            self._DROP_INVALID = False
            self._FLAG_INVALID = value
        if not value:
            self._FLAG_INVALID = False
            # Restore the user's preference for DROP_INVALID
            self._DROP_INVALID = self.user_set_drop_invalid

    @property
    def DROP_INVALID(self) -> bool:  # noqa: N802
        return self._DROP_INVALID

    @DROP_INVALID.setter
    def DROP_INVALID(self, value: bool):  # noqa: N802
        self._DROP_INVALID = value
        # Update the user's preference for DROP_INVALID
        self.user_set_drop_invalid = value


def load_user_positional_column_aliases() -> dict[str, list[str]]:
    if not CONFIG_FILE.exists():
        return {}

    with CONFIG_FILE.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_user_positional_column_aliases(aliases: dict[str, list[str]]) -> None:
    if not CONFIG_DIR.exists():
        CONFIG_DIR.mkdir(parents=True)

    with CONFIG_FILE.open("w", encoding="utf-8") as f:
        json.dump(aliases, f, indent=2)


def delete_user_positional_column_aliases(persist: bool = False) -> None:
    """
    Reset positional column aliases to the built-in defaults.

    Parameters
    ----------
    persist : bool, optional
        If True, also remove the persisted user alias configuration file. This removes
        all user-added aliases permanently. The default is False.

    """
    from geost.validation.column_names import (
        DEFAULT_POSITIONAL_COLUMNS,
        POSITIONAL_COLUMN_NAMES,
    )

    POSITIONAL_COLUMN_NAMES.clear()
    for key, values in DEFAULT_POSITIONAL_COLUMNS.items():
        POSITIONAL_COLUMN_NAMES[key] = set(values)

    if persist and CONFIG_FILE.exists():
        CONFIG_FILE.unlink()


validation = ValidationSettings()
