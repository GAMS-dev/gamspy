from __future__ import annotations

import json
from typing import TYPE_CHECKING

import typer

if TYPE_CHECKING:
    from gamspy.exceptions import CLIError

__all__ = [
    "CUOPT",
    "JSON_SCHEMA_VERSION",
    "cli_error",
    "echo_json",
    "installation_error",
    "json_option",
    "reject_with_json",
]

CUOPT = "cuopt"

JSON_SCHEMA_VERSION = 1


def json_option() -> bool:
    return typer.Option(False, "--json", help="Prints the result as JSON to stdout.")


def echo_json(payload: dict[str, object]) -> None:
    typer.echo(json.dumps({"schema": JSON_SCHEMA_VERSION, **payload}))


def reject_with_json(options: dict[str, object]) -> None:
    """Raises a usage error if any of the given options is set along with --json."""
    given = [name for name, value in options.items() if value not in (None, False)]
    if given:
        raise typer.BadParameter(
            f"cannot be combined with {', '.join(given)}.", param_hint="'--json'"
        )


def cli_error(message: str, return_code: int = 1) -> CLIError:
    # gamspy is imported lazily since importing it slows down the startup of the CLI.
    from gamspy.exceptions import CLIError

    return CLIError(message, return_code)


def installation_error(error: Exception) -> CLIError:
    """The CLIError for an error of gamspy_base.install_solver or uninstall_solver"""
    if isinstance(error, ModuleNotFoundError) and error.msg:
        return cli_error(error.msg)

    return cli_error(str(error))
