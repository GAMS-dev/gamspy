from __future__ import annotations

import sys

import typer

from . import gdx, install, list, mps2gms, probe, retrieve, run, show, uninstall
from .util import JSON_SCHEMA_VERSION, echo_json

app = typer.Typer(
    context_settings={"help_option_names": ["-h", "--help"]},
)
app.add_typer(gdx.app, name="gdx")
app.add_typer(install.app, name="install")
app.add_typer(list.app, name="list")
app.add_typer(probe.app, name="probe")
app.add_typer(retrieve.app, name="retrieve")
app.add_typer(run.app, name="run")
app.add_typer(show.app, name="show")
app.add_typer(uninstall.app, name="uninstall")
app.command(name="mps2gms")(mps2gms.mps2gms_command)


def _print_version(*, as_json: bool) -> None:
    import gams

    import gamspy

    try:
        import gamspy_base

        base_version = gamspy_base.__version__
    except ModuleNotFoundError:
        base_version = None

    if as_json:
        echo_json(
            {
                "gamspy": gamspy.__version__,
                "gams": gams.__version__,
                "gamspy_base": base_version,
            }
        )
        return

    print(f"GAMSPy version: {gamspy.__version__}")
    print(f"GAMS version: {gams.__version__}")
    if base_version is not None:
        print(f"gamspy_base version: {base_version}")


@app.callback(invoke_without_command=True)
def callback(
    ctx: typer.Context,
    version: bool = typer.Option(
        False,
        "-v",
        "--version",
        help="Shows the version of gamspy, gamsapi, and gamspy_base.",
    ),
    json: bool = typer.Option(
        False, "--json", help="Prints the version as JSON. Use with --version."
    ),
) -> None:
    """
    GAMSPy CLI - The [bold]gamspy[/bold] command line app. 😎

    Install solvers and licenses, run MIRO apps, and more.

    Read more in the docs: [link=https://gamspy.readthedocs.io/en/latest/cli/index.html]https://gamspy.readthedocs.io/en/latest/cli/index.html[/link].
    """
    if version:
        _print_version(as_json=json)
        raise typer.Exit()

    if json:
        ctx.fail("--json goes after the command, e.g. 'gamspy list solvers --json'.")

    if ctx.invoked_subcommand is None:
        ctx.fail("Missing command.")


def _json_error(code: str, message: str) -> None:
    import json

    typer.echo(
        json.dumps(
            {
                "schema": JSON_SCHEMA_VERSION,
                "error": {"code": code, "message": message.strip()},
            }
        )
    )


def _main_json() -> None:
    from gamspy.exceptions import CLIError

    try:
        return_code = app(prog_name="gamspy", standalone_mode=False)
    except CLIError as e:
        _json_error("CLI_ERROR", e.message)
        sys.exit(1)
    except typer.TyperException as e:
        if e.exit_code == 2:
            _json_error("USAGE_ERROR", e.format_message())
            sys.exit(2)
        _json_error("CLI_ERROR", e.format_message())
        sys.exit(1)
    except Exception as e:
        import traceback

        traceback.print_exc()
        _json_error("INTERNAL_ERROR", str(e))
        sys.exit(1)

    sys.exit(return_code if isinstance(return_code, int) else 0)


def main() -> None:
    """
    Entry point for gamspy command line application.
    """
    if "--json" in sys.argv[1:]:
        _main_json()

    try:
        app(prog_name="gamspy")
    except Exception as e:
        from gamspy.exceptions import CLIError

        if not isinstance(e, CLIError):
            raise

        typer.echo(e.message, err=True)
        sys.exit(e.return_code)
