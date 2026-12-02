from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta

import typer

from .util import echo_json, json_option

app = typer.Typer(
    short_help="To show your license and gamspy_base directory.",
    help="[bold][yellow]Examples[/yellow][/bold]: gamspy show license | gamspy show base",
    context_settings={"help_option_names": ["-h", "--help"]},
)

LICENSE_TYPE_MAP = {
    "00": "Demo license. All solvers available with size limitations.\nSee https://www.gams.com/latest/docs/UG_License.html#UG_License_Additional_Solver_Limits",
    "05": "Community license. All solvers available with size limitations.\nSee https://www.gams.com/latest/docs/UG_License.html#UG_License_Additional_Solver_Limits",
    "07": "GAMSPy license",
    "08": "GAMSPy++ license",
    "09": "GAMS & GAMSPy++ license",
}

LICENSE_TYPE_NAMES = {
    "00": "demo",
    "05": "community",
    "07": "gamspy",
    "08": "gamspy++",
    "09": "gams+gamspy++",
}

SOLVER_PAGE_MAP = {
    "ANTIGONE": "https://www.gams.com/latest/docs/S_ANTIGONE.html",
    "BARON": "https://www.gams.com/latest/docs/S_BARON.html",
    "CBC": "https://www.gams.com/latest/docs/S_CBC.html",
    "CONOPT": "https://www.gams.com/latest/docs/S_CONOPT.html",
    "CONOPT3": "https://www.gams.com/latest/docs/S_CONOPT3.html",
    "CONOPT4": "https://www.gams.com/latest/docs/S_CONOPT.html",
    "CONVERT": "https://www.gams.com/latest/docs/S_CONVERT.html",
    "COPT": "https://www.gams.com/latest/docs/S_COPT.html",
    "CPLEX": "https://www.gams.com/latest/docs/S_CPLEX.html",
    "DE": "https://www.gams.com/latest/docs/S_DE.html",
    "DECISC": "https://www.gams.com/latest/docs/S_DECIS.html",
    "DECISM": "https://www.gams.com/latest/docs/S_DECIS.html",
    "DICOPT": "https://www.gams.com/latest/docs/S_DICOPT.html",
    "EXAMINER": "https://www.gams.com/latest/docs/S_EXAMINER.html",
    "EXAMINER2": "https://www.gams.com/latest/docs/S_EXAMINER.html",
    "GUROBI": "https://www.gams.com/latest/docs/S_GUROBI.html",
    "HIGHS": "https://www.gams.com/latest/docs/S_HIGHS.html",
    "IPOPT": "https://www.gams.com/latest/docs/S_IPOPT.html",
    "IPOPTH": "https://www.gams.com/latest/docs/S_IPOPT.html",
    "JAMS": "https://www.gams.com/latest/docs/S_JAMS.html",
    "KESTREL": "https://www.gams.com/latest/docs/S_KESTREL.html",
    "KNITRO": "https://www.gams.com/latest/docs/S_KNITRO.html",
    "LINDO": "https://www.gams.com/latest/docs/S_LINDO.html",
    "LINDOGLOBAL": "https://www.gams.com/latest/docs/S_LINDO.html",
    "MILES": "https://www.gams.com/latest/docs/S_MILES.html",
    "MINOS": "https://www.gams.com/latest/docs/S_MINOS.html",
    "MOSEK": "https://www.gams.com/latest/docs/S_MOSEK.html",
    "MPSGE": "https://www.gams.com/50/docs/UG_MPSGE_Intro.html",
    "NLPEC": "https://www.gams.com/latest/docs/S_NLPEC.html",
    "PATH": "https://www.gams.com/latest/docs/S_PATH.html",
    "PATHNLP": "https://gams.com/latest/docs/S_PATHNLP.html",
    "QUADMINOS": "https://www.gams.com/latest/docs/S_MINOS.html",
    "RESHOP": "https://www.gams.com/latest/docs/S_RESHOP.html",
    "SBB": "https://www.gams.com/latest/docs/S_SBB.html",
    "SCIP": "https://www.gams.com/latest/docs/S_SCIP.html",
    "SHOT": "https://www.gams.com/latest/docs/S_SHOT.html",
    "SNOPT": "https://www.gams.com/latest/docs/S_SNOPT.html",
    "SOPLEX": "https://www.gams.com/latest/docs/S_SOPLEX.html",
    "XPRESS": "https://www.gams.com/latest/docs/S_XPRESS.html",
}


@dataclass(frozen=True)
class LicenseInfo:
    """
    Information about the active license as returned by :func:`show_license`.

    Attributes
    ----------
    path : str
        Path of the license file.
    content : str
        Content of the license file.
    license_type : str
        Description of the license type.
    expiration_date : date
        Expiration date of the license if it is time limited, otherwise the
        expiration date of its maintenance and support.
    is_time_limited : bool
        Whether the license stops working after ``expiration_date``.
    licensed_solvers : list[str]
        Solvers permitted by the license.
    """

    path: str
    content: str
    license_type: str
    expiration_date: date
    is_time_limited: bool
    licensed_solvers: list[str]


def _get_expiration_date(lines: list[str]) -> tuple[date, bool]:
    month = lines[3][0:2]
    m = month[1] if month[0] == "0" else month[0]
    mval = 0
    if "1" <= m <= "9":
        mval = ord(m) - ord("0")
    elif "A" <= m <= "Z":
        mval = ord(m) - ord("A") + 10
    elif "a" <= m <= "z":
        mval = ord(m) - ord("a") + 36

    assert mval > 0
    is_time_limited = month[0] == "0"
    # GAMS counts a month as 30 days and keeps a time-limited license working
    # for 30 days after its evaluation period
    expiration = datetime.strptime(lines[0][48:54], "%y%m%d") + timedelta(
        days=(mval + 1) * 30
    )
    return expiration.date(), is_time_limited


def print_expiration_date(lines: list[str]) -> None:
    import rich

    expiration, is_time_limited = _get_expiration_date(lines)
    if is_time_limited:
        rich.print(
            f"\n[bold]License expiration date[/bold]: {expiration.strftime('%Y-%m-%d')}"
        )
    else:
        rich.print(
            f"\n[bold]License M&S expiration date[/bold]: {expiration.strftime('%Y-%m-%d')}"
        )


def print_licensed_solvers(
    lines: list[str], license_path: str, *, verbose: bool
) -> None:
    import gamspy_base
    import rich
    import rich.table

    rich.print(f"[bold]License type[/bold]: {LICENSE_TYPE_MAP[lines[2][0:2]]}")

    if not gamspy_base.is_size_limited_license(license_path):
        if verbose:
            licensed_components = []
            for i in range(2, len(lines[2]), 2):
                c = lines[2][i : i + 2]
                if c == "__":
                    break
                licensed_components.append(c)

            if licensed_components:
                rich.print("\n[bold]Licensed components:[/bold]")
                for c in licensed_components:
                    print(f"  {gamspy_base.LICENSE_COMPONENTS[c]}")

        licensed_solvers = gamspy_base.get_licensed_solvers(license_path)
        if licensed_solvers:
            print()
            table = rich.table.Table(title="Licensed Solvers")
            table.add_column("Solver Name", style="green")
            table.add_column("Solver Manual", style="magenta")
            for solver in licensed_solvers:
                table.add_row(solver, SOLVER_PAGE_MAP.get(solver, ""))

            rich.print(table)


def show_license() -> LicenseInfo:
    """
    Returns information about the active license. Equivalent of ``gamspy show license``.

    Returns
    -------
    LicenseInfo

    Examples
    --------
    >>> import os
    >>> from gamspy import cli
    >>> info = cli.show_license()
    >>> os.path.isfile(info.path)
    True

    """
    import gamspy_base

    import gamspy.utils as utils

    license_path = utils._get_license_path(gamspy_base.directory)
    with open(license_path, encoding="utf-8") as license_file:
        lines = [line.strip() for line in license_file.readlines()]

    expiration_date, is_time_limited = _get_expiration_date(lines)
    return LicenseInfo(
        path=license_path,
        content="\n".join(lines),
        license_type=LICENSE_TYPE_MAP[lines[2][0:2]],
        expiration_date=expiration_date,
        is_time_limited=is_time_limited,
        licensed_solvers=gamspy_base.get_licensed_solvers(license_path),
    )


def show_base() -> str:
    """
    Returns the path of gamspy_base. Equivalent of ``gamspy show base``.

    Returns
    -------
    str

    Examples
    --------
    >>> import gamspy_base
    >>> from gamspy import cli
    >>> cli.show_base() == gamspy_base.directory
    True

    """
    import gamspy_base

    return gamspy_base.directory


@app.command(short_help="Shows the license content.")
def license(
    verbose: bool = typer.Option(
        False,
        "--verbose",
        "-v",
        help="Shows more information about the license.",
    ),
    json: bool = json_option(),
) -> None:
    import gamspy_base
    import rich

    import gamspy.utils as utils

    if json:
        info = show_license()
        expiration = info.expiration_date.isoformat()
        echo_json(
            {
                "path": info.path,
                "type": LICENSE_TYPE_NAMES[info.content.splitlines()[2][0:2]],
                "expires": expiration if info.is_time_limited else None,
                "maintenance_expires": None if info.is_time_limited else expiration,
                "size_limited": gamspy_base.is_size_limited_license(info.path),
                "solvers": info.licensed_solvers,
            }
        )
        return

    license_path = utils._get_license_path(gamspy_base.directory)
    rich.print(f"[bold]License found at[/bold]: {license_path}\n")
    rich.print("[bold]License Content[/bold]")
    print("=" * 15)
    with open(license_path, encoding="utf-8") as license_file:
        lines = [line.strip() for line in license_file.readlines()]

    print("\n".join(lines))

    print_expiration_date(lines)
    print_licensed_solvers(lines, license_path, verbose=verbose)


@app.command(short_help="Shows the path of gamspy_base.")
def base(json: bool = json_option()) -> None:
    if json:
        echo_json({"path": show_base()})
        return

    print(show_base())


if __name__ == "__main__":
    app()
