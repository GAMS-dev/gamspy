from __future__ import annotations

import json
import os
import sys

import gamspy_base
import pandas as pd
import pytest

import gamspy as gp
import gamspy.utils as utils
from gamspy import cli
from gamspy.exceptions import CLIError, GamspyBaseException
from gamspy_cli.cli import main

pytestmark = pytest.mark.unit


@pytest.fixture
def gdx_files(tmp_path):
    m = gp.Container()
    i = gp.Set(m, "i", records=["i1", "i2"])
    first = str(tmp_path / "first.gdx")
    m.write(first)

    i.setRecords(["i1", "i3"])
    second = str(tmp_path / "second.gdx")
    m.write(second)

    return first, second


def test_cli_error():
    error = CLIError("message", 3)
    assert isinstance(error, GamspyBaseException)
    assert error.message == "message"
    assert error.return_code == 3
    assert CLIError("message").return_code == 1


def test_gdx_dump(gdx_files):
    first, _ = gdx_files
    assert cli.gdx_dump(first, symb="i", format="csv").splitlines() == [
        '"Dim1"',
        '"i1"',
        '"i2"',
    ]

    # The extension is optional
    assert cli.gdx_dump(first.removesuffix(".gdx"), symbols=True) == cli.gdx_dump(
        first, symbols=True
    )

    with pytest.raises(CLIError, match="File not found"):
        cli.gdx_dump("does_not_exist.gdx")

    with pytest.raises(CLIError, match="Invalid Delim"):
        cli.gdx_dump(first, delim="bla")


def test_gdx_diff(gdx_files, tmp_path):
    first, second = gdx_files
    diffile = str(tmp_path / "diff.gdx")

    result = cli.gdx_diff(first, first, diffile)
    assert not result.has_differences
    assert "No differences found" in result.output

    result = cli.gdx_diff(first, second, diffile)
    assert result.has_differences
    assert os.path.isfile(diffile)

    result = cli.gdx_diff(first, second, diffile, skipid=["i"])
    assert not result.has_differences

    result = cli.gdx_diff(first, second, diffile, skip_regex="^i")
    assert not result.has_differences

    with pytest.raises(CLIError, match="File not found"):
        cli.gdx_diff(first, "does_not_exist.gdx", diffile)

    with pytest.raises(CLIError, match="Invalid field"):
        cli.gdx_diff(first, second, diffile, field="bla")

    with pytest.raises(CLIError, match="Invalid skip_regex: '\\('"):
        cli.gdx_diff(first, second, diffile, skip_regex="(")

    with pytest.raises(CLIError, match="Directory not found"):
        cli.gdx_diff(first, second, str(tmp_path / "missing" / "diff.gdx"))

    not_gdx = tmp_path / "not_gdx.gdx"
    not_gdx.write_text("not a GDX file")
    with pytest.raises(CLIError, match="Could not open GDX file"):
        cli.gdx_diff(first, str(not_gdx), diffile, skip_regex="^i")


def test_gdx_diff_with_diffile_in_another_directory(gdx_files, tmp_path, monkeypatch):
    first, second = gdx_files
    os.makedirs(tmp_path / "cwd")
    os.makedirs(tmp_path / "out")
    monkeypatch.chdir(tmp_path / "cwd")

    # Relative paths are relative to the working directory of the caller.
    result = cli.gdx_diff(
        os.path.relpath(first),
        os.path.relpath(second),
        os.path.join("..", "out", "diff"),
    )
    assert result.has_differences
    assert os.listdir(tmp_path / "out") == ["diff.gdx"]

    # gdxdiff must not leave its temporary file behind.
    assert os.listdir(tmp_path / "cwd") == []


def test_show():
    assert cli.show_base() == gamspy_base.directory

    info = cli.show_license()
    assert info.path == utils._get_license_path(gamspy_base.directory)
    with open(info.path, encoding="utf-8") as file:
        assert info.content.splitlines() == [line.strip() for line in file]

    assert info.licensed_solvers


def test_list_solvers():
    installed = set(utils.getInstalledSolvers(gamspy_base.directory))

    solvers = cli.list_solvers()
    assert solvers
    assert all(solver.installed for solver in solvers)
    assert {solver.name for solver in solvers} <= installed
    assert all(not solver.capabilities for solver in solvers if solver.is_tool)

    names = {solver.name for solver in cli.list_solvers(all=True)}
    assert {solver.name for solver in solvers} <= names
    assert set(utils.getAvailableSolvers()) <= names


def test_install_solver_errors():
    with pytest.raises(CLIError, match="Solver name is missing"):
        cli.install_solver()

    with pytest.raises(CLIError, match="is not valid"):
        cli.install_solver("bla")


def test_uninstall_solver_errors():
    with pytest.raises(CLIError, match="Solver name is missing"):
        cli.uninstall_solver([])

    # Default solvers cannot be uninstalled.
    with pytest.raises(CLIError, match="is not valid"):
        cli.uninstall_solver(gamspy_base.default_solvers[0])


def test_install_license_errors():
    with pytest.raises(CLIError, match="Invalid access code or license file"):
        cli.install_license("bla")


def test_mps2gms_errors():
    with pytest.raises(CLIError, match="File not found"):
        cli.mps2gms("does_not_exist.mps")


def test_main_reports_cli_error(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["gamspy", "gdx", "dump", "does_not_exist.gdx"])

    with pytest.raises(SystemExit) as exc_info:
        main()

    assert exc_info.value.code == 1
    assert "File not found: does_not_exist.gdx" in capsys.readouterr().err


def test_main_gdx_diff_exit_codes(gdx_files, tmp_path, monkeypatch, capsys):
    """Like diff, 0 if the files are equal, 1 if they differ and 2 or higher for an
    error, so that an error is not taken for a difference."""
    first, second = gdx_files
    not_gdx = tmp_path / "not_gdx.gdx"
    not_gdx.write_text("not a GDX file")
    monkeypatch.chdir(tmp_path)

    def exit_code(*args: str) -> int:
        monkeypatch.setattr(sys, "argv", ["gamspy", "gdx", "diff", *args])
        with pytest.raises(SystemExit) as exc_info:
            main()

        capsys.readouterr()
        return exc_info.value.code

    assert exit_code(first, first) == 0
    assert exit_code(first, second) == 1
    assert exit_code(first, "does_not_exist.gdx") == 2
    assert exit_code(first, second, "--field", "bla") == 2
    assert exit_code(first, second, "--skip-regex", "(") == 2
    assert exit_code(first, str(not_gdx), "--skip-regex", "^i") == 2
    assert exit_code(first, second, str(tmp_path / "missing" / "diff.gdx")) == 2
    # gdxdiff's own exit code for an error is kept
    assert exit_code(first, str(not_gdx)) > 2


def run_json(monkeypatch, capsys, *args):
    monkeypatch.setattr(sys, "argv", ["gamspy", *args])

    with pytest.raises(SystemExit) as exc_info:
        main()

    out, _ = capsys.readouterr()
    output = json.loads(out)
    assert output["schema"] == 1
    return exc_info.value.code, output


def test_json_version(monkeypatch, capsys):
    code, output = run_json(monkeypatch, capsys, "--version", "--json")
    assert code == 0
    assert output["gamspy"] == gp.__version__
    assert output["gamspy_base"] == gamspy_base.__version__


def test_json_list_solvers(monkeypatch, capsys):
    code, output = run_json(monkeypatch, capsys, "list", "solvers", "--json", "-a")
    assert code == 0

    solvers = {solver["name"]: solver for solver in output["solvers"]}
    assert set(solvers) == {s.name for s in cli.list_solvers(all=True) if not s.is_tool}
    assert {tool["name"] for tool in output["tools"]} >= {"CONVERT"}

    defaults = utils.getDefaultSolvers(
        gamspy_base.directory, utils._get_license_path(gamspy_base.directory)
    )
    assert "LP" in solvers[defaults["LP"]]["default_for"]
    assert "LP" in solvers[defaults["LP"]]["problem_types"]

    code, output = run_json(monkeypatch, capsys, "list", "solvers", "-d", "--json")
    assert code == 0
    assert output == {"schema": 1, "defaults": defaults}


def test_json_show(monkeypatch, capsys):
    code, output = run_json(monkeypatch, capsys, "show", "base", "--json")
    assert code == 0
    assert output["path"] == gamspy_base.directory

    code, output = run_json(monkeypatch, capsys, "show", "license", "--json")
    assert code == 0
    info = cli.show_license()
    assert output["path"] == info.path
    assert output["solvers"] == info.licensed_solvers
    assert output["expires" if info.is_time_limited else "maintenance_expires"] == (
        info.expiration_date.isoformat()
    )


def test_json_gdx_dump(monkeypatch, capsys, tmp_path):
    m = gp.Container()
    i = gp.Set(m, "i", records=["a", "b", "c", "d", "e", "f"])
    gp.Parameter(
        m,
        "p",
        domain=i,
        records=[
            ("a", gp.SpecialValues.EPS),
            ("b", gp.SpecialValues.NA),
            ("c", gp.SpecialValues.UNDEF),
            ("d", gp.SpecialValues.POSINF),
            ("e", gp.SpecialValues.NEGINF),
            ("f", 1.5),
        ],
    )
    gp.Variable(m, "x", records=2)
    path = str(tmp_path / "data.gdx")
    m.write(path, eps_to_zero=False)

    code, output = run_json(monkeypatch, capsys, "gdx", "dump", path, "--json")
    assert code == 0
    assert [s["name"] for s in output["symbols"]] == ["i", "p", "x"]

    code, output = run_json(
        monkeypatch, capsys, "gdx", "dump", path, "-s", "p", "--json"
    )
    [p] = output["symbols"]
    assert p["type"] == "parameter"
    assert p["domain"] == ["i"]
    assert [r["value"] for r in p["records"]] == [
        "EPS",
        "NA",
        "UNDF",
        "+INF",
        "-INF",
        1.5,
    ]

    code, output = run_json(
        monkeypatch, capsys, "gdx", "dump", path, "-s", "x", "--json"
    )
    assert output["symbols"][0]["records"][0]["level"] == 2.0


def test_json_gdx_diff(monkeypatch, capsys, tmp_path):
    m = gp.Container()
    i = gp.Set(m, "i", records=["i1", "i2"])
    x = gp.Variable(
        m, "x", domain=i, records=pd.DataFrame([["i1", 1]], columns=["i", "level"])
    )
    gp.Set(m, "k", records=["k1"])
    first = str(tmp_path / "first.gdx")
    m.write(first)

    x.setRecords(pd.DataFrame([["i1", 2], ["i2", 3]], columns=["i", "level"]))
    second = str(tmp_path / "second.gdx")
    m.write(second, ["i", "x"])

    code, output = run_json(monkeypatch, capsys, "gdx", "diff", first, first, "--json")
    assert code == 0
    assert output == {"schema": 1, "equal": True, "summary": [], "differences": []}

    code, output = run_json(
        monkeypatch, capsys, "gdx", "diff", first, second, "-f", "L", "--json"
    )
    assert code == 0
    assert not output["equal"]
    assert {"symbol": "k", "reason": "Symbol not found in file 2"} in output["summary"]
    assert output["differences"] == [
        {"symbol": "x", "keys": ["i1"], "field": "level", "a": 1.0, "b": 2.0},
        {"symbol": "x", "keys": ["i2"], "field": "level", "a": None, "b": 3.0},
    ]
    assert sorted(os.listdir(tmp_path)) == ["first.gdx", "second.gdx"]


@pytest.mark.parametrize(
    "args,code,error",
    [
        (["gdx", "dump", "missing.gdx", "--json"], 1, "CLI_ERROR"),
        (["gdx", "dump", "missing.gdx", "--json", "-f", "csv"], 2, "USAGE_ERROR"),
        (["list", "solvers", "--json", "-i"], 2, "USAGE_ERROR"),
        (["list", "solvers", "--json", "--bogus"], 2, "USAGE_ERROR"),
        (["--json", "list", "solvers"], 2, "USAGE_ERROR"),
    ],
)
def test_json_errors(monkeypatch, capsys, args, code, error):
    exit_code, output = run_json(monkeypatch, capsys, *args)
    assert exit_code == code
    assert output["error"]["code"] == error
    assert output["error"]["message"]


@pytest.fixture
def fake_gamspy_base(tmp_path, monkeypatch):
    """Records the solver (un)installations instead of running pip."""
    calls = []
    addons = set()

    def install_solver(name, *, use_uv=False, install_package=True):
        calls.append(("install", name, use_uv, install_package))
        if name == "bad":
            raise gamspy_base.InstallationError("pip failed")
        addons.add(name.upper())

    def uninstall_solver(name, *, use_uv=False, uninstall_package=True):
        calls.append(("uninstall", name, use_uv, uninstall_package))
        addons.discard(name.upper())

    monkeypatch.setattr(gamspy_base, "install_solver", install_solver)
    monkeypatch.setattr(gamspy_base, "uninstall_solver", uninstall_solver)
    monkeypatch.setattr(
        gamspy_base, "get_installed_addon_solvers", lambda: sorted(addons)
    )
    monkeypatch.setattr(
        utils, "getInstallableSolvers", lambda: ["BAD", "CUOPT", "HIGHS", "SCIP"]
    )
    monkeypatch.setattr(utils, "DEFAULT_DIR", str(tmp_path / "GAMSPy"))
    return calls, addons, tmp_path / "GAMSPy" / "solvers.txt"


def test_install_and_uninstall_solver(fake_gamspy_base):
    calls, addons, addons_path = fake_gamspy_base

    cli.install_solver(["highs", "SCIP"], use_uv=True)
    assert calls == [
        ("install", "highs", True, True),
        ("install", "scip", True, True),
    ]
    assert addons_path.read_text().split() == ["HIGHS", "SCIP"]

    cli.install_solver("highs", skip_pip_install=True)
    assert calls[-1] == ("install", "highs", False, False)

    # The errors of gamspy_base are reported as CLIError.
    with pytest.raises(CLIError, match="pip failed"):
        cli.install_solver("bad")
    assert addons_path.read_text().split() == ["HIGHS", "SCIP"]

    # solvers.txt is the record for --existing-solvers.
    calls.clear()
    cli.install_solver(existing_solvers=True)
    assert [call[1] for call in calls] == ["highs", "scip"]

    calls.clear()
    cli.uninstall_solver("highs", skip_pip_uninstall=True)
    assert calls == [("uninstall", "highs", False, False)]
    assert addons_path.read_text().split() == ["SCIP"]

    # Only installed add-on solvers can be uninstalled.
    with pytest.raises(CLIError, match="is not valid"):
        cli.uninstall_solver("highs")

    cli.uninstall_solver(uninstall_all_solvers=True)
    assert calls[-1] == ("uninstall", "scip", False, True)
    assert not addons


def test_install_licensed_solvers_skips_deprecated(fake_gamspy_base, monkeypatch):
    calls, _, _ = fake_gamspy_base
    monkeypatch.setattr(
        utils, "getInstallableSolvers", lambda: ["EXAMINER2", "HIGHS", "SCIP"]
    )
    monkeypatch.setattr(
        gamspy_base,
        "get_licensed_solvers",
        lambda path: ["EXAMINER2", "HIGHS", "SCIP"],
    )
    monkeypatch.setattr(gamspy_base, "get_solver_capabilities", lambda: {"SCIP": []})

    cli.install_solver(licensed=True)
    assert [call[1] for call in calls] == ["highs"]


def test_uninstall_same_solver_twice(fake_gamspy_base):
    calls, addons, _ = fake_gamspy_base
    addons.add("HIGHS")

    with pytest.raises(CLIError, match="is not valid"):
        cli.uninstall_solver(["highs", "highs"])
    assert calls == [("uninstall", "highs", False, True)]


def test_uninstall_unlicensed_solvers_keeps_cuopt(fake_gamspy_base, monkeypatch):
    calls, addons, _ = fake_gamspy_base
    addons.update({"CUOPT", "HIGHS", "SCIP"})
    monkeypatch.setattr(gamspy_base, "get_licensed_solvers", lambda path: ["SCIP"])

    cli.uninstall_solver(unlicensed=True)
    assert [call[1] for call in calls] == ["highs"]
    assert addons == {"CUOPT", "SCIP"}
