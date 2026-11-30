from __future__ import annotations

import json
import os
import platform
import select
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from importlib.metadata import version
from typing import ClassVar, NamedTuple

import gams.core.gdx as gdx
import gamspy_base
import pytest
import requests

import gamspy as gp
from gamspy import Container, Set, cli

pytestmark = pytest.mark.cli
try:
    from dotenv import load_dotenv

    load_dotenv(os.getcwd() + os.sep + ".env")
except Exception:
    pass


@pytest.fixture
def teardown():
    # Arrange
    os.makedirs("tmp", exist_ok=True)

    # Act and assert
    yield

    # Clean up
    shutil.rmtree("tmp")


class FreshVenv(NamedTuple):
    python: str
    env: dict[str, str]
    gamspy_base_dir: str


@pytest.fixture
def fresh_venv():
    repo_root = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
    license_path = gp.utils._get_license_path(gamspy_base.directory)
    uv_cache_dir = subprocess.run(
        ["uv", "cache", "dir"], capture_output=True, text=True, check=True
    ).stdout.strip()

    with tempfile.TemporaryDirectory() as directory:
        venv_dir = os.path.join(directory, "venv")
        home_dir = os.path.join(directory, "home")
        os.makedirs(home_dir)
        bin_dir = os.path.join(
            venv_dir, "Scripts" if platform.system() == "Windows" else "bin"
        )
        env = {
            **os.environ,
            "VIRTUAL_ENV": venv_dir,
            "PATH": bin_dir + os.pathsep + os.environ["PATH"],
            "HOME": home_dir,
            "USERPROFILE": home_dir,
            "UV_CACHE_DIR": uv_cache_dir,
            "GAMSPY_LICENSE_PATH": license_path,
        }

        subprocess.run(
            ["uv", "venv", venv_dir, "--python", sys.executable],
            env=env,
            check=True,
            capture_output=True,
        )
        python = os.path.join(
            bin_dir, "python.exe" if platform.system() == "Windows" else "python"
        )
        subprocess.run(
            [
                "uv",
                "pip",
                "install",
                "-e",
                repo_root,
                f"gamspy-base=={gamspy_base.__version__}",
                f"gamsapi=={version('gamsapi')}",
            ],
            env=env,
            check=True,
            capture_output=True,
        )
        gamspy_base_dir = subprocess.run(
            [python, "-c", "import gamspy_base; print(gamspy_base.directory)"],
            env=env,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()

        yield FreshVenv(python, env, gamspy_base_dir)


def test_install_license(teardown, fresh_venv, temp_license_path):
    tmp_license_path = os.path.join("tmp", "gamspy_license.txt")

    # Try to install a license with GAMS access code
    with pytest.raises(subprocess.CalledProcessError):
        _ = subprocess.run(
            [
                sys.executable,
                "-Bm",
                "gamspy",
                "install",
                "license",
                os.environ["GAMS_ACCESS_CODE"],
                "-o",
                temp_license_path,
            ],
            check=True,
            capture_output=True,
        )

    # Try to install a GAMS license (+ license)
    with open(tmp_license_path, "w") as file:
        file.write(os.environ["GAMS_ACADEMIC_LICENSE"])

    with pytest.raises(subprocess.CalledProcessError):
        _ = subprocess.run(
            [
                sys.executable,
                "-Bm",
                "gamspy",
                "install",
                "license",
                tmp_license_path,
                "-o",
                temp_license_path,
            ],
            check=True,
            capture_output=True,
        )

    # Try to install a GAMS license (/ license)
    with open(tmp_license_path, "w") as file:
        file.write(os.environ["GAMS_ACADEMIC_LICENSE2"])

    with pytest.raises(subprocess.CalledProcessError):
        _ = subprocess.run(
            [
                sys.executable,
                "-Bm",
                "gamspy",
                "install",
                "license",
                tmp_license_path,
                "-o",
                temp_license_path,
            ],
            check=True,
            capture_output=True,
        )

    # Test nosolve license
    _ = subprocess.run(
        [
            sys.executable,
            "-Bm",
            "gamspy",
            "install",
            "license",
            os.environ["NOSOLVE_LICENSE"],
            "-o",
            temp_license_path,
        ],
        check=True,
    )

    # Test network license
    _ = subprocess.run(
        [
            sys.executable,
            "-Bm",
            "gamspy",
            "install",
            "license",
            os.environ["NETWORK_LICENSE"],
            "-o",
            temp_license_path,
        ],
        check=True,
    )

    assert os.path.exists(temp_license_path)

    m = Container()
    assert m._network_license

    _ = Set(m, "i", records=["bla"])
    m.close()

    # Test invalid access code / license
    with pytest.raises(subprocess.CalledProcessError):
        _ = subprocess.run(
            [
                sys.executable,
                "-Bm",
                "gamspy",
                "install",
                "license",
                "blabla",
                "-o",
                temp_license_path,
            ],
            check=True,
            stderr=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
        )

    # Test installing a license from a file path.
    shutil.copy(temp_license_path, tmp_license_path)

    process = subprocess.run(
        [
            sys.executable,
            "-Bm",
            "gamspy",
            "install",
            "license",
            tmp_license_path,
            "-o",
            temp_license_path,
        ],
        capture_output=True,
        text=True,
    )

    assert process.returncode == 0, process.stderr

    # Test checkout
    process = subprocess.run(
        [
            sys.executable,
            "-Bm",
            "gamspy",
            "install",
            "license",
            os.environ["CHECKOUT_LICENSE"],
            "-c",
            "1",
            "-o",
            tmp_license_path,
        ],
        capture_output=True,
        text=True,
    )

    assert process.returncode == 0, process.stderr

    # Test invalid port (port 100 is below the minimum port (1024))
    process = subprocess.run(
        [
            sys.executable,
            "-Bm",
            "gamspy",
            "install",
            "license",
            os.environ["LOCAL_LICENSE"],
            "-o",
            temp_license_path,
            "-p",
            "100",
        ],
        capture_output=True,
        text=True,
    )

    assert process.returncode != 0

    if platform.system() == "Linux":
        on_prem_env = {**fresh_venv.env, "GAMSPY_LICENSE_PATH": temp_license_path}
        process = subprocess.run(
            [
                fresh_venv.python,
                "-Bm",
                "gamspy",
                "install",
                "license",
                os.environ["ON_PREM_LICENSE"],
                "-o",
                temp_license_path,
                "-s",
                "alptest.gams.com",
            ],
            env=on_prem_env,
            capture_output=True,
            text=True,
        )
        assert process.returncode == 0, process.stderr

        with open(temp_license_path) as file:
            assert "alptest.gams.com" in file.read()

        certificate_path = os.path.join(
            on_prem_env["HOME"], ".local", "share", "GAMSPy", "gamspy_cert.crt"
        )
        assert os.path.isfile(certificate_path)
        assert not os.path.exists(
            os.path.join(fresh_venv.gamspy_base_dir, "gamslice.crt")
        )

        process = subprocess.run(
            [
                fresh_venv.python,
                "-Bc",
                "import gamspy as gp; m = gp.Container(); print(m._network_license)",
            ],
            env=on_prem_env,
            capture_output=True,
            text=True,
        )
        assert process.returncode == 0, process.stderr
        assert process.stdout.strip() == "True"

    # Install free personal license
    process = subprocess.run(
        [
            fresh_venv.python,
            "-Bm",
            "gamspy",
            "install",
            "license",
            os.environ["FREE_PERSONAL_LICENSE"],
            "-o",
            temp_license_path,
            "--use-uv",
        ],
        env=fresh_venv.env,
        text=True,
        capture_output=True,
    )

    assert process.returncode == 0, process.stderr
    with open(
        os.path.join(fresh_venv.gamspy_base_dir, gp.utils.CAPABILITIES_FILE)
    ) as file:
        content = file.read()

    assert "HIGHS" in content
    assert "IPOPT" in content
    assert "MILES" in content
    assert "SHOT" in content
    assert "RESHOP" in content
    assert "SCIP" in content


def test_install_solver(fresh_venv):
    with pytest.raises(subprocess.CalledProcessError):
        _ = subprocess.run(
            [fresh_venv.python, "-Bm", "gamspy", "install", "solver", "bla"],
            env=fresh_venv.env,
            check=True,
            stderr=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
        )

    process = subprocess.run(
        [
            fresh_venv.python,
            "-Bm",
            "gamspy",
            "install",
            "solver",
            "minos",
            "mosek",
            "--use-uv",
        ],
        env=fresh_venv.env,
        capture_output=True,
        encoding="utf-8",
        text=True,
    )
    assert process.returncode == 0, process.stdout + process.stderr

    process = subprocess.run(
        [
            fresh_venv.python,
            "-Bm",
            "gamspy",
            "install",
            "solver",
            "examiner2",
            "--skip-pip-install",
            "--use-uv",
        ],
        env=fresh_venv.env,
        capture_output=True,
        encoding="utf-8",
        text=True,
    )
    assert "`examiner2` solver is deprecated" in process.stderr, process.stderr

    with pytest.raises(subprocess.CalledProcessError):
        _ = subprocess.run(
            [fresh_venv.python, "-Bm", "gamspy", "uninstall", "solver", "bla"],
            env=fresh_venv.env,
            check=True,
            stderr=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
        )

    process = subprocess.run(
        [
            fresh_venv.python,
            "-Bm",
            "gamspy",
            "install",
            "solver",
            "--install-all-solvers",
            "--use-uv",
        ],
        env=fresh_venv.env,
        capture_output=True,
        encoding="utf-8",
        text=True,
    )
    assert process.returncode == 0, process.stdout + process.stderr

    process = subprocess.run(
        [
            fresh_venv.python,
            "-Bm",
            "gamspy",
            "uninstall",
            "solver",
            "minos",
            "mosek",
            "--use-uv",
        ],
        env=fresh_venv.env,
        capture_output=True,
        encoding="utf-8",
        text=True,
    )
    assert process.returncode == 0, process.stdout + process.stderr

    process = subprocess.run(
        [
            fresh_venv.python,
            "-Bm",
            "gamspy",
            "uninstall",
            "solver",
            "--uninstall-all-solvers",
            "--use-uv",
        ],
        env=fresh_venv.env,
        capture_output=True,
        encoding="utf-8",
        text=True,
    )
    assert process.returncode == 0, process.stdout + process.stderr

    process = subprocess.run(
        [
            fresh_venv.python,
            "-Bm",
            "gamspy",
            "install",
            "solver",
            "gurobi",
            "mpsge",
            "scip",
            "reshop",
            "--use-uv",
        ],
        env=fresh_venv.env,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    assert process.returncode == 0, process.stdout + process.stderr

    if platform.system() == "Linux":
        process = subprocess.run(
            [
                fresh_venv.python,
                "-Bm",
                "gamspy",
                "install",
                "solver",
                "soplex",
                "--use-uv",
            ],
            env=fresh_venv.env,
            capture_output=True,
            encoding="utf-8",
            text=True,
        )
        assert process.returncode == 0, process.stdout + process.stderr

        process = subprocess.run(
            [
                fresh_venv.python,
                "-Bm",
                "gamspy",
                "uninstall",
                "solver",
                "soplex",
                "--use-uv",
            ],
            env=fresh_venv.env,
            capture_output=True,
            encoding="utf-8",
            text=True,
        )
        assert process.returncode == 0, process.stdout + process.stderr


def test_install_licensed_solvers_and_uninstall_unlicensed_solvers(fresh_venv):
    process = subprocess.run(
        [
            fresh_venv.python,
            "-Bm",
            "gamspy",
            "uninstall",
            "solver",
            "--uninstall-all-solvers",
            "--use-uv",
        ],
        env=fresh_venv.env,
        capture_output=True,
        encoding="utf-8",
        text=True,
    )
    assert process.returncode == 0, process.stdout + process.stderr

    process = subprocess.run(
        [
            fresh_venv.python,
            "-Bm",
            "gamspy",
            "install",
            "solver",
            "--licensed",
            "--use-uv",
        ],
        env=fresh_venv.env,
        capture_output=True,
        encoding="utf-8",
        text=True,
    )
    assert process.returncode == 0, process.stdout + process.stderr

    # Running it again should find nothing left to install.
    process = subprocess.run(
        [
            fresh_venv.python,
            "-Bm",
            "gamspy",
            "install",
            "solver",
            "--licensed",
            "--use-uv",
        ],
        env=fresh_venv.env,
        capture_output=True,
        encoding="utf-8",
        text=True,
    )
    assert process.returncode == 0, process.stdout + process.stderr
    assert "already installed" in process.stdout

    # Should be a no-op here since everything just installed is permitted by the license.
    process = subprocess.run(
        [
            fresh_venv.python,
            "-Bm",
            "gamspy",
            "uninstall",
            "solver",
            "--unlicensed",
            "--use-uv",
        ],
        env=fresh_venv.env,
        capture_output=True,
        encoding="utf-8",
        text=True,
    )
    assert process.returncode == 0, process.stdout + process.stderr
    assert "No unlicensed solvers" in process.stdout


def test_list_solvers():
    process = subprocess.run(
        [sys.executable, "-Bm", "gamspy", "list", "solvers"],
        stderr=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
    )

    assert process.returncode == 0, process.stdout + process.stderr

    process = subprocess.run(
        [sys.executable, "-Bm", "gamspy", "list", "solvers", "-a"],
        stderr=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
    )

    assert process.returncode == 0, process.stdout + process.stderr


def test_show_license():
    process = subprocess.run(
        [sys.executable, "-Bm", "gamspy", "show", "license"],
        stderr=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        text=True,
        encoding="utf-8",
    )

    assert process.returncode == 0, process.stdout
    assert isinstance(process.stdout, str)

    process = subprocess.run(
        [sys.executable, "-Bm", "gamspy", "show", "license", "-v"],
        stderr=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        text=True,
        encoding="utf-8",
    )

    assert process.returncode == 0, process.stdout


def test_show_base():
    process = subprocess.run(
        [sys.executable, "-Bm", "gamspy", "show", "base"],
        stderr=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        text=True,
    )

    import gamspy_base

    assert process.returncode == 0, process.stdout + process.stderr
    assert gamspy_base.directory == process.stdout.strip()


def test_probe(teardown):
    node_info_path = os.path.join("tmp", "info.json")
    process = subprocess.run(
        [sys.executable, "-Bm", "gamspy", "probe", "-h"],
        capture_output=True,
        encoding="utf-8",
        text=True,
    )
    assert process.returncode == 0, process.stdout + process.stderr

    process = subprocess.run(
        [sys.executable, "-Bm", "gamspy", "probe", "-j", node_info_path],
        capture_output=True,
        encoding="utf-8",
        text=True,
    )
    assert process.returncode == 0, process.stdout + process.stderr

    process = subprocess.run(
        [
            sys.executable,
            "-Bm",
            "gamspy",
            "retrieve",
            "license",
            os.environ["CHECKOUTABLE_NETWORK_LICENSE"],
            "-i",
            node_info_path,
            "-o",
            node_info_path[:-5] + ".txt",
            "-c",
            "1",
        ],
        capture_output=True,
        encoding="utf-8",
        text=True,
    )

    assert process.returncode == 0, process.stdout + process.stderr


def test_probe_options(tmp_path):
    def probe(*args):
        return subprocess.run(
            [sys.executable, "-Bm", "gamspy", "probe", *args],
            capture_output=True,
            text=True,
            cwd=tmp_path,
        )

    process = probe("-p", "40000", "5")
    assert process.returncode == 0, process.stdout + process.stderr
    assert 40000 <= json.loads(process.stdout)["gams_port"] < 40005

    process = probe("-u", "41000", "-j", "info.json")
    assert process.returncode == 0, process.stdout + process.stderr
    with open(tmp_path / "info.json") as file:
        assert json.load(file)["gams_port"] >= 41000

    process = probe("-n")
    assert process.returncode == 0, process.stdout + process.stderr
    assert "MAC address" in process.stdout

    process = probe("-p", "40000", "5", "-u", "41000")
    assert process.returncode == 1
    assert "-p and -u" in process.stderr

    process = probe("-n", "-j", "interfaces.json")
    assert process.returncode == 1
    assert not (tmp_path / "interfaces.json").exists()

    node_info = json.loads(cli.probe(ports=(40000, 5)))
    assert 40000 <= node_info["gams_port"] < 40005


DUMMY_GDX = os.path.join(os.path.dirname(__file__), "file1.gdx")
DUMMY_GDX2 = os.path.join(os.path.dirname(__file__), "file2.gdx")


def run_cli(args, cwd):
    return subprocess.run(
        [sys.executable, "-Bm", "gamspy", "gdx"] + args,
        capture_output=True,
        text=True,
        cwd=cwd,
    )


@pytest.mark.parametrize(
    "flag,value",
    [
        ("--output", "out.txt"),
        ("--symb", "i"),
        ("--ueltable", "uelVar"),
        ("--delim", "comma"),
        ("--decimalsep", "period"),
        ("--dformat", "hexponential"),
        ("--cdim", "Y"),
        ("--filterdef", "N"),
        ("--epsout", "EPSVAL"),
        ("--naout", "NA_VAL"),
        ("--pinfout", "PINFINITY"),
        ("--minfout", "-INFINITY"),
        ("--undfout", "UNDEFINED"),
        ("--zeroout", "0.000"),
        ("--header", "My Header"),
    ],
)
def test_gdx_dump_with_value_flags(flag, value, tmp_path):
    result = run_cli(["dump", DUMMY_GDX, flag, value], tmp_path)
    assert result.returncode == 0, f"Failed: {flag} = {value}"


@pytest.mark.parametrize(
    "flag",
    [
        "--version",
        "--noheader",
        "--nodata",
        "--csvallfields",
        "--csvsettext",
        "--symbols",
        "--domaininfo",
        "--symbolsasset",
        "--symbolsassetdi",
        "--settext",
    ],
)
def test_gdx_dump_with_boolean_flags(flag, tmp_path):
    result = run_cli(["dump", DUMMY_GDX, flag], tmp_path)
    assert result.returncode == 0, f"Failed: {flag}"


@pytest.mark.parametrize(
    "flag,value",
    [
        ("--eps", "1e-6"),
        ("--releps", "1e-5"),
        ("--field", "L"),
        ("--setdesc", "N"),
    ],
)
def test_gdx_diff_with_value_flags(flag, value, tmp_path):
    result = run_cli(["diff", DUMMY_GDX, DUMMY_GDX2, flag, value], tmp_path)
    assert result.returncode == 0, f"Failed: {flag} = {value}"


@pytest.mark.parametrize(
    "flag",
    [
        "--cmpdefaults",
        "--cmpdomains",
        "--matrixfile",
        "--ignoreorder",
    ],
)
def test_gdx_diff_with_boolean_flags(flag, tmp_path):
    result = run_cli(["diff", DUMMY_GDX, DUMMY_GDX2, flag], tmp_path)
    assert result.returncode == 0, f"Failed: {flag}"


def test_gdx_diff_with_ids(tmp_path):
    result = run_cli(
        ["diff", DUMMY_GDX, DUMMY_GDX2, "--id", "i", "--id", "j"], tmp_path
    )
    assert result.returncode == 0


def test_gdx_diff_with_skipids(tmp_path):
    result = run_cli(
        ["diff", DUMMY_GDX, DUMMY_GDX2, "--skipid", "i", "--skipid", "j"], tmp_path
    )
    assert result.returncode == 0


def test_gdx_diff_with_skip_regex(tmp_path):
    # Test skipping everything using a catch-all regex
    result = run_cli(["diff", DUMMY_GDX, DUMMY_GDX2, "--skip-regex", "^.*"], tmp_path)
    assert result.returncode == 0

    # Test skipping symbols with a specific prefix (e.g., starting with 'i')
    result = run_cli(["diff", DUMMY_GDX, DUMMY_GDX2, "--skip-regex", "^i.*"], tmp_path)
    assert result.returncode == 0

    # Test combining manual skipid and skip-regex
    result = run_cli(
        ["diff", DUMMY_GDX, DUMMY_GDX2, "--skipid", "j", "--skip-regex", "^i.*"],
        tmp_path,
    )
    assert result.returncode == 0


class TunnelingProxy(BaseHTTPRequestHandler):
    # Class attribute to store the paths of CONNECT requests.
    # This will be used by the test to verify the proxy was used.
    handled_connect_requests: ClassVar[list[str]] = []

    def do_CONNECT(self):
        """Handle CONNECT requests to set up the tunnel."""
        # Record the target host and port.
        self.handled_connect_requests.append(self.path)

        host, port_str = self.path.split(":")
        port = int(port_str)

        try:
            # Establish connection to the upstream server.
            upstream = socket.create_connection((host, port))
            self.send_response(200, "Connection established")
            self.end_headers()
        except OSError:
            self.send_error(502)
            return

        # Tunnel data between the client and the upstream server.
        sockets = [self.connection, upstream]
        TIMEOUT = 10
        while True:
            # Wait until a socket is ready for reading.
            read_list, _, _ = select.select(sockets, [], [], TIMEOUT)
            if not read_list:  # Timeout occurred
                break

            # if client-proxy socket is in the list, receive the data and send it to the upstream.
            if self.connection in read_list:
                data = self.connection.recv(8192)
                if not data:
                    break
                upstream.sendall(data)

            # if proxy-upstream socket is in the list, receive the data and send it to the client.
            if upstream in read_list:
                data = upstream.recv(8192)
                if not data:
                    break
                self.connection.sendall(data)

        upstream.close()

    def do_GET(self):
        self.send_response(200)
        self.end_headers()


@pytest.fixture
def proxy_server():
    """Starts the proxy server in a separate thread."""
    # Reset the log of handled requests before each test run.
    TunnelingProxy.handled_connect_requests = []

    server = HTTPServer(("127.0.0.1", 0), TunnelingProxy)
    port = server.server_address[1]

    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    # Yield both the proxy URL and the handler class for inspection.
    yield f"http://127.0.0.1:{port}", TunnelingProxy

    server.shutdown()
    thread.join()


@pytest.mark.skipif(
    sys.version_info.minor != 13,
    reason="One Python version is enough to test it.",
)
def test_https_proxy(proxy_server):
    proxy_url, proxy_handler = proxy_server
    params = {"access_token": os.environ["LOCAL_LICENSE"]}

    os.environ["HTTPS_PROXY"] = proxy_url

    # Make a request to the target server, which should go through the proxy.
    try:
        request = requests.get("https://license.gams.com/license-type", params=params)
        request.raise_for_status()
    finally:
        del os.environ["HTTPS_PROXY"]

    # Assert that the proxy handled exactly one CONNECT request.
    assert len(proxy_handler.handled_connect_requests) == 1
    # Assert that the request was for the correct destination.
    assert proxy_handler.handled_connect_requests[0] == "license.gams.com:443"


def test_mps2gms_default_behavior(teardown):
    lp_content = """\\ Problem name     : sos1a
Maximize
 Obj: +0.9 s1 +1 s2 +1.1 s3 + [ x1 * x2 ] / 2
Subject to
 e2: +1 s1 +1 s2 +1 s3 + [- s2 * s3] <= +1
Bounds
 0 <= s1 <= 0.8
 0 <= s2 <= 0.6
 0 <= s3 <= 0.6
 1 <= x2 <= 3
Bin
  x1
Semis
  x2
SOS
 sos1_1: S1:: s1:1 s2:2 s3:3
End"""

    # Use a specific filename to test default output naming
    lp_path = os.path.join("tmp", "default_test.lp")
    expected_gdx = os.path.join("tmp", "default_test.gdx")
    expected_py = os.path.join("tmp", "default_test.py")

    with open(lp_path, "w") as f:
        f.write(lp_content)

    # Run the command with only the input file
    process = subprocess.run(
        [sys.executable, "-Bm", "gamspy", "mps2gms", lp_path],
        capture_output=True,
        text=True,
        encoding="utf-8",
    )

    assert process.returncode == 0, process.stderr
    assert os.path.exists(expected_gdx), "Default GDX file was not created."
    assert os.path.exists(expected_py), "Default GAMSPy (.py) file was not created"
    # Verify that .gms was NOT created by default
    assert not os.path.exists(os.path.join("tmp", "default_test.gms"))


def test_mps2gms(teardown):
    lp_content = r"""\ Problem name     : sos1a
Maximize
 Obj: +0.9 s1 +1 s2 +1.1 s3 + [ x1 * x2 ] / 2
Subject to
 e2: +1 s1 +1 s2 +1 s3 + [- s2 * s3] <= +1
Bounds
 0 <= s1 <= 0.8
 0 <= s2 <= 0.6
 0 <= s3 <= 0.6
 1 <= x2 <= 3
Bin
  x1
Semis
  x2
SOS
 sos1_1: S1:: s1:1 s2:2 s3:3
End"""

    dec_content = r"""NBLOCKS
2
BLOCK 0
e2
BLOCK 1
sos1_1"""

    lp_path = os.path.join("tmp", "sos1a.lp")
    dec_path = os.path.join("tmp", "sos1a.dec")
    out_gdx = os.path.join("tmp", "sos1a.gdx")
    out_py = os.path.join("tmp", "sos1a.py")

    with open(lp_path, "w") as f:
        f.write(lp_content)
    with open(dec_path, "w") as f:
        f.write(dec_content)

    # test /dev/null
    process = subprocess.run(
        [
            sys.executable,
            "-Bm",
            "gamspy",
            "mps2gms",
            lp_path,
            "--gdx",
            os.devnull,
            "--py",
            os.devnull,
            "--dec",
            dec_path,
            "--convertsense",
            "MAX",
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    assert process.returncode == 0, process.stderr
    assert not os.path.exists(os.path.join("tmp", "sos1a.gdx"))
    assert not os.path.exists(os.path.join("tmp", "sos1a.py"))

    process = subprocess.run(
        [
            sys.executable,
            "-Bm",
            "gamspy",
            "mps2gms",
            lp_path,
            "--gdx",
            out_gdx,
            "--py",
            out_py,
            "--dec",
            dec_path,
            "--convertsense",
            "MAX",
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
    )

    assert process.returncode == 0, process.stderr
    assert os.path.exists(out_gdx)
    assert os.path.exists(out_py)

    process = subprocess.run(
        [sys.executable, out_py], capture_output=True, text=True, encoding="utf-8"
    )
    assert process.returncode == 0, process.stderr

    # Test compress
    out_gdx2 = os.path.join("tmp", "sos2a.gdx")
    process = subprocess.run(
        [
            sys.executable,
            "-Bm",
            "gamspy",
            "mps2gms",
            lp_path,
            "--gdx",
            out_gdx2,
            "--py",
            out_py,
            "--dec",
            dec_path,
            "--convertsense",
            "MAX",
            "--compress-gdx",
            "1",
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    assert process.returncode == 0, process.stderr
    assert os.path.exists(out_gdx2)
    from gamspy._gdx import open_gdx

    with open_gdx(gamspy_base.directory, out_gdx2) as handle:
        assert gdx.gdxFileInfo(handle)[2] == 1
