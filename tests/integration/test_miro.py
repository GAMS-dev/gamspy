from __future__ import annotations

import json
import os
import pathlib
import platform
import shutil
import subprocess
import sys
import tempfile

import pandas as pd
import pytest

import gamspy as gp
from gamspy import Alias, Container, Equation, Options, Parameter, Set, Variable
from gamspy._miro import MiroJSONEncoder
from gamspy.exceptions import ValidationError

pytestmark = pytest.mark.integration


MIRO_MODELS = pathlib.Path(__file__).parent / "miro_models"


@pytest.fixture(autouse=True)
def directory(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> str:
    # MIRO writes conf_<model>/ and data_<model>/ next to sys.argv[0], and the
    # models write miro.log to the cwd, so run every test in a scratch copy.
    shutil.copytree(
        MIRO_MODELS,
        tmp_path / "miro_models",
        ignore=shutil.ignore_patterns(
            "conf_*", "data_*", "*_gdxout_.gdx", "miro.log", "__pycache__"
        ),
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", [str(tmp_path / "test_miro.py")])
    return str(tmp_path)


def test_domain_forwarding(container):
    m = container
    # Only the parameter is miro input
    i = Set(m, name="i")
    p = Parameter(
        m,
        name="p",
        domain=[i],
        domain_forwarding=True,
        records=[["i1", 1]],
        is_miro_input=True,
    )
    assert i.records.values.tolist()[0][0] == "i1"
    assert p.records.values[0][1] == 1

    # Both are miro input
    m2 = Container()
    i2 = Set(m2, name="i2", is_miro_input=True)
    p2 = Parameter(
        m2,
        name="p2",
        domain=[i2],
        domain_forwarding=True,
        records=[["i2", 1]],
        is_miro_input=True,
    )
    assert i2.records.values.tolist()[0][0] == "i2"
    assert p2.records.values[0][1] == 1


def test_domain_forwarding_2(directory):
    miro_gdx_in = os.path.join(directory, "miro_models", "_miro4_gdxin_.gdx")
    miro_gdx_out = os.path.join(directory, "miro_models", "_miro4_gdxout_.gdx")
    model_path = os.path.join(directory, "miro_models", "miro4.py")

    subprocess_env = os.environ.copy()
    subprocess_env["GAMS_IDC_GDX_INPUT"] = miro_gdx_in
    subprocess_env["GAMS_IDC_GDX_OUTPUT"] = miro_gdx_out

    process = subprocess.run(
        [sys.executable, model_path],
        env=subprocess_env,
        text=True,
        capture_output=True,
    )
    assert process.returncode == 0, process.stderr


def test_miro(directory):
    current_environment = os.environ.copy()
    current_environment["MIRO"] = "1"

    process = subprocess.run(
        [
            sys.executable,
            directory + os.sep + "miro_models" + os.sep + "miro.py",
        ],
        env=current_environment,
        capture_output=True,
        text=True,
    )
    assert process.returncode == 0, process.stderr

    process = subprocess.run(
        [
            sys.executable,
            directory + os.sep + "miro_models" + os.sep + "miro7.py",
        ],
        env=current_environment,
        capture_output=True,
        text=True,
    )
    assert process.returncode == 0, process.stderr

    process = subprocess.run(
        [
            sys.executable,
            directory + os.sep + "miro_models" + os.sep + "miro8.py",
        ],
        env=current_environment,
        capture_output=True,
    )
    assert process.returncode == 0, process.stderr

    process = subprocess.run(
        [
            sys.executable,
            directory + os.sep + "miro_models" + os.sep + "miro9.py",
        ],
        env=current_environment,
        capture_output=True,
    )
    assert process.returncode == 1, "Expected non-zero return code but got 0."

    # Test default.gdx
    new_container = Container()
    new_container.read(
        f"{directory}{os.sep}miro_models{os.sep}data_miro{os.sep}default.gdx"
    )

    # Miro input d
    assert "d" in new_container.data
    assert new_container["d"].records.values.tolist() == [
        ["seattle", "new-york", 2.5],
        ["seattle", "chicago", 1.7],
        ["seattle", "topeka", 1.8],
        ["san-diego", "new-york", 2.5],
        ["san-diego", "chicago", 1.8],
        ["san-diego", "topeka", 1.4],
    ]

    # Miro scalar input f
    assert "f" in new_container.data
    assert new_container["f"].records.value.item() == 90.0

    # Miro output x
    assert "x" in new_container.data
    assert new_container["x"].records.values.tolist() == [
        ["seattle", "new-york", 50.0, 0.0, 0.0, float("inf"), 1.0],
        ["seattle", "chicago", 300.0, 0.0, 0.0, float("inf"), 1.0],
        [
            "seattle",
            "topeka",
            0.0,
            0.036000000000000004,
            0.0,
            float("inf"),
            1.0,
        ],
        ["san-diego", "new-york", 275.0, 0.0, 0.0, float("inf"), 1.0],
        [
            "san-diego",
            "chicago",
            0.0,
            0.009000000000000008,
            0.0,
            float("inf"),
            1.0,
        ],
        ["san-diego", "topeka", 275.0, 0.0, 0.0, float("inf"), 1.0],
    ]

    # Miro output z
    assert "z" in new_container.data
    assert new_container["z"].records.level.item() == 153.675

    # Test generated json
    with open(
        f"{directory}{os.sep}miro_models{os.sep}conf_miro{os.sep}miro_io.json"
    ) as file:
        contract = json.load(file)
        assert contract == {
            "modelTitle": "GAMSPy App",
            "inputSymbols": {
                "d": {
                    "alias": "distance in thousands of miles",
                    "symtype": "parameter",
                    "headers": {
                        "i": {
                            "type": "string",
                            "alias": "canning plants",
                            "domain": "i",
                            "domainDefining": False,
                        },
                        "new-york": {
                            "type": "numeric",
                            "alias": "new-york",
                        },
                        "chicago": {
                            "type": "numeric",
                            "alias": "chicago",
                        },
                        "topeka": {
                            "type": "numeric",
                            "alias": "topeka",
                        },
                    },
                },
                "_scalars": {
                    "alias": "Input Scalars",
                    "symnames": ["model_type", "f"],
                    "symtext": [
                        "model_type",
                        ("freight in dollars per case per thousand miles"),
                    ],
                    "symtypes": ["set", "parameter"],
                    "headers": {
                        "scalar": {
                            "type": "string",
                            "alias": "Scalar Name",
                        },
                        "description": {
                            "type": "string",
                            "alias": "Scalar Description",
                        },
                        "value": {
                            "type": "string",
                            "alias": "Scalar Value",
                        },
                    },
                },
            },
            "outputSymbols": {
                "x": {
                    "alias": "shipment quantities in cases",
                    "symtype": "variable",
                    "headers": {
                        "i": {
                            "type": "string",
                            "alias": "canning plants",
                            "domain": "i",
                            "domainDefining": False,
                        },
                        "j": {
                            "type": "string",
                            "alias": "markets",
                            "domain": "j",
                            "domainDefining": False,
                        },
                        "level": {"type": "numeric", "alias": "level"},
                        "marginal": {
                            "type": "numeric",
                            "alias": "marginal",
                        },
                        "lower": {"type": "numeric", "alias": "lower"},
                        "upper": {"type": "numeric", "alias": "upper"},
                        "scale": {"type": "numeric", "alias": "scale"},
                    },
                },
                "_scalarsve_out": {
                    "alias": "Output Variable/Equation Scalars",
                    "symnames": ["z"],
                    "symtext": ["total transportation costs in thousands of dollars"],
                    "symtypes": ["variable"],
                    "headers": {
                        "scalar": {
                            "type": "string",
                            "alias": "Scalar Name",
                        },
                        "description": {
                            "type": "string",
                            "alias": "Scalar Description",
                        },
                        "level": {"type": "numeric", "alias": "Level"},
                        "marginal": {
                            "type": "numeric",
                            "alias": "Marginal",
                        },
                        "lower": {"type": "numeric", "alias": "Lower"},
                        "upper": {"type": "numeric", "alias": "Upper"},
                        "scale": {"type": "numeric", "alias": "Scale"},
                    },
                },
            },
        }


def test_contract(directory):
    current_environment = os.environ.copy()
    current_environment["MIRO"] = "1"
    process = subprocess.run(
        [
            sys.executable,
            directory + os.sep + "miro_models" + os.sep + "miro2.py",
        ],
        env=current_environment,
        capture_output=True,
        text=True,
    )
    assert process.returncode == 0, process.stderr

    with open(
        f"{directory}{os.sep}miro_models{os.sep}conf_miro2{os.sep}miro2_io.json"
    ) as file:
        contract = json.load(file)
        assert contract == {
            "modelTitle": "GAMSPy App",
            "inputSymbols": {
                "k": {
                    "alias": "k",
                    "symtype": "set",
                    "headers": {
                        "uni": {
                            "type": "string",
                            "alias": "uni",
                            "domain": "*",
                            "domainDefining": False,
                        },
                        "element_text": {
                            "type": "string",
                            "alias": "element_text",
                        },
                    },
                },
                "a": {
                    "alias": "capacity of plant i in cases",
                    "symtype": "parameter",
                    "headers": {
                        "I": {
                            "type": "string",
                            "alias": "canning plants",
                            "domain": "I",
                            "domainDefining": True,
                        },
                        "value": {"type": "numeric", "alias": "a"},
                    },
                },
                "b": {
                    "alias": "demand at market j in cases",
                    "symtype": "parameter",
                    "headers": {
                        "j": {
                            "type": "string",
                            "alias": "markets",
                            "domain": "j",
                            "domainDefining": True,
                        },
                        "value": {"type": "numeric", "alias": "b"},
                    },
                },
                "d": {
                    "alias": "distance in thousands of miles",
                    "symtype": "parameter",
                    "headers": {
                        "I": {
                            "type": "string",
                            "alias": "canning plants",
                            "domain": "I",
                            "domainDefining": False,
                        },
                        "j": {
                            "type": "string",
                            "alias": "markets",
                            "domain": "j",
                            "domainDefining": False,
                        },
                        "value": {"type": "numeric", "alias": "d"},
                    },
                },
                "ilocdata": {
                    "alias": "Plant location information",
                    "symtype": "parameter",
                    "headers": {
                        "I": {
                            "type": "string",
                            "alias": "canning plants",
                            "domain": "I",
                            "domainDefining": False,
                        },
                        "lat": {"type": "numeric", "alias": "lat"},
                        "lnG": {"type": "numeric", "alias": "lnG"},
                    },
                },
                "jlocdata": {
                    "alias": "Market location information",
                    "symtype": "parameter",
                    "headers": {
                        "j": {
                            "type": "string",
                            "alias": "markets",
                            "domain": "j",
                            "domainDefining": False,
                        },
                        "lat": {"type": "numeric", "alias": "lat"},
                        "lnG": {"type": "numeric", "alias": "lnG"},
                    },
                },
                "_scalars": {
                    "alias": "Input Scalars",
                    "symnames": ["type", "f", "mins", "beta"],
                    "symtext": [
                        "selected model type",
                        "freight in dollars per case per thousand miles",
                        "minimum shipment (MIP- and MINLP-only)",
                        "beta (MINLP-only)",
                    ],
                    "symtypes": [
                        "set",
                        "parameter",
                        "parameter",
                        "parameter",
                    ],
                    "headers": {
                        "scalar": {
                            "type": "string",
                            "alias": "Scalar Name",
                        },
                        "description": {
                            "type": "string",
                            "alias": "Scalar Description",
                        },
                        "value": {
                            "type": "string",
                            "alias": "Scalar Value",
                        },
                    },
                },
            },
            "outputSymbols": {
                "schedule": {
                    "alias": "shipment quantities in cases",
                    "symtype": "parameter",
                    "headers": {
                        "I": {
                            "type": "string",
                            "alias": "canning plants",
                            "domain": "I",
                            "domainDefining": False,
                        },
                        "j": {
                            "type": "string",
                            "alias": "markets",
                            "domain": "j",
                            "domainDefining": False,
                        },
                        "lngP": {"type": "numeric", "alias": "lngP"},
                        "latP": {"type": "numeric", "alias": "latP"},
                        "lngM": {"type": "numeric", "alias": "lngM"},
                        "latM": {"type": "numeric", "alias": "latM"},
                        "cap": {"type": "numeric", "alias": "cap"},
                        "demand": {
                            "type": "numeric",
                            "alias": "satisfy demand at market j",
                        },
                        "quantities": {
                            "type": "numeric",
                            "alias": "quantities",
                        },
                    },
                },
                "_scalars_out": {
                    "alias": "Output Scalars",
                    "symnames": ["total_cost"],
                    "symtext": ["total transportation costs in thousands of dollars"],
                    "symtypes": ["parameter"],
                    "headers": {
                        "scalar": {
                            "type": "string",
                            "alias": "Scalar Name",
                        },
                        "description": {
                            "type": "string",
                            "alias": "Scalar Description",
                        },
                        "value": {
                            "type": "string",
                            "alias": "Scalar Value",
                        },
                    },
                },
            },
        }


def test_table_columns(directory):
    miro_gdx_in = os.path.join(directory, "miro_models", "_miro3_gdxin_.gdx")
    miro_gdx_out = os.path.join(directory, "miro_models", "_miro3_gdxout_.gdx")
    model_path = os.path.join(directory, "miro_models", "miro3.py")

    subprocess_env = os.environ.copy()
    subprocess_env["MIRO"] = "1"
    subprocess_env["MIRO_MODEL_PATH"] = model_path
    subprocess_env["MIRO_MODE"] = "base"
    subprocess_env["MIRO_DEV_MODE"] = "true"
    subprocess_env["MIRO_USE_TMP"] = "false"
    subprocess_env["PYTHON_EXEC_PATH"] = sys.executable
    subprocess_env["GAMS_IDC_GDX_INPUT"] = miro_gdx_in
    subprocess_env["GAMS_IDC_GDX_OUTPUT"] = miro_gdx_out

    process = subprocess.run(
        [sys.executable, model_path],
        env=subprocess_env,
        capture_output=True,
        text=True,
    )
    assert process.returncode == 0, process.stderr


def test_miro_encoder(container):
    m = container
    # Prepare data
    distances = [
        ["seattle", "new-york", 2.5],
        ["seattle", "chicago", 1.7],
        ["seattle", "topeka", 1.8],
        ["san-diego", "new-york", 2.5],
        ["san-diego", "chicago", 1.8],
        ["san-diego", "topeka", 1.4],
    ]

    capacities = [["seattle", 350], ["san-diego", 600]]
    demands = [["new-york", 325], ["chicago", 300], ["topeka", 275]]

    with pytest.raises(ValidationError):
        _ = Set(m, is_miro_input=True)

    with pytest.raises(ValidationError):
        _ = Set(m, is_miro_output=True)

    with pytest.raises(ValidationError):
        _ = Set(m, is_miro_input=True, is_miro_output=True)

    with pytest.raises(ValidationError):
        _ = Parameter(m, is_miro_input=True)

    with pytest.raises(ValidationError):
        _ = Parameter(m, is_miro_output=True)

    with pytest.raises(ValidationError):
        _ = Parameter(m, is_miro_input=True, is_miro_output=True)

    with pytest.raises(ValidationError):
        _ = Variable(m, is_miro_output=True)

    with pytest.raises(ValidationError):
        _ = Equation(m, is_miro_output=True)

    i = Set(
        m,
        name="i",
        records=["seattle", "san-diego"],
        description="canning plants",
    )
    j = Set(
        m,
        name="j",
        records=["new-york", "chicago", "topeka"],
        description="markets",
    )
    _ = Set(m, name="k", is_miro_input=True)
    _ = Set(
        m,
        name="model_type",
        records=["lp"],
        is_singleton=True,
        is_miro_input=True,
    )

    _ = Parameter(
        m,
        name="a",
        domain=[i],
        records=capacities,
        description="capacity of plant i in cases",
    )
    _ = Parameter(
        m,
        name="b",
        domain=[j],
        records=demands,
        description="demand at market j in cases",
    )
    d = Parameter(
        m,
        name="d",
        domain=[i, j],
        records=distances,
        description="distance in thousands of miles",
        is_miro_input=True,
        is_miro_table=True,
    )
    _ = Parameter(
        m,
        name="table_without_records",
        domain=[i, j],
        is_miro_input=True,
        is_miro_table=True,
    )
    c = Parameter(
        m,
        name="c",
        domain=[i, j],
        description="transport cost in thousands of dollars per case",
    )
    f = Parameter(
        m,
        name="f",
        records=90,
        description="freight in dollars per case per thousand miles",
        is_miro_input=True,
    )
    c[i, j] = f * d[i, j] / 1000

    _ = Variable(
        m,
        name="x",
        domain=[i, j],
        type="Positive",
        description="shipment quantities in cases",
        is_miro_output=True,
    )
    _ = Variable(
        m,
        name="z",
        description="total transportation costs in thousands of dollars",
        is_miro_output=True,
    )

    encoder = MiroJSONEncoder(m)
    generated_json = encoder.write_json()
    assert generated_json == {
        "modelTitle": "GAMSPy App",
        "inputSymbols": {
            "k": {
                "alias": "k",
                "symtype": "set",
                "headers": {
                    "uni": {
                        "type": "string",
                        "alias": "uni",
                        "domain": "*",
                        "domainDefining": False,
                    },
                    "element_text": {
                        "type": "string",
                        "alias": "element_text",
                    },
                },
            },
            "d": {
                "alias": "distance in thousands of miles",
                "symtype": "parameter",
                "headers": {
                    "i": {
                        "type": "string",
                        "alias": "canning plants",
                        "domain": "i",
                        "domainDefining": False,
                    },
                    "new-york": {
                        "type": "numeric",
                        "alias": "new-york",
                    },
                    "chicago": {"type": "numeric", "alias": "chicago"},
                    "topeka": {"type": "numeric", "alias": "topeka"},
                },
            },
            "table_without_records": {
                "alias": "table_without_records",
                "symtype": "parameter",
                "headers": {
                    "i": {
                        "type": "string",
                        "alias": "canning plants",
                        "domain": "i",
                        "domainDefining": False,
                    },
                    "new-york": {
                        "type": "numeric",
                        "alias": "new-york",
                    },
                    "chicago": {"type": "numeric", "alias": "chicago"},
                    "topeka": {"type": "numeric", "alias": "topeka"},
                },
            },
            "_scalars": {
                "alias": "Input Scalars",
                "symnames": ["model_type", "f"],
                "symtext": [
                    "model_type",
                    "freight in dollars per case per thousand miles",
                ],
                "symtypes": ["set", "parameter"],
                "headers": {
                    "scalar": {
                        "type": "string",
                        "alias": "Scalar Name",
                    },
                    "description": {
                        "type": "string",
                        "alias": "Scalar Description",
                    },
                    "value": {
                        "type": "string",
                        "alias": "Scalar Value",
                    },
                },
            },
        },
        "outputSymbols": {
            "x": {
                "alias": "shipment quantities in cases",
                "symtype": "variable",
                "headers": {
                    "i": {
                        "type": "string",
                        "alias": "canning plants",
                        "domain": "i",
                        "domainDefining": False,
                    },
                    "j": {
                        "type": "string",
                        "alias": "markets",
                        "domain": "j",
                        "domainDefining": False,
                    },
                    "level": {"type": "numeric", "alias": "level"},
                    "marginal": {
                        "type": "numeric",
                        "alias": "marginal",
                    },
                    "lower": {"type": "numeric", "alias": "lower"},
                    "upper": {"type": "numeric", "alias": "upper"},
                    "scale": {"type": "numeric", "alias": "scale"},
                },
            },
            "_scalarsve_out": {
                "alias": "Output Variable/Equation Scalars",
                "symnames": ["z"],
                "symtext": ["total transportation costs in thousands of dollars"],
                "symtypes": ["variable"],
                "headers": {
                    "scalar": {
                        "type": "string",
                        "alias": "Scalar Name",
                    },
                    "description": {
                        "type": "string",
                        "alias": "Scalar Description",
                    },
                    "level": {"type": "numeric", "alias": "Level"},
                    "marginal": {
                        "type": "numeric",
                        "alias": "Marginal",
                    },
                    "lower": {"type": "numeric", "alias": "Lower"},
                    "upper": {"type": "numeric", "alias": "Upper"},
                    "scale": {"type": "numeric", "alias": "Scale"},
                },
            },
        },
    }

    _ = Parameter(
        m,
        name="table_with_domain_forwarding",
        domain=[i, j],
        records=distances,
        is_miro_input=True,
        is_miro_table=True,
        domain_forwarding=True,
    )
    with pytest.raises(ValidationError):
        encoder.write_json()

    m2 = Container()
    i2 = Set(
        m2,
        name="i2",
        records=["seattle", "san-diego"],
        description="canning plants",
    )
    j2 = Set(
        m2,
        name="j2",
        records=["new-york", "chicago", "topeka"],
        description="markets",
        is_miro_input=True,
    )
    _ = Parameter(
        m2,
        name="last_item_miro_input",
        domain=[i2, j2],
        records=distances,
        is_miro_input=True,
        is_miro_table=True,
    )
    encoder = MiroJSONEncoder(m2)
    with pytest.raises(ValidationError):
        encoder.write_json()

    m3 = Container()
    i3 = Set(m3, "i3", records=["i3"])
    _ = Parameter(
        m3,
        name="dimension_small",
        domain=i3,
        records=[("i3", 2)],
        is_miro_input=True,
        is_miro_table=True,
    )
    encoder = MiroJSONEncoder(m3)
    with pytest.raises(ValidationError):
        encoder.write_json()

    m4 = Container()
    i4 = Set(m4, "i4", records=["i4"])
    _ = Parameter(
        m4,
        name="last_domain_str",
        domain=[i4, "bla"],
        records=[("i4", "bla", 2)],
        is_miro_input=True,
        is_miro_table=True,
    )
    encoder = MiroJSONEncoder(m4)
    with pytest.raises(ValidationError):
        encoder.write_json()

    m5 = Container()
    i5 = Set(m5, "i5", records=["i1", "i2"])
    _ = Set(m5, "i6", domain=i5, records=["i1"], is_miro_input=True)
    _ = Parameter(m5, "a", domain=["*", "*"], is_miro_input=True)
    encoder = MiroJSONEncoder(m5)
    generated_json = encoder.write_json()
    assert generated_json == {
        "modelTitle": "GAMSPy App",
        "inputSymbols": {
            "a": {
                "alias": "a",
                "symtype": "parameter",
                "headers": {
                    "uni": {
                        "type": "string",
                        "alias": "uni",
                        "domain": "*",
                        "domainDefining": False,
                    },
                    "uni#1": {
                        "type": "string",
                        "alias": "uni#1",
                        "domain": "*",
                        "domainDefining": False,
                    },
                    "value": {"type": "numeric", "alias": "a"},
                },
            },
            "i6": {
                "alias": "i6",
                "symtype": "set",
                "headers": {
                    "i5": {
                        "type": "string",
                        "alias": "i5",
                        "domain": "i5",
                        "domainDefining": False,
                    },
                    "element_text": {
                        "type": "string",
                        "alias": "element_text",
                    },
                },
            },
        },
        "outputSymbols": {},
    }


def test_non_init(directory):
    miro_gdx_in = os.path.join(directory, "miro_models", "_miro5_gdxin_.gdx")
    miro_gdx_out = os.path.join(directory, "miro_models", "_miro5_gdxout_.gdx")

    subprocess_env = os.environ.copy()
    subprocess_env["MIRO"] = "0"
    subprocess_env["GAMS_IDC_GDX_INPUT"] = miro_gdx_in
    subprocess_env["GAMS_IDC_GDX_OUTPUT"] = miro_gdx_out

    process = subprocess.run(
        [
            sys.executable,
            directory + os.sep + "miro_models" + os.sep + "miro5.py",
        ],
        env=subprocess_env,
        capture_output=True,
        text=True,
    )
    print(process.stdout)
    assert process.returncode == 0, process.stderr


def test_miro_in(directory):
    miro_gdx_in = os.path.join(directory, "miro_models", "_miro5_gdxin_.gdx")

    subprocess_env = os.environ.copy()
    subprocess_env["GAMS_IDC_GDX_INPUT"] = miro_gdx_in

    # m.in_miro = True
    process = subprocess.run(
        [
            sys.executable,
            directory + os.sep + "miro_models" + os.sep + "miro6.py",
        ],
        env=subprocess_env,
        capture_output=True,
        text=True,
    )
    assert process.returncode == 0, process.stderr

    subprocess_env = os.environ.copy()

    # m.in_miro = False
    process = subprocess.run(
        [
            sys.executable,
            directory + os.sep + "miro_models" + os.sep + "miro6.py",
        ],
        env=subprocess_env,
        capture_output=True,
        text=True,
    )
    assert process.returncode == 0, process.stderr


@pytest.mark.skipif(
    platform.system() != "Linux" or sys.version_info.minor != 9,
    reason="Run miro tests",
)
def test_args(directory):
    script_path = os.path.join(directory, "miro_models", "miro10.py")
    subprocess_env = os.environ.copy()
    subprocess_env["MIRO"] = "1"
    command = [
        sys.executable,
        script_path,
        "--my-kwarg",
        "bla",
        "a",
        "b",
        "c",
        "d",
    ]
    process = subprocess.run(
        command,
        capture_output=True,
        text=True,
        env=subprocess_env,
    )

    assert process.returncode == 0, process.stderr


def test_miro_protect(container):
    m = container
    m = Container()

    i = Set(m, name="i", is_miro_input=True)
    with pytest.raises(ValidationError):
        i.setRecords(["i1", "i2"])

    with pytest.raises(ValidationError):
        i["i1"] = True

    f = Parameter(
        m,
        name="f",
        description="supply of commodity at plant i (in cases)",
        records=5 if not m.in_miro else None,
        is_miro_input=True,
    )

    with pytest.raises(ValidationError):
        f.setRecords(6)

    with pytest.raises(ValidationError):
        f[...] = 5

    m = Container(options=Options(miro_protect=False))
    f = Parameter(
        m,
        name="f",
        description="supply of commodity at plant i (in cases)",
        records=5 if not m.in_miro else None,
        is_miro_input=True,
    )
    f.setRecords(6)


def test_domain_violation(directory):
    script_path = os.path.join(directory, "miro_models", "miro11.py")
    gdxin_path = os.path.join(directory, "miro_models", "_miro11_gdxin_.gdx")
    subprocess_env = os.environ.copy()
    subprocess_env["GAMS_IDC_GDX_INPUT"] = gdxin_path
    process = subprocess.run(
        [sys.executable, script_path],
        capture_output=True,
        text=True,
        env=subprocess_env,
    )

    assert process.returncode == 0, process.stderr


def test_drop_domain_violations(tmp_path):
    gdx_in = tmp_path / "miro_in.gdx"
    c = Container()
    i = Set(c, "i", records=["a", "b", "zz"])
    Parameter(c, "p", domain=i, records=[("a", 1), ("zz", 2)])
    Parameter(c, "q", domain=i, records=[("b", 3)])
    c.write(str(gdx_in))

    script = tmp_path / "model.py"
    script.write_text(
        "import gamspy as gp\n"
        "from gamspy.exceptions import DomainViolationError\n"
        "m = gp.Container()\n"
        "i = gp.Set(m, 'i', records=['a', 'b'])\n"
        "p = gp.Parameter(m, 'p', domain=i, is_miro_input=True, drop_domain_violations=True)\n"
        "assert p.toList() == [('a', 1.0)], p.toList()\n"
        "m2 = gp.Container()\n"
        "i = gp.Set(m2, 'i', records=['a', 'b'])\n"
        "try:\n"
        "    gp.Parameter(m2, 'p', domain=i, is_miro_input=True)\n"
        "except DomainViolationError as e:\n"
        "    assert e.violations['p'].values.tolist() == [['zz', 2.0]]\n"
        "p = m2['p']\n"
        "q = gp.Parameter(m2, 'q', domain=i, is_miro_input=True)\n"
        "r = gp.Parameter(m2, 'r', domain=i)\n"
        "r[i] = p[i] + q[i]\n"
        "assert p.toList() == [], p.toList()\n"
        "assert r.toList() == [('b', 3.0)], r.toList()\n"
    )
    process = subprocess.run(
        [sys.executable, script],
        capture_output=True,
        text=True,
        env={**os.environ, "GAMS_IDC_GDX_INPUT": str(gdx_in)},
        cwd=tmp_path,
    )

    assert process.returncode == 0, process.stderr


@pytest.mark.parametrize("ending", ["", "m.close()", "m.hibernate()"])
def test_output_gdx_written_at_exit(tmp_path, ending):
    gdx_out = tmp_path / "miro_out.gdx"
    script = tmp_path / "model.py"
    script.write_text(
        "import os\n"
        "import gamspy as gp\n"
        "m = gp.Container()\n"
        "p = gp.Parameter(m, 'p', is_miro_output=True)\n"
        "p[...] = 1\n"
        "p[...] = 2\n"
        "assert not os.path.exists(os.environ['GAMS_IDC_GDX_OUTPUT'])\n"
        f"{ending}\n"
    )
    process = subprocess.run(
        [sys.executable, script],
        capture_output=True,
        text=True,
        env={**os.environ, "GAMS_IDC_GDX_OUTPUT": str(gdx_out)},
        cwd=tmp_path,
    )

    assert process.returncode == 0, process.stderr
    c = Container(load_from=str(gdx_out))
    assert c["p"].toValue() == 2


def test_duplicate_domain():
    c = Container()
    i = Set(c, "i")
    _ = Parameter(c, "p", domain=[i, i], is_miro_input=True)

    encoder = MiroJSONEncoder(c)
    miro_dict = encoder.write_json()
    assert miro_dict == {
        "modelTitle": "GAMSPy App",
        "inputSymbols": {
            "p": {
                "alias": "p",
                "symtype": "parameter",
                "headers": {
                    "i": {
                        "type": "string",
                        "alias": "i",
                        "domain": "i",
                        "domainDefining": False,
                    },
                    "i#1": {
                        "type": "string",
                        "alias": "i#1",
                        "domain": "i",
                        "domainDefining": False,
                    },
                    "value": {"type": "numeric", "alias": "p"},
                },
            }
        },
        "outputSymbols": {},
    }


def test_domain_in_headers():
    c = Container()
    i = Set(c, "i", description="canning plants")
    j = Set(c, "j", records=["new-york", "chicago"])
    ip = Alias(c, "ip", i)
    _ = Parameter(
        c,
        "p",
        domain=[ip, "*", i],
        domain_forwarding=[False, False, True],
        is_miro_input=True,
    )
    _ = Parameter(
        c,
        "t",
        domain=[i, j],
        records=[["seattle", "chicago", 1]],
        domain_forwarding=[True, False],
        is_miro_input=True,
        is_miro_table=True,
    )

    headers = MiroJSONEncoder(c).prepare_dict()["inputSymbols"]
    assert headers["p"]["headers"] == {
        "ip": {
            "type": "string",
            "alias": "canning plants",
            "domain": "i",
            "domainDefining": False,
        },
        "uni": {
            "type": "string",
            "alias": "uni",
            "domain": "*",
            "domainDefining": False,
        },
        "i": {
            "type": "string",
            "alias": "canning plants",
            "domain": "i",
            "domainDefining": True,
        },
        "value": {"type": "numeric", "alias": "p"},
    }
    assert headers["t"]["headers"] == {
        "i": {
            "type": "string",
            "alias": "canning plants",
            "domain": "i",
            "domainDefining": True,
        },
        "new-york": {"type": "numeric", "alias": "new-york"},
        "chicago": {"type": "numeric", "alias": "chicago"},
    }


def test_gams_state_of_miro_symbol(directory):
    script_path = os.path.join(directory, "miro_models", "miro12.py")
    gdxin_path = os.path.join(directory, "miro_models", "_miro12_gdxin_.gdx")
    gdxout_path = os.path.join(directory, "miro_models", "_miro12_gdxout_.gdx")
    subprocess_env = os.environ.copy()
    subprocess_env["GAMS_IDC_GDX_INPUT"] = gdxin_path
    subprocess_env["GAMS_IDC_GDX_OUTPUT"] = gdxout_path
    process = subprocess.run(
        [sys.executable, script_path],
        capture_output=True,
        text=True,
        env=subprocess_env,
    )

    assert process.returncode == 0, process.stderr


def test_miro_args():
    with tempfile.TemporaryDirectory() as dir:
        model = pathlib.Path(dir) / "test.py"
        with open(model, "w") as file:
            file.write("import gamspy as gp\nm = gp.Container()")

        path = pathlib.Path(dir) / "miro.exe"
        path.touch()

        process = subprocess.run(
            [sys.executable, "-m", "gamspy", "run", "miro", "--path", "test.exe"],
            capture_output=True,
            text=True,
            encoding="utf8",
        )

        # miro does not exist in the path
        assert process.returncode != 0
        assert "'test.exe' does not exist" in process.stderr.replace(
            os.linesep, ""
        ).replace("\n", "")

        # miro.exe exists
        process = subprocess.run(
            [sys.executable, "-m", "gamspy", "run", "miro", "--path", path],
            capture_output=True,
            text=True,
            encoding="utf8",
        )
        assert process.returncode != 0
        assert "--model must be provided to run MIRO" in process.stderr.replace(
            os.linesep, ""
        ).replace("\n", "")


def test_column_names_on_miro_symbols():
    m = gp.Container()

    a = gp.Set(m, name="a", records=["1"])
    b = gp.Set(m, name="b", records=["2"])

    input_df = pd.DataFrame({"a_id": ["1"], "b_id": ["2"]})

    d = gp.Set(m, name="d", domain=[a, b], is_miro_input=True, records=input_df)
    assert d.records.columns.to_list() == ["a", "b", "element_text"]

    e = gp.Set(m, name="e", domain=[a, b], is_miro_input=False, records=input_df)
    assert e.records.columns.to_list() == ["a_id", "b_id", "element_text"]
