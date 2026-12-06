"""Fixtures: the authors' reference optimizers (files in _ref/, fetched 2026-12-06 from
github.com/nikhilvyas/SOAP soap.py and github.com/KellerJordan/Muon muon.py; both MIT-licensed)."""

import sys
import types
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))


@pytest.fixture(scope="session")
def ref_soap():
    src = (HERE / "_ref" / "soap.py").read_text()
    mod = types.ModuleType("ref_soap")
    exec(compile(src, "ref_soap", "exec"), mod.__dict__)
    return mod.SOAP


@pytest.fixture(scope="session")
def ref_muon_update():
    # the reference orthogonalises in bf16; this study runs every update in fp32 (precision policy),
    # so the reference is evaluated in fp32 for the comparison.
    src = (HERE / "_ref" / "muon.py").read_text().replace("X = G.bfloat16()", "X = G.float()")
    mod = types.ModuleType("ref_muon")
    mod.__dict__["__name__"] = "ref_muon"
    exec(compile(src, "ref_muon", "exec"), mod.__dict__)
    return mod.muon_update
