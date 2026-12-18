"""tokenizers 1.0 removed Tokenizer.encode, which the blank-page gate and the
token budget call. The requirement must stay below 1.0."""
import re
from pathlib import Path

from packaging.requirements import Requirement

PYPROJECT = Path(__file__).resolve().parent.parent / "pyproject.toml"


def _tokenizers_requirement():
    for m in re.finditer(r'"(tokenizers[^"]*)"', PYPROJECT.read_text()):
        return Requirement(m.group(1))
    raise AssertionError("tokenizers is not listed in pyproject.toml")


def test_tokenizers_requirement_excludes_1x():
    spec = _tokenizers_requirement().specifier
    assert "1.0.0" not in spec
    assert "0.22.0" in spec
    assert "0.20.0" in spec


def test_installed_tokenizers_has_encode():
    from tokenizers import Tokenizer

    assert hasattr(Tokenizer, "encode")
