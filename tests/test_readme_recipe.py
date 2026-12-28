"""The recipe for an own OpenCV in README.md names each package by hand."""
import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).parent.parent


def test_the_recipe_with_another_opencv_names_all_packages():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    [recipe] = re.findall(r"--system-site-packages /venv.*?--no-deps \.", readme, re.S)
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    needed = project["dependencies"] + project["optional-dependencies"]["server"]
    names = {re.match(r"[\w.-]+(\[\w+\])?", line)[0] for line in needed} - {"opencv-python-headless"}
    assert names == {n for n in names if re.search(rf'[\s"]{re.escape(n)}[\s"><=]', recipe)}
