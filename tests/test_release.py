"""Keep the package, its public claims and the release notes in step."""

import re
from importlib.util import find_spec
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
README = (ROOT / "README.md").read_text(encoding="utf-8")


def test_personality_scoring_is_not_shipped():
    claims = re.compile("psychopath|deception signal|risk score", re.IGNORECASE)
    published = [ROOT / "README.md", ROOT / "pyproject.toml", *ROOT.glob("blinkcounter/**/*.py")]

    found = [p.name for p in published if claims.search(p.read_text(encoding="utf-8"))]

    assert not found
    assert find_spec("blinkcounter.core.assessment") is None


def test_changelog_describes_the_packaged_version():
    project = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    changelog = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")

    version = re.search(r'^version = "(.+)"$', project, re.MULTILINE).group(1)
    latest = re.search(r"^## (\S+)", changelog, re.MULTILINE).group(1)

    assert version == latest


def test_readme_accuracy_figures_come_from_the_benchmarks():
    number = re.compile(r"\d[\d,]*(?:\.\d+)?")
    benchmarks = (ROOT / "docs" / "benchmarks.md").read_text(encoding="utf-8")
    section = README.split("## How accurate is it?\n")[1].split("\n## ")[0]
    # Release numbers name the column. They are not measurements.
    section = section.replace("0.2.2", "").replace("0.3.0", "")

    quoted = set(number.findall(section))

    assert len(quoted) > 20
    assert not quoted - set(number.findall(benchmarks))


def test_readme_works_as_the_pypi_page():
    # PyPI shows this file on its own, so relative links lead nowhere.
    targets = re.findall(r"\]\(([^)]+)\)", README)

    assert [t for t in targets if not t.startswith(("https://", "#"))] == []
