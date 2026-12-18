import os
import pathlib
import shutil
import subprocess
import sys

import nox

# on python >= 3.12 this will improve speed of test coverage a lot
if sys.version_info >= (3, 12):
    os.environ["COVERAGE_CORE"] = "sysmon"

# A "t" suffix is the free-threaded (no-GIL) build; uv can fetch it as
# cpython-3.x.y+freethreaded. It is exploratory here, not yet a support claim.
#
# The dev group needs numba, through cogent3, and numba needs llvmlite. On
# 3.13t neither has a free-threaded wheel and llvmlite cannot build without an
# LLVM toolchain, so 3.13t is left out. On 3.15t llvmlite has a wheel and numba
# builds from source. Adding a version means this list and the matrices named
# in the note at the top of ci.yml.
_gil_versions = [f"3.{v}" for v in range(11, 16)]
_py_versions = [*_gil_versions, "3.14t", "3.15t"]

nox.options.default_venv_backend = "uv"


def _sync_locked(session: nox.Session, *args: str) -> None:
    # installs the versions pinned in uv.lock into the session's environment,
    # so every run tests the same set. --locked fails if uv.lock is out of date
    venv = session.virtualenv.location
    session.run_install(
        "uv",
        "sync",
        "--locked",
        f"--python={venv}",
        "--group",
        "dev",
        *args,
        env={"UV_PROJECT_ENVIRONMENT": venv},
    )


@nox.session(python=False)
def fmt(session: nox.Session) -> None:
    session.run("ruff", "check", "--fix-only", ".", external=True)
    session.run("ruff", "format", ".", external=True)


@nox.session(python="3.14")
def cogdocs(session: nox.Session) -> None:
    session.install("-e", ".", "--group", "dev")
    cmnd = (
        'find docs -name "*.md" | xargs '
        "uv run --group dev --group doc cog -r -I docs/scripts"
    )
    subprocess.run(cmnd, check=True, shell=True)  # noqa: S602


def _mypy(session: nox.Session) -> None:
    # each session gets its own cache: they install different packages, and a
    # cache shared with a session where an optional extra was present hides
    # the import errors the other session exists to catch
    session.run("mypy", f"--cache-dir=.mypy_cache/{session.name}", "src/scinexus/")


@nox.session(python=_py_versions)
def type_check(session):
    _sync_locked(session)
    _mypy(session)


@nox.session(python=_py_versions)
def test_types(session):
    # mypy is installed explicitly rather than via the dev group: this session
    # deliberately type checks against runtime dependencies only. Without it
    # nox falls back to whatever mypy is on PATH, on the wrong interpreter.
    session.install("-e", ".", "mypy")
    _mypy(session)


def _run_tests(session: nox.Session) -> None:
    session.run("uv", "pip", "list")
    # doctest modules within scinexus
    session.chdir("src/scinexus")
    session.run(
        "pytest",
        "-s",
        "-x",
        "--doctest-modules",
        ".",
    )

    session.chdir("../../tests")
    session.run(
        "pytest",
        "-s",
        "-x",
        "-m",
        "not slow and not mpi",
        *session.posargs,
    )


@nox.session(python=_py_versions)
def test(session):
    _sync_locked(session)
    _run_tests(session)


# the newest releases the pyproject.toml ranges allow, rather than the versions
# pinned in uv.lock, to catch a release that breaks scinexus for users. The
# exclude-newer window in pyproject.toml still applies, so a release is tested
# once it is a week old
@nox.session(python=["3.15", "3.15t"])
def test_latest(session):
    session.install("-e", ".", "--group", "dev", "--upgrade")
    _run_tests(session)


@nox.session(python=_py_versions)
def testmpi(session):
    _sync_locked(session, "--extra", "mpi")
    session.chdir("tests")
    py = pathlib.Path(session.bin_paths[0]) / "python"
    session.run(
        "mpiexec",
        "--oversubscribe",
        "-n",
        "4",
        str(py),
        "-m",
        "mpi4py.futures",
        "-m",
        "pytest",
        "-s",
        "-x",
        "-m",
        "mpi",
        *session.posargs,
        external=True,
    )


@nox.session(python=_py_versions)
def testcov(session):
    cover_mpi = shutil.which("mpiexec") is not None
    _sync_locked(session, *(["--extra", "mpi"] if cover_mpi else []))

    cov_file = str(pathlib.Path.cwd() / ".coverage")
    session.env["COVERAGE_FILE"] = cov_file
    session.run("coverage", "erase")

    base = ["coverage", "run", "--source=scinexus"]

    # mypy via API wrapper so coverage traces plugin hook execution
    session.run(*base, "scripts/run_mypy_cov.py", "--no-incremental", "src/scinexus/")

    # doctests
    session.chdir("src/scinexus")
    session.run(*base, "--append", "-m", "pytest", "-s", "-x", "--doctest-modules", ".")

    # unit tests
    session.chdir("../../tests")
    session.run(
        *base,
        "--append",
        "-m",
        "pytest",
        "-s",
        "-x",
        "-m",
        "not mpi",
    )

    # MPI tests when mpiexec is available
    if cover_mpi:
        py = pathlib.Path(session.bin_paths[0]) / "python"
        session.run(
            "mpiexec",
            "--oversubscribe",
            "-n",
            "4",
            str(py),
            "-m",
            "mpi4py.futures",
            "-m",
            *base,
            "--append",
            "-m",
            "pytest",
            "-s",
            "-x",
            "-m",
            "mpi",
            external=True,
        )

    session.chdir("..")
    session.run("coverage", "report")
    i = 0
    while i < len(session.posargs):
        fmt = session.posargs[i]
        if fmt == "html":
            session.run("coverage", fmt, external=True)
            i += 1
            continue

        o_name = session.posargs[i + 1]
        session.run("coverage", fmt, o_name, external=True)
        i += 2


# the doc group needs zensical, which has no free-threaded wheel
@nox.session(python=_gil_versions)
def test_docs(session):
    _sync_locked(session, "--group", "doc")
    session.run("uv", "pip", "list")
    # doctest modules within scinexus
    session.chdir("docs")
    session.run(
        "pytest",
        "--markdown-docs",
        "-m",
        "markdown-docs",
        "-x",
        ".",
        "--ignore",
        "scripts",
        *session.posargs,
    )
    # the skill's runnable markdown examples, which nothing else runs. The
    # blocks marked notest are fragments and stay unrun, and llms.txt is not
    # collected at all: pytest-markdown-docs takes .md only. posargs are not
    # passed on, they name paths relative to docs/
    session.chdir("..")
    session.run(
        "pytest",
        "--markdown-docs",
        "-m",
        "markdown-docs",
        "-x",
        "skills",
    )
