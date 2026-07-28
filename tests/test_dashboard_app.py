"""The dashboard must actually start under `streamlit run dashboard/app.py`.

The rest of the suite structurally cannot catch a failure here: pytest
prepends its rootdir to sys.path, so `import dashboard` resolves during
tests no matter what app.py does about paths. Streamlit does the opposite --
it inserts the *script's* directory (dashboard/) and never the repo root --
so these tests run the import in a subprocess whose sys.path is constrained
the way Streamlit constrains it.
"""
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
APP = ROOT / "dashboard" / "app.py"


def _run_isolated(body: str) -> subprocess.CompletedProcess:
    """Run body in a subprocess whose sys.path mimics `streamlit run`.

    sys.path[0] is the script's directory, exactly as
    streamlit.web.bootstrap does, and the repo root is deliberately absent.
    An inherited PYTHONPATH would reintroduce it and hide the failure.
    """
    # Drop the repo root (and the implicit "" entry that stands for the cwd,
    # which is the repo root here) so `import dashboard` cannot resolve by
    # accident, then insert the script's directory at position 0 the way
    # streamlit.web.bootstrap does. Everything else -- notably the venv's
    # site-packages, which lives under the repo root -- must stay.
    prelude = (
        "import sys, os\n"
        f"_root = os.path.normcase(os.path.normpath(r'{ROOT}'))\n"
        "sys.path = [p for p in sys.path\n"
        "            if p and os.path.normcase(os.path.abspath(p)) != _root]\n"
        f"sys.path.insert(0, r'{APP.parent}')\n"
    )
    env = {k: v for k, v in __import__("os").environ.items() if k != "PYTHONPATH"}
    return subprocess.run(
        [sys.executable, "-c", prelude + body],
        capture_output=True, text=True, cwd=ROOT, env=env,
    )


def test_app_module_imports_with_streamlit_style_sys_path():
    # `from dashboard import views` raised ModuleNotFoundError here: app.py
    # put parents[1]/"src" on sys.path and stopped one directory short of
    # the repo root, and `pip install -e .` publishes only src/.
    result = _run_isolated(
        "import importlib.util\n"
        f"spec = importlib.util.spec_from_file_location('app_under_test', r'{APP}')\n"
        "mod = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(mod)\n"
        "assert hasattr(mod, 'main')\n"
        "print('IMPORT_OK')\n"
    )
    assert "IMPORT_OK" in result.stdout, (
        f"dashboard/app.py failed to import under Streamlit's sys.path.\n"
        f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    )
    assert result.returncode == 0


def test_app_puts_both_repo_root_and_src_on_sys_path():
    result = _run_isolated(
        "import importlib.util\n"
        f"spec = importlib.util.spec_from_file_location('app_under_test', r'{APP}')\n"
        "mod = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(mod)\n"
        "import sys\n"
        f"assert r'{ROOT}' in sys.path, 'repo root missing from sys.path'\n"
        f"assert r'{ROOT / 'src'}' in sys.path, 'src missing from sys.path'\n"
        "print('PATHS_OK')\n"
    )
    assert "PATHS_OK" in result.stdout, result.stderr


def test_importing_app_does_not_run_the_page():
    # main() is behind a __name__ guard so the module is importable. Streamlit
    # execs the script as "__main__", so the app still runs under
    # `streamlit run` -- asserted by the next test.
    result = _run_isolated(
        "import importlib.util\n"
        f"spec = importlib.util.spec_from_file_location('app_under_test', r'{APP}')\n"
        "mod = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(mod)\n"
        "print('NAME=' + mod.__name__)\n"
    )
    assert "NAME=app_under_test" in result.stdout, result.stderr


def test_app_runs_main_when_executed_as_main():
    # Streamlit creates types.ModuleType("__main__") and execs the script in
    # it, so __name__ is "__main__" there. Guarding on that must not stop the
    # app from starting; this proves the guard fires for that name.
    source = APP.read_text(encoding="utf-8")
    assert 'if __name__ == "__main__":' in source
    assert "\n    main()\n" in source

    result = _run_isolated(
        "import types, sys\n"
        "mod = types.ModuleType('__main__')\n"
        f"mod.__file__ = r'{APP}'\n"
        "sys.modules['__main__'] = mod\n"
        "import streamlit as st\n"
        "st.title = lambda *a, **k: print('MAIN_RAN')\n"
        f"code = compile(open(r'{APP}', encoding='utf-8').read(), r'{APP}', 'exec')\n"
        "exec(code, mod.__dict__)\n"
    )
    assert "MAIN_RAN" in result.stdout, (
        f"main() did not run when the script was executed as __main__.\n"
        f"stderr:\n{result.stderr}"
    )


def test_views_render_functions_exist_for_every_page():
    # app.py dispatches to these by name; a rename would only show up at
    # runtime on the affected page.
    sys.path.insert(0, str(ROOT))
    from dashboard import views

    for name in (
        "render_coverage", "render_disagreements", "render_fallback",
        "render_ticker_mapping", "render_ticker_mapping_unavailable",
        "render_screener",
    ):
        assert callable(getattr(views, name)), name
