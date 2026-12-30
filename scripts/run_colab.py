"""Run one course notebook in the locked Python process, outside the Colab kernel."""
import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import sys
import subprocess

from IPython.core.interactiveshell import InteractiveShell
from IPython.utils.capture import capture_output
from matplotlib_inline.backend_inline import configure_inline_support

from verify_eda_parity import NOTEBOOKS, ROOT, adapt_cell


def notebook_cells(number):
    if number == 15:
        # Only the reviewed development cells may reach the course worker.
        raw = (NOTEBOOKS / "validation/15_retrospective_validation.ipynb").read_bytes()
        if hashlib.sha256(raw).hexdigest() != "ca69d345ea7f919054dd757ab71b007886fcc3de9ce2472193c6ed774d7b8e61":
            raise ValueError("Review Notebook 15 changes before enabling its development cells.")
        return json.loads(raw)["cells"][:7]
    if number not in range(1, 15):
        raise ValueError("Choose a notebook from 01 to 15.")
    prefix = "5" if number == 5 else f"{number:02}"
    path, = NOTEBOOKS.glob(f"{prefix}_*.ipynb")
    cells = json.loads(path.read_text())["cells"]
    first = next(i for i, cell in enumerate(cells) if cell["cell_type"] == "code")
    setup = "".join(cells[first]["source"])
    marker = "from hydrosight.eda.candidate_notebook import"
    if marker not in setup or f"NOTEBOOK_ID = {number}\n" not in setup:
        raise ValueError("Unexpected notebook initialization.")
    # Keep each notebook's initialization and mode settings after environment setup.
    cells[first]["source"] = setup[setup.index(marker):].splitlines(True)
    return cells


def run(number):
    cells = notebook_cells(number)
    sys.path.insert(0, str(ROOT / "src"))
    shell = InteractiveShell.instance()
    configure_inline_support(shell, "inline")
    shell.user_ns.update(candidate_root=ROOT, NOTEBOOK_ID=number, in_colab=True,
                         os=os, sys=sys, Path=Path, subprocess=subprocess)
    for index, cell in enumerate(cells, 1):
        source = "".join(cell["source"])
        if cell["cell_type"] != "code":
            if source.startswith("#"):
                print(source.splitlines()[0], flush=True)
            continue
        print(f"Notebook {number:02} | Cell {index}/{len(cells)}", flush=True)
        if "colab_files.download" in source or "ctx.add_basemap" in source:
            source = ast.unparse(adapt_cell(source))
        with capture_output(stdout=False, stderr=False) as captured:
            result = shell.run_cell(source)
        result.raise_error()
        for output in captured.outputs:
            data = {k: v for k, v in output.data.items()
                    if k in ("text/plain", "text/html", "image/png", "image/svg+xml")}
            if data:
                print("\nHYDROSIGHT_DISPLAY " + json.dumps(data), flush=True)
        print("\nHYDROSIGHT_CELL_END", flush=True)
    print(f"Notebook {number:02} completed.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("number", type=int, choices=range(1, 16))
    run(parser.parse_args().number)
