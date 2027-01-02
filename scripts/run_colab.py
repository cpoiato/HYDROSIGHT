"""Run one course notebook in the locked Python process, outside the Colab kernel."""
import argparse
import ast
import json
import os
from pathlib import Path
import sys
import subprocess

from IPython.core.interactiveshell import InteractiveShell
from IPython.utils.capture import capture_output
from matplotlib_inline.backend_inline import configure_inline_support

from verify_eda_parity import NOTEBOOKS, ROOT, adapt_cell


BOOTSTRAP = "# Initialize the HYDROSIGHT checkout"


def notebook_cells(number):
    if number in (15, 16):
        name = {15: "15_hyperparameter_search", 16: "16_final_model_validation"}[number]
        path = NOTEBOOKS / "validation" / f"{name}.ipynb"
    elif number in range(1, 15):
        prefix = "5" if number == 5 else f"{number:02}"
        path, = NOTEBOOKS.glob(f"{prefix}_*.ipynb")
    else:
        raise ValueError("Choose a notebook from 01 to 16.")
    cells = json.loads(path.read_text())["cells"]
    # The worker already has the locked kernel and initial context. The standalone
    # host bootstrap is not a scientific cell and must never run inside a worker.
    bootstrap = [c for c in cells if c["cell_type"] == "code"
                 and "".join(c["source"]).startswith(BOOTSTRAP)]
    if len(bootstrap) != 1:
        raise ValueError("Expected exactly one notebook host bootstrap.")
    return [c for c in cells if c is not bootstrap[0]]


def notebook_shell(number):
    sys.path.insert(0, str(ROOT / "src"))
    shell = InteractiveShell.instance()
    configure_inline_support(shell, "inline")
    shell.user_ns.update(candidate_root=ROOT, NOTEBOOK_ID=number, in_colab=True,
                         os=os, sys=sys, Path=Path, subprocess=subprocess)
    return shell


def execute_cell(shell, source):
    if "colab_files.download" in source or "ctx.add_basemap" in source:
        source = ast.unparse(adapt_cell(source))
    with capture_output(stdout=False, stderr=False) as captured:
        result = shell.run_cell(source)
    for output in captured.outputs:
        data = {k: v for k, v in output.data.items()
                if k in ("text/plain", "text/html", "image/png", "image/svg+xml")}
        if data:
            print("\nHYDROSIGHT_DISPLAY " + json.dumps(data), flush=True)
    result.raise_error()


def interactive(number):
    """Execute individual cells in a persistent locked worker, not the host kernel."""
    shell = notebook_shell(number)
    print("HYDROSIGHT_READY", flush=True)
    for line in sys.stdin:
        request = json.loads(line)
        try:
            execute_cell(shell, request["source"])
        except Exception:
            # IPython displays cell exceptions. Keep the namespace available for correction.
            import traceback
            traceback.print_exc()
            success = False
        else:
            success = True
        print("\nHYDROSIGHT_RESULT " + json.dumps({"id": request["id"], "ok": success}), flush=True)


def run(number):
    cells = notebook_cells(number)
    shell = notebook_shell(number)
    for index, cell in enumerate(cells, 1):
        source = "".join(cell["source"])
        if cell["cell_type"] != "code":
            if source.startswith("#"):
                print(source.splitlines()[0], flush=True)
            continue
        print(f"Notebook {number:02} | Cell {index}/{len(cells)}", flush=True)
        execute_cell(shell, source)
        print("\nHYDROSIGHT_CELL_END", flush=True)
    print(f"Notebook {number:02} completed.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("number", type=int, choices=range(1, 17))
    parser.add_argument("--interactive", action="store_true")
    args = parser.parse_args()
    (interactive if args.interactive else run)(args.number)
