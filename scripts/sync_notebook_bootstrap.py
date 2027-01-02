"""Generate the small host bootstrap from the common course launcher.

Only setup cells change. Scientific source, outputs, and metadata are retained.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BOOKS = ROOT / "src/hydrosight/eda/notebooks"
HOST = ROOT / "scripts/colab_course.py"
MARKER = "# Initialize the HYDROSIGHT checkout"

def bootstrap(number):
    source = HOST.read_text()
    checkout = source[source.index("def secret("):source.index("def open_store(")].rstrip()
    header = f'''{MARKER} (Docker or Google Colab)
NOTEBOOK_ID = {number}
GPU_DETECTION = False #@param {{type:"boolean"}}
PARALLEL_RF_FOLDS = False #@param {{type:"boolean"}}
'''
    if number == 16:
        header += 'CONFIRM_FINAL_EVALUATION = False #@param {type:"boolean"}\n'
    header += '''
import os
import subprocess
import sys
from pathlib import Path

if "_hydrosight_stop" in globals():
    _hydrosight_stop()

in_colab = os.environ.get("HYDROSIGHT_CONTAINER") != "1"
if in_colab:
    import base64
    import importlib.util
    from google.colab import userdata
'''
    text = header + "\n" + "\n".join("    " + line if line else "" for line in checkout.splitlines()) + "\n"
    if number == 16:
        text += '''
    if not CONFIRM_FINAL_EVALUATION:
        raise RuntimeError("Confirm final evaluation in this cell before continuing.")
'''
    text += '''
    selection = checkout()
    candidate_root = selection[1]
    helper = candidate_root / "scripts/colab_course.py"
    if not helper.is_file():
        raise RuntimeError("The standalone launcher is missing from this revision.")
    spec = importlib.util.spec_from_file_location("_hydrosight_course_host", helper)
    course = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(course)
    course.stop_direct_session(get_ipython())
    session = course.DirectSession(NOTEBOOK_ID, selection, gpu=GPU_DETECTION,
                                   parallel_rf=PARALLEL_RF_FOLDS,
                                   confirm=globals().get("CONFIRM_FINAL_EVALUATION", False))
    course.attach_direct_session(get_ipython(), session)
else:
    candidate_root = Path(os.environ.get("HYDROSIGHT_ROOT", "/workspace")).resolve()
    if not (candidate_root / "src/hydrosight").is_dir():
        raise RuntimeError("Open the HYDROSIGHT Docker workspace.")
    sys.path.insert(0, str(candidate_root / "src"))
'''
    if number == 16:
        text += '''
    if not CONFIRM_FINAL_EVALUATION or not os.environ.get("NB16_OUTPUT"):
        raise RuntimeError("Confirm final evaluation and select a new NB16_OUTPUT directory.")
    if Path(os.environ["NB16_OUTPUT"]).exists():
        raise FileExistsError("Existing final validation. Review saved results before proceeding.")
'''
    return text

def main():
    controller = ROOT / "colab/00_HYDROSIGHT.ipynb"
    book = json.loads(controller.read_text())
    source = HOST.read_text().split("\nclass DirectSession:", 1)[0].rstrip()
    book["cells"][1]["source"] = source.splitlines(True)
    controller.write_text(json.dumps(book, ensure_ascii=False, indent=1) + "\n")
    for path in sorted(BOOKS.rglob("*.ipynb")):
        number = int(path.name.split("_", 1)[0])
        book = json.loads(path.read_text())
        index = next(i for i, c in enumerate(book["cells"]) if c["cell_type"] == "code")
        cell = book["cells"][index]
        old = "".join(cell["source"])
        if old.startswith(MARKER) and "course.attach_direct_session" in old:
            cell["source"] = bootstrap(number).splitlines(True)
        else:
            # Keep every scientific line after the old setup, unchanged. The
            # two validation notebooks have no old self-contained host setup.
            if number <= 14:
                old = old[old.index("from hydrosight.eda.candidate_notebook import"):]
            elif number == 15:
                start = old.index("roots = ")
                end = old.index("from hydrosight.eda.candidate_notebook import")
                old = old[:start] + "project = candidate_root\n" + old[end:]
            elif number == 16:
                old = old.replace("Open controller 00 and select 16 to authorize final validation.",
                                  "Explicit final evaluation authorization is required.")
            cell["source"] = old.splitlines(True)
            initial = {"cell_type": "code", "metadata": {}, "execution_count": None,
                       "outputs": [], "source": bootstrap(number).splitlines(True)}
            if book["nbformat_minor"] >= 5:
                initial["id"] = f"hydrosight-init-{number:02}"
            book["cells"].insert(index, initial)
        path.write_text(json.dumps(book, ensure_ascii=False, indent=1) + "\n")

if __name__ == "__main__":
    main()
