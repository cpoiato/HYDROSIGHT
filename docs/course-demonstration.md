# HYDROSIGHT course demonstration

This route demonstrates the reviewed offline workflow. It does not rerun
Notebook 13, 15 or 16, perform a reserved evaluation, measure drift, publish
data or promote a model.

## 1. Start from a restarted Mac

In the isolated candidate checkout:

```sh
git switch refactor/course-simplification
git pull --ff-only origin refactor/course-simplification
bash scripts/start_hydrosight.sh
```

Confirm the printed Python version, locked distribution check, Jupyter URL and
disposable MLflow URL. The workspace is the Docker service used by PyCharm.

## 2. Show the development environment

Open the printed Jupyter URL, or configure PyCharm to use the Docker Compose
`workspace` service. Do not place secrets in the notebook or shell history.
Use the already reviewed candidate environment and its existing caches.

## 3. Show the Colab controller

Open `colab/00_HYDROSIGHT.ipynb` in a new Colab session and run the controller.
Authorize only the private course Drive and the read-only credentials required
by the controller. The controller pins a clean checkout to the verified branch
revision and keeps prior course revisions separate.

## 4. Explain DVC and the reviewed model

Show the versioned data contract and the offline DVC recovery check. Show the
reviewed inventory-free CatBoost configuration and its existing artifact. Do
not pull a full remote directory and do not write to R2.

## 5. Show disposable MLflow/PostgreSQL

Use the candidate services to show the run, parameters, tags, artifact and
idempotent registry behavior. The disposable registry is evidence of the
offline contract only. It is not production approval.

## 6. Show isolated prediction and delayed review

Use the approved prediction contract with the existing artifact and a saved
reference. Show the ordered monthly ranking, the 10% selection budget and the
six-month delayed-performance review. Explain that retraining is conditional
on mature quality evidence and review, not automatic.

## 7. Show CI and recovery

Show the pull-request checks, the disposable Docker/DVC/MLflow/PostgreSQL
integration and the recovery test after an interrupted container command.
Explain that the PR is protected and that no deployment or publication is
triggered by this demonstration.

## Closing statement

The demonstration proves the reviewed offline workflow and its evidence
boundaries. It does not claim production promotion, a new reserved evaluation,
or drift validation.
