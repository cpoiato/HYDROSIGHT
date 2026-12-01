# HYDROSIGHT — GitHub Actions and DVC automation

## Scope

Cloudflare R2 is the sole DVC remote. Git tracks source code, EDA notebooks, tests, manifests, DVC pointers, `dvc.yaml`, and `dvc.lock`; R2 stores content-addressed data objects. The configured remote is `r2`, with URL `s3://hydrosight/dvc`, the account-specific R2 endpoint and region `auto` in `.dvc/config`.

The current pipeline uses fixed official source snapshots from October 2026 and a versioned 500 m spatial grid. It reproduces three stages: `preprocess` (five JSONL datasets), `break_history` (CSV and quality JSON), and `spatial_relationships` (sector summary JSONL). Feature engineering does not yet persist a final dataset and is not a DVC stage. Model training, acquisition of new observations, drift monitoring and retraining are not implemented by this workflow.

## One-time R2 configuration

1. In Cloudflare R2 Object Storage, use the private bucket `hydrosight`. Create bucket-scoped S3 credentials: one read-only pair and one read/write pair for authorized publication. Do not expose or commit credentials.
2. In GitHub **Settings → Secrets and variables → Actions → Secrets**, set the four repository secrets below. Use the Access Key ID and Secret Access Key, not the API token value. The read diagnostic expects 32 and 64 hexadecimal characters respectively.

| Secret | Purpose |
| --- | --- |
| `HYDROSIGHT_R2_READ_ACCESS_KEY_ID` | Read access key ID |
| `HYDROSIGHT_R2_READ_SECRET_ACCESS_KEY` | Read secret access key |
| `HYDROSIGHT_R2_WRITE_ACCESS_KEY_ID` | Publication access key ID |
| `HYDROSIGHT_R2_WRITE_SECRET_ACCESS_KEY` | Publication secret access key |

3. Confirm the committed `.dvc/config` selects `r2` and the correct bucket endpoint. Do not put credentials in this file. Install `dvc[s3]`.
4. Open **Actions → HYDROSIGHT DVC Pipeline → Run workflow**, select `main` and `validate`. Inspect read-only ListObjectsV2, HeadObject and GetObject diagnostics, pipeline reproduction, tests, lockfile stability and remote status.
5. Only after successful validation, set repository variable `HYDROSIGHT_DVC_ENABLED` to `true` under **Settings → Secrets and variables → Actions → Variables** to enable selective publication after relevant pushes to main.
6. Allow GitHub Actions to create pull requests under **Settings → Actions → General**, if required by repository policy. Review generated PRs before merging.

## Workflow behavior

| Trigger | Behavior |
| --- | --- |
| Push or pull request | Ordinary HYDROSIGHT CI checks Python syntax, tests and six notebook structures, without R2 credentials. |
| Manual `validate` | Read-only R2 diagnostic, pull, reproduce, tests, quality checks, unchanged lockfile requirement, remote status. |
| Manual `preview` | Reproduce on selected branch with read credentials; report whether publication would be needed, without uploading or opening a PR. |
| Manual `publish` on main | Reproduce and validate; publish to R2 using write credentials only if tracked DVC metadata changed, then open a review PR. |
| Relevant push to main with variable enabled | Same selective publish process. |

There is no scheduled execution. No ordinary pull request invokes the remote-data workflow automatically. No automatic merge, synthetic production data, new source ingestion or model retraining is performed. Only changed `dvc.lock` and `data/pipeline/.gitignore` are staged by the automated publication workflow. Review CI results, including when PRs created by `GITHUB_TOKEN` do not trigger additional workflows.

## Local reproduction (macOS)

From the repository root, use Python 3.13:

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install "dvc[s3]" pytest numpy pandas geopandas shapely nbformat "pyOpenSSL==25.3.0"
python -m pip check
```

Use bucket-scoped credentials from your secure credential store or enter them in zsh without echoing:

```bash
read -rs 'AWS_ACCESS_KEY_ID?R2 Access Key ID: '; echo
read -rs 'AWS_SECRET_ACCESS_KEY?R2 Secret Access Key: '; echo
export AWS_ACCESS_KEY_ID AWS_SECRET_ACCESS_KEY
unset AWS_SESSION_TOKEN
dvc remote list
dvc pull -r r2
bash scripts/verify_dvc_pipeline.sh validate
dvc status
dvc status -c
dvc dag
```

Expected: the only remote is `r2`; the three committed stages are reproducible; tests and grid/history quality checks pass. Review any change to the lockfile. Remote synchronization alone does not prove scientific validity or unchanged workspace contents.

For an intentional, reviewed publication, use write credentials, execute `dvc push -r r2`, verify `dvc status -c`, and commit only reviewed metadata on a branch for a PR. Never commit local credentials or cache objects. Unset credential environment variables at the end of the session. Respect [data licensing requirements](DATA_LICENSES.md).

## References

- [Cloudflare R2 S3 credentials](https://developers.cloudflare.com/r2/api/s3/tokens/)
- [DVC S3 storage](https://dvc.org/doc/user-guide/data-management/remote-storage/amazon-s3)
- [GitHub Actions repository settings](https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/enabling-features-for-your-repository/managing-github-actions-settings-for-a-repository)
- [Pipeline configuration](../dvc.yaml)
- [Verification script](../scripts/verify_dvc_pipeline.sh)
