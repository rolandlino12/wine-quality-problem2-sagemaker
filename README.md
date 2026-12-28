# Wine Quality Prediction Using Amazon SageMaker

University machine learning assignment — **Problem 2**.

This project trains and evaluates a scikit-learn **Linear Regression** model that predicts red wine quality from physicochemical measurements. The model is trained in two ways inside **Amazon SageMaker Studio**:

- **Part A:** directly in the SageMaker Studio JupyterLab kernel (no custom container).
- **Part B:** inside a **custom Docker container** that was built and run within SageMaker Studio.

**Part C** then compares the two approaches.

> [!IMPORTANT]
> This project was completed in **Amazon SageMaker Studio** (a JupyterLab space in an AWS SageMaker domain). It was **not** completed in SageMaker Studio Lab, the free AWS service that has no Docker support.

---

## Contents

```
.
├── Wine_Quality_Problem_2_SageMaker.ipynb   # Completed notebook with the original outputs
├── winequality-red.csv                      # UCI Red Wine Quality dataset (semicolon-separated)
├── container/
│   ├── Dockerfile                           # Custom training image definition
│   ├── requirements.txt                     # Pinned Python dependencies for the image
│   └── train.py                             # Container training/evaluation script
├── artifacts/                               # Original outputs generated in SageMaker Studio
│   ├── part_a/                              # Part A: model, metrics, predictions, coefficients
│   ├── container_test/                      # Part B: volume-mounted container input/model/output
│   ├── final_model_comparison.csv
│   ├── model_performance_comparison.png     # 300-dpi chart saved by the notebook
│   └── training_time_comparison.png         # 300-dpi chart saved by the notebook
├── documentation/                           # Original Docker build and container run logs
├── images/                                  # README previews taken from the notebook outputs
├── README.md
└── .gitignore
```

The three files in `container/` are exact copies of what the notebook's `%%writefile` cells wrote. Their byte sizes (3,574 / 48 / 332 bytes) match the sizes the notebook reported during its verification step.

The PNGs in `images/` were decoded from the chart outputs already saved in the notebook. They were not regenerated. The files in `artifacts/` and `documentation/` are the original files that the notebook created in SageMaker Studio. They were exported from Studio and added to this repository unchanged. A redaction review found nothing that needed redacting (see [Security and redaction notes](#security-and-redaction-notes)).

---

## Dataset

- **Source:** [UCI Machine Learning Repository – Wine Quality](https://archive.ics.uci.edu/dataset/186/wine+quality) (red wine subset)
- **Citation:** P. Cortez, A. Cerdeira, F. Almeida, T. Matos and J. Reis. *Modeling wine preferences by data mining from physicochemical properties.* Decision Support Systems, 47(4):547–553, 2009.
- **License:** CC BY 4.0 (as listed by the UCI repository)
- **Shape:** 1,599 observations × 12 columns (11 numeric input features + `quality` target)
- **Data quality:** no missing values. There are 240 duplicate rows, which were **kept on purpose** so that this project stays consistent with Problem 1 and between Parts A and B.
- **Features:** fixed acidity, volatile acidity, citric acid, residual sugar, chlorides, free sulfur dioxide, total sulfur dioxide, density, pH, sulphates, alcohol

Most wines have a quality score of 5 (681) or 6 (638). Very few have extreme scores: 3 (10), 4 (53), 7 (199), 8 (18).

| Quality distribution | Correlation with quality |
|---|---|
| ![Quality distribution](images/quality_distribution.png) | ![Feature correlation](images/feature_correlation.png) |

Alcohol (+0.476) and volatile acidity (−0.391) have the strongest correlations with quality.

---

## Methodology (common to both approaches)

| Setting | Value |
|---|---|
| Algorithm | `sklearn.linear_model.LinearRegression` (default parameters) |
| Split | 80 / 20 with `train_test_split(test_size=0.20, random_state=42)` |
| Training / test samples | 1,279 / 320 |
| Metrics | MAE, MSE, RMSE, R² |
| Sample prediction | First row of the dataset (`7.4, 0.70, 0.00, 1.9, 0.076, 11, 34, 0.9978, 3.51, 0.56, 9.4`) |
| Serialization | `pickle`, followed by a reload-and-predict check |

Recorded environment: Python 3.13.18, NumPy 2.2.6, pandas 2.3.3, scikit-learn 1.9.1, Matplotlib 3.11.2, Boto3 1.43.117. The AWS region was `us-east-2`.

---

## Part A — Training without a custom container

The model is trained and evaluated directly in the SageMaker Studio JupyterLab kernel. The notebook saves the model and the following files to `artifacts/part_a/`: evaluation results, predictions, and coefficients.

| Actual vs. predicted | Residuals |
|---|---|
| ![Actual vs predicted](images/part_a_actual_vs_predicted.png) | ![Residuals](images/part_a_residuals.png) |

---

## Part B — Training with a custom Docker container

### Container implementation

- **`Dockerfile`:** based on `python:3.13.18-slim`. It installs the pinned dependencies and copies `train.py` to `/opt/program`. It also creates the SageMaker-style directories `/opt/ml/input/data/training`, `/opt/ml/model` and `/opt/ml/output/data`, and uses `python /opt/program/train.py` as the entrypoint.
- **`train.py`:** reads `winequality-red.csv` from `SM_CHANNEL_TRAINING`, which defaults to `/opt/ml/input/data/training`. It uses the same split, algorithm and sample as Part A. It writes `model_b.pkl` to `SM_MODEL_DIR` (default `/opt/ml/model`) and reloads it to check it. It also writes `evaluation_results_b.json/.csv`, `predictions_b.csv` and `coefficients_b.csv` to `/opt/ml/output/data`.
- **`requirements.txt`:** `numpy==2.2.6`, `pandas==2.3.3` and `scikit-learn==1.9.1`. These match the notebook kernel's versions.

### How the container was executed

> [!NOTE]
> The custom container was **built and run directly inside the SageMaker Studio JupyterLab space** through Studio's Docker integration (`DOCKER_HOST=unix:///docker/proxy.sock`). The dataset, model and output directories were shared with the container through **Docker volume mounts** (`-v`).
>
> The project **did not** push the image to Amazon ECR, store artifacts in Amazon S3, or launch a separate SageMaker managed training job (`Estimator` / `CreateTrainingJob`). All artifacts stayed on the Studio space's local file system.

The command that succeeded, as run from the notebook:

```bash
docker build --network sagemaker -t wine-quality-training:latest container/

docker run --network sagemaker --name wine-quality-test-<id> \
  -v <abs>/artifacts/container_test/input:/opt/ml/input/data/training:ro \
  -v <abs>/artifacts/container_test/model:/opt/ml/model \
  -v <abs>/artifacts/container_test/output:/opt/ml/output/data \
  wine-quality-training:latest
```

Recorded build and run details:
- Image `wine-quality-training:latest`
- Image ID `6b623d3f20ff`
- Disk usage 452 MB
- Build time 47.09 s
- Container run time 4.18 s
- Exit code 0

---

## Results (actual values from the executed notebook)

| Metric | Part A — Without container | Part B — With custom container |
|---|---|---|
| MAE | 0.5035304416 | 0.5035304416 |
| MSE | 0.3900251440 | 0.3900251440 |
| RMSE | 0.6245199308 | 0.6245199308 |
| R² | 0.4031803413 | 0.4031803413 |
| Sample prediction | 5.0483449479 | 5.0483449479 |
| Model fit time (s) | 0.102642 | 0.040027 |
| Train / test samples | 1,279 / 320 | 1,279 / 320 |

- Both approaches produced **identical metrics and sample predictions**. The absolute differences were 0 at the printed precision, and every `np.isclose` consistency check passed.
- The model explains about **40.3%** of the variance in wine quality on the test set. On average, its predictions are off by about **0.50** quality points.
- The model intercept is 14.355105. The largest coefficients by magnitude are density (−10.35), chlorides (−1.81), volatile acidity (−1.00) and sulphates (+0.84).
- The fit time was 61.00% lower in the container (0.102642 s vs 0.040027 s). This difference is only fractions of a second, so it is probably run-to-run noise rather than a real advantage of containerization.

| Metric comparison | Training time comparison |
|---|---|
| ![Performance comparison](images/model_performance_comparison.png) | ![Training time comparison](images/training_time_comparison.png) |

---

## Saved artifacts and logs

All of these files were produced by the original notebook run. Nothing was retrained or regenerated.

| Path | Contents |
|---|---|
| `artifacts/part_a/model_a.pkl` | Part A Linear Regression model (pickle, 893 bytes) |
| `artifacts/part_a/evaluation_results_a.csv` | Part A metrics, fit time, sample counts and sample prediction |
| `artifacts/part_a/predictions_a.csv` | 320 test-set rows: actual quality, predicted quality and residual |
| `artifacts/part_a/coefficients_a.csv` | Part A feature coefficients |
| `artifacts/container_test/input/winequality-red.csv` | Dataset copy that was mounted read-only into the container (identical to the root CSV) |
| `artifacts/container_test/model/model_b.pkl` | Model trained inside the container (pickle, 893 bytes) |
| `artifacts/container_test/output/evaluation_results_b.json` / `.csv` | Part B metrics written by `train.py` |
| `artifacts/container_test/output/predictions_b.csv` | Part B test-set predictions and residuals |
| `artifacts/container_test/output/coefficients_b.csv` | Part B feature coefficients |
| `artifacts/final_model_comparison.csv` | Part C comparison of the two approaches |
| `artifacts/model_performance_comparison.png` | Bar chart of MAE, MSE, RMSE and R² (300 dpi) |
| `artifacts/training_time_comparison.png` | Bar chart of fit times (300 dpi) |
| `documentation/docker_build_log.txt` | **Failed** first build: `'sagemaker' is the only user allowed network input` |
| `documentation/docker_build_retry_log.txt` | Successful rebuild with `--network sagemaker` (image `6b623d3f20ff`) |
| `documentation/container_test_retry_log.txt` | Successful volume-mounted container training run |

> [!NOTE]
> - There is no `container_test_log.txt` for the first `docker cp` attempt. That attempt failed before the notebook reached the step that writes the log, so its error is kept only in the notebook output.
> - The notebook also created an `artifacts/part_b/` directory, but nothing was ever written to it, and Git does not track empty directories.
> - `model_a.pkl` and `model_b.pkl` are not byte-for-byte identical because of floating-point differences in the last digits. Their metrics and sample predictions match to within `np.isclose` tolerance.

## Troubleshooting

The notebook intentionally **keeps the failed attempts and their original error output** as evidence, followed by the cells that fixed each problem.

| # | Issue | Root cause | Corrective action | Result |
|---|---|---|---|---|
| 1 | `docker info` failed: *failed to connect to the docker API at unix:///var/run/docker.sock* | Docker access was not enabled on the SageMaker domain | Enabled `DockerSettings.EnableDockerAccess = ENABLED` with `sagemaker:UpdateDomain`, restarted the JupyterLab app, and set `DOCKER_HOST=unix:///docker/proxy.sock` | Resolved |
| 2 | `docker build` failed: *Forbidden. Reason: [ImageBuild] 'sagemaker' is the only user allowed network input* | SageMaker Studio's Docker only allows the `sagemaker` network | Added `--network sagemaker` to `docker build` (and `docker run`) | Resolved |
| 3 | `docker cp` of the dataset failed: *io: read/write on closed pipe* | `docker cp` into a created container did not work through the Studio Docker proxy | Shared the input, model and output folders with Docker volume mounts instead | Resolved |

---

## Limitations

- **Duplicates kept.** 240 duplicate rows were left in the data. Identical rows can end up in both the training and test sets, which may make the test metrics look better than they really are.
- **Single split.** The evaluation uses one 80/20 split (`random_state=42`) without cross-validation, so the metrics may change with a different split.
- **Simple model.** Linear Regression treats the ordinal quality score as a continuous value and only explains about 40% of the variance. It is likely to overestimate low-quality wines and underestimate high-quality wines.
- **No feature scaling or engineering.** This keeps the baseline simple, but the coefficients are on very different scales. For example, density has a large coefficient because its values vary very little.
- **Timing is not a benchmark.** Fit times come from a single run each and are only a few hundredths of a second.
- **SageMaker-specific Docker setup.** The container cells depend on SageMaker Studio's Docker proxy socket and the `sagemaker` network. They also need permission to update the domain configuration.
- **Not production-style.** The project did not use ECR, S3, managed training jobs, model hosting or deployment.
- **Pickle artifacts.** Models are saved with `pickle`, which only works with compatible library versions and should only be loaded from trusted sources.

---

## Reproduction

> [!WARNING]
> Re-running the notebook produces new timings and may require changes to your AWS configuration. Enabling Docker access modifies a SageMaker domain setting, and running Studio is billed by AWS. The outputs saved in this repository come from the original run.

### Option 1: Amazon SageMaker Studio (original environment)

1. Open a JupyterLab space in an Amazon SageMaker Studio domain. **Do not use** SageMaker Studio Lab.
2. Clone this repository so that `winequality-red.csv` sits in the same folder as the notebook (the notebook uses relative paths).
3. Configure your own domain ID. The original value was redacted and replaced with a placeholder.

   ```bash
   export SAGEMAKER_DOMAIN_ID=d-xxxxxxxxxxxx   # your SageMaker domain ID
   ```

   The notebook reads this value with `os.environ.get("SAGEMAKER_DOMAIN_ID", "<your-sagemaker-domain-id>")`. It is used in two places: the cell that enables Docker access and the cell that verifies the region. Instead of setting the variable, you can replace the placeholder in those two cells. The variable must be visible to the Jupyter kernel. For example, set it in the notebook with `%env SAGEMAKER_DOMAIN_ID=d-xxxxxxxxxxxx` before those cells run.
4. Run the notebook from top to bottom.
   - The cells that enable Docker access need `sagemaker:UpdateDomain` permission. After enabling Docker access, restart the JupyterLab app.
   - The cells with the first build attempt (no `--network`) and the `docker cp` attempt are kept as troubleshooting evidence and are **expected to fail**.
5. Generated files are written to `artifacts/` (models and CSVs) and `documentation/` (Docker build and run logs). **Re-running the notebook overwrites the original files in this repository.** If you re-run it, check the new logs for environment identifiers before committing them.

### Option 2: Run the container locally (outside SageMaker)

You need a standard Docker installation. Leave out `--network sagemaker`, because that network only exists in SageMaker Studio.

```bash
docker build -t wine-quality-training:latest container/

mkdir -p artifacts/container_test/{input,model,output}
cp winequality-red.csv artifacts/container_test/input/

docker run --rm \
  -v "$PWD/artifacts/container_test/input:/opt/ml/input/data/training:ro" \
  -v "$PWD/artifacts/container_test/model:/opt/ml/model" \
  -v "$PWD/artifacts/container_test/output:/opt/ml/output/data" \
  wine-quality-training:latest
```

The pinned base image (`python:3.13.18-slim`) and package versions must still be available from Docker Hub and PyPI.

---

## Security and redaction notes

The notebook has been cleaned up for public release:

- **Redacted from recorded outputs:** the SageMaker domain ID, the domain name, the internal EC2 hostname reported by `docker info`, the Docker daemon ID and one container ID. They now appear as `[REDACTED_DOMAIN_ID]`, `[REDACTED_DOMAIN_NAME]`, `[REDACTED_INTERNAL_HOSTNAME]`, `[REDACTED_DOCKER_DAEMON_ID]` and `[REDACTED_CONTAINER_ID]`.
- **Replaced in the code:** the hardcoded domain ID now uses the `SAGEMAKER_DOMAIN_ID` environment variable and the placeholder `<your-sagemaker-domain-id>`.
- **Not present:** AWS access keys, session tokens, passwords, account IDs or ARNs. The AWS checks in the notebook only print whether credentials are available (`True`/`False`) and whether each service could be accessed.
- **`artifacts/` and `documentation/`:** scanned and found to contain no domain IDs, account IDs, ARNs, credentials, internal hostnames or AWS service URLs, so no redaction was needed. The Docker build log contains only public base-image layer digests and temporary build-container IDs, which are not sensitive. The only URLs are public ones (pip's documentation and matplotlib.org in PNG metadata).
- **Unchanged:** the model code, metrics, charts and original Markdown explanations. Three changes were made to the notebook's Markdown:
  - A publication-note cell was added below the title.
  - A *Results and Discussion* cell was added after the Part C comparison. It uses only the recorded metrics.
  - The last heading was changed from `## conclusion` to `## Final Conclusion`.
