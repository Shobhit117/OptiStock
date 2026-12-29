# OptiStock Distributed & Cloud Architecture Roadmap (Local → GCS / GCP)

> **Status:** Phase 1 Implemented (Local Disk); Phases 2–4 Planned (GCS / GCP)  
> **Scope:** Out-of-core Hive-partitioned execution on local disk (Phase 1 — **done**), followed by horizontal multi-VM execution on Google Cloud Platform (GCP) backed by Google Cloud Storage (GCS) (Phases 2–4).

---

## 1. Design Philosophy: Why "Sharded Stateless Workers" Beats Spark/Ray/Dask Here

OptiStock's compute stack is **heavily specialized**:

- **Forecasting:** Numba-compiled IRLS GLMs, multi-threaded CPU/GPU CatBoost, GPU vector-leaf XGBoost.
- **Uncertainty propagation:** Numba-compiled FFT / direct DDLT convolutions (`DDLTCalculator`).
- **Optimization:** Numba-compiled ODA coordinate search & SciPy/HiGHS LP/MILP (`solve_constrained_newsvendor`).
- **Simulation:** Numba-parallel trajectory & Monte Carlo loops (`InventorySimulator`).

Each of these workloads is already **near-C speed inside a single Python process** and is **embarrassingly parallel across independent business partitions** (stores, warehouses, regions, or `(store_id, cat_id)` training groups).

Because of this, forcing OptiStock into PySpark, Dask DataFrame, or a persistent Ray cluster introduces unnecessary serialization overhead, JVM/cluster management complexity, and fragile GPU/Numba interactions.

Instead, the cleanest cloud-native architecture for OptiStock is:

> **Uniform Partitioned Storage (Hive-style Parquet via PyArrow + `fsspec`) + Stateless Partition Workers + Manifest-Based Orchestration.**

The exact same Python worker function `run_partition(partition_key, storage_uri, ...)` runs:
1. **Locally** in a single-process loop (low RAM, one partition in memory at a time),
2. **Locally** across CPU cores (`ProcessPoolExecutor` / `joblib`), and
3. **On GCP** across $N$ ephemeral Spot/Preemptible VMs (Cloud Batch / GKE / Cloud Run Jobs) reading and writing directly to `gs://<bucket>/...`.

---

## 2. Critical Domain Insight: Coupling Boundaries Across Pipeline Stages

A subtle trap in distributed inventory pipelines is assuming every stage shares the same partition key. In OptiStock, **each stage has a natural mathematical coupling boundary**:

| Pipeline Stage | Coupled Across | Independent Across | Recommended Partition Key |
|---|---|---|---|
| **Feature Engineering** (`DiscreteTimeSeries`) | Time (`day` lags/rolling windows), and hierarchy levels if `HierarchyBlock` is used | Entities outside the highest hierarchy level | `store_id` (or `region_id` if cross-store hierarchy is used) |
| **Model Training** (`fit`) | All rows inside one `train_group` | Distinct `train_groups` | `train_groups` (e.g., `store_id` or `store_id/cat_id`) |
| **Inference & DDLT** (`predict` + `compute_ddlt`) | Horizons $h=1\dots H$ for one `(series, decision_day)` | Every `(series, decision_day)` and every `train_group` | `store_id` (or `train_groups`) |
| **Constrained Newsvendor** (`solve_constrained_newsvendor`) | All SKUs sharing a constraint (e.g., store budget/capacity on `day`) | Distinct constraint groups (`store_id`, `day`) | `store_id` (constraint scope) |
| **Inventory Simulation** (`InventorySimulator`) | Sequential time periods $t = 1 \dots T$ (stateful inventory carry-over), plus SKUs if dynamic budget constraints apply | Distinct locations (`store_id` / `warehouse_id`) | `store_id` (never shard by `day`!) |

### Architectural Implications

1. **Two Partition Levels:** Distinguish between:
   - **Data / Decision Partition Keys** (e.g., `store_id` or `warehouse_id`): the coarse unit for storage, Newsvendor, and Simulation.
   - **Training Partition Keys** (`train_groups`, e.g., `store_id` or `['store_id', 'cat_id']`): can be equal to or finer than the decision partition.
   - If `train_groups` is finer than the decision partition (e.g., training per `(store_id, cat_id)`, optimizing budget per `store_id`), a `store_id` worker can either train its categories sequentially/in-parallel or read the category-level model bundles trained by finer workers.
2. **Never Serialize `DiscreteDistribution` Python Objects to Parquet:**
   - `ddlt_df['demand_distribution']` holds Python `DiscreteDistribution` instances, which are expensive to pickle and incompatible with columnar Parquet.
   - **Preferred pattern (Fused Stage Execution):** Inside a `store_id` worker, run `Inference -> DDLT -> Newsvendor -> Simulation` in memory so `DiscreteDistribution` objects live only transiently in RAM, and only lightweight tabular outputs (forecasts, target stock levels, trajectories, KPIs) are written to Parquet.
   - **When DDLT must be persisted between stages:** Serialize in compact columnar form—either `pmf: list<float32>` + `offset: int32` (matching `PackedDDLTBundle`) or the parametric/quantile forecast table—and reconstruct on demand.
3. **Small Broadcast Tables vs. Sharded Fact Tables:**
   - **Broadcast tables** (small, read by every worker): `calendar.parquet`, `lead_time.parquet`, `events.parquet`, `feature_spec.json`.
   - **Hive-partitioned fact tables** (large, loaded one partition at a time): `sales/`, `prices/`, `economics/`, `forecasts/`, `targets/`, `simulations/`.

---

## 3. Storage Layout: Local Disk & GCS Parity

By building on **PyArrow Dataset (`pyarrow.dataset`) + `fsspec` (`gcsfs` for `gs://`, local filesystem for `file://`)**, a single `PartitionedDataset` abstraction works identically on a laptop and on GCS:

```text
<root_uri>/                                  # Local path OR gs://my-optistock-bucket/runs/2026-12/
├── manifest.json                            # Dataset schema, partition_cols, created_at, version
├── broadcast/
│   ├── calendar.parquet
│   ├── lead_time.parquet
│   └── feature_spec.json
├── inputs/
│   ├── sales/
│   │   ├── store_id=CA_1/part-0.parquet
│   │   ├── store_id=CA_2/part-0.parquet
│   │   └── ...
│   ├── prices/
│   │   ├── store_id=CA_1/part-0.parquet
│   │   └── ...
│   └── economics/
│       ├── store_id=CA_1/part-0.parquet
│       └── ...
├── artifacts/
│   └── models/
│       └── store_id=CA_1/                   # Standard OptiStock forecaster bundle
│           ├── forecaster_meta.json
│           ├── feature_spec.json
│           └── ...
└── outputs/
    ├── forecasts/
    │   └── store_id=CA_1/part-0.parquet
    ├── targets/
    │   └── store_id=CA_1/part-0.parquet
    ├── simulations/
    │   └── store_id=CA_1/part-0.parquet
    ├── kpis/
    │   └── store_id=CA_1/part-0.parquet
    └── _checkpoints/
        └── store_id=CA_1.done.json          # Atomic idempotency marker (timing, row counts, status)
```

### Key Storage Rules
- **Hive partitioning:** `col=value/` directory naming is natively understood by PyArrow, DuckDB, Polars, BigQuery External Tables, and Spark.
- **Partition pruning & column projection:** Workers read only `filters=[('store_id', '=', 'CA_1')]` and only the columns required for that stage—keeping peak RAM proportional to **1 partition**, not the full dataset.
- **Atomic writes & idempotent checkpoints:** Workers write outputs to a temporary prefix/file and rename (or write `_checkpoints/<partition>.done.json` last). If a Spot VM is preempted mid-partition, a retry safely overwrites incomplete files and skips already-completed partitions.

---

## 4. Target GCP Cloud Architecture

```mermaid
flowchart TB
    subgraph Storage["Google Cloud Storage (GCS) — Source of Truth"]
        In["gs://bucket/inputs/ (Hive Parquet)"]
        Bcast["gs://bucket/broadcast/ (Calendar, Lead Times)"]
        Models["gs://bucket/artifacts/models/"]
        Out["gs://bucket/outputs/ (Forecasts, Targets, KPIs)"]
        Ckpt["gs://bucket/outputs/_checkpoints/"]
    end

    subgraph Orchestration["Control Plane (Cloud Workflows / Airflow / CLI)"]
        Plan["1. Partition Planner\nDiscover partitions & emit work manifest"]
        Dispatch["2. Submit GCP Cloud Batch Array Job\n(TASK_COUNT = N partitions or chunks)"]
        Agg["4. Final Aggregator\nRoll up KPIs + SvgFlow HTML Report"]
    end

    subgraph Compute["GCP Cloud Batch (Spot VMs + Container from Artifact Registry)"]
        W1["Worker 0 (BATCH_TASK_INDEX=0)\nstore_id=CA_1..CA_2"]
        W2["Worker 1 (BATCH_TASK_INDEX=1)\nstore_id=TX_1..TX_2"]
        WN["Worker K (BATCH_TASK_INDEX=K)\nstore_id=WI_1..WI_2"]
    end

    In & Bcast --> Plan
    Plan --> Dispatch
    Dispatch --> W1 & W2 & WN
    In & Bcast --> W1 & W2 & WN
    W1 & W2 & WN --> Models & Out & Ckpt
    Out & Ckpt --> Agg
    Agg --> BQ["Optional: BigQuery External Tables / Looker"]
```

### Recommended GCP Services

| Layer | Recommended Service | Why |
|---|---|---|
| **Object Storage** | **Google Cloud Storage (GCS)** | Native Hive-partitioned Parquet via `pyarrow` + `gcsfs`. Zero egress within the same GCP region. |
| **Compute (Primary)** | **GCP Cloud Batch** (Array Jobs) | Purpose-built for embarrassingly parallel batch jobs. Supports **Spot VMs (60–91% cheaper)**, automatic preemption retries, custom CPU/RAM shapes, and **optional GPU attachment (L4 / T4)** for XGBoost/CatBoost training—without managing a Kubernetes cluster. |
| **Compute (Lightweight / Serverless)** | **Cloud Run Jobs** | Great for smaller CPU-only inference/simulation runs (< 32 GiB RAM, < 24h) with fast cold start and zero VM management. |
| **Container Registry** | **Artifact Registry** | Hosts a single versioned Docker image with `opti-stock[all]` + pre-warmed Numba cache (optional) + `gcsfs`. |
| **Orchestration** | **Cloud Workflows** (simple) or **Cloud Composer / Airflow** (complex schedules) | Triggers Partition Planner → Cloud Batch Job → Aggregation & SvgFlow Report generation. |
| **Analytics / BI (Optional)** | **BigQuery External Tables** | Point BigQuery directly at `gs://bucket/outputs/kpis/` with Hive partitioning enabled—instant SQL dashboards with zero ETL copy. |

### Cost & Performance Optimizations on GCP
1. **CPU vs. GPU Separation:**
   - Run **Training** (XGBoost / CatBoost) on GPU-equipped Spot VMs (`g2-standard-4` with L4 GPU) if datasets are large, OR high-CPU Spot VMs (`c3-highcpu` / `n2-standard`) for GLM / Count / small-to-medium panels.
   - Run **DDLT + Newsvendor + Simulation** on pure CPU Spot VMs (Numba + HiGHS are CPU-bound; don't pay for idle GPUs during simulation).
2. **Bin-Packing Small Partitions (Task Chunking):**
   - If you have 500 small stores, don't launch 500 separate VMs (VM boot + Numba JIT overhead dominates). Instead, launch `K = 20` tasks where each task processes 25 stores sequentially in one warm Python process (amortizing Numba compilation across all 25 stores!).
3. **Pre-warming Numba JIT Cache:**
   - Bake Numba's disk cache (`NUMBA_CACHE_DIR`) or run a tiny warm-up inside the container build / startup so workers don't recompile kernels for every partition.
4. **Co-locate Region:**
   - Keep the GCS bucket, Artifact Registry, and Cloud Batch VMs in the **same GCP region** (e.g., `us-central1` or `asia-south1`) for free, high-throughput I/O.

---

## 5. Extending `opti_stock.partitioned` to Google Cloud Storage (`gs://`)

Phase 1 was deliberately designed so that moving from local disk to GCS requires **zero changes** to `HiveDataset`, `PartitionedWorkspace`, `PartitionedPipelineRunner`, or any forecaster class (`GLMForecaster`, `CatBoost*`, `XGBoost*`, `RegimeRouterForecaster`).

### How the Plug-In Architecture Works

All I/O in `opti_stock.partitioned` goes through [`StorageBackend`](../../src/opti_stock/partitioned/storage.py) and its URI-scheme registry (`register_storage_backend` / `resolve_storage_backend`):

1. **Parquet reads & writes (`HiveDataset`):** Uses `backend.pyarrow_fs()` (`pyarrow.fs.FileSystem`) for dataset discovery/reads and `backend.write_bytes(...)` for atomic single-partition writes.
2. **Model bundle persistence (`PartitionedWorkspace.save_forecaster` / `load_forecaster`):** Uses `backend.stage_directory_for_write(remote_dir)` and `backend.stage_directory_for_read(remote_dir)`:
   - On `LocalStorageBackend`, both hooks are **zero-copy** (they yield the local directory directly).
   - On `StorageBackend` (inherited by any remote backend like GCS), they automatically yield a temporary local `Path` so existing binary model formats (CatBoost `.cbm`, XGBoost `.ubj`, GLM `.json`/`.npz`) save and load unchanged, then upload/download the directory contents to/from `gs://` on exit/enter.
3. **Worker sharding (`PartitionedPipelineRunner`):** Every stage (`run_train`, `run_inference`, `run_simulation`, `run_all`) already accepts `task_index` and `task_count` via `shard_partitions(...)`, mapping 1:1 to GCP Cloud Batch's `BATCH_TASK_INDEX` and `BATCH_TASK_COUNT` environment variables.

### Minimal Blueprint for `GCSStorageBackend`

When ready for Phase 2, add `src/opti_stock/partitioned/gcs.py` (with optional extra `gcsfs` or `pyarrow`'s native `GcsFileSystem`):

```python
from pathlib import Path
import pyarrow.fs as pafs
from opti_stock.partitioned.storage import StorageBackend, register_storage_backend


class GCSStorageBackend(StorageBackend):
    scheme: str = "gs"

    def __init__(self) -> None:
        # Option A (native C++ PyArrow): pafs.GcsFileSystem()
        # Option B (fsspec / gcsfs):
        #   import gcsfs
        #   self._fs = pafs.PyFileSystem(pafs.FSSpecHandler(gcsfs.GCSFileSystem()))
        self._fs = pafs.GcsFileSystem()

    def pyarrow_fs(self) -> pafs.FileSystem:
        return self._fs

    def normalize_path(self, uri_or_path: str | Path) -> str:
        raw = str(uri_or_path).strip()
        return raw[len("gs://") :] if raw.startswith("gs://") else raw.lstrip("/")

    def exists(self, path: str) -> bool:
        info = self._fs.get_file_info(self.normalize_path(path))
        return info.type != pafs.FileType.NotFound

    def makedirs(self, path: str) -> None:
        pass  # GCS uses flat object prefixes; no directory creation needed

    def list_dir(self, path: str) -> list[str]:
        norm = self.normalize_path(path).rstrip("/")
        if not self.exists(norm):
            return []
        infos = self._fs.get_file_info(pafs.FileSelector(norm, recursive=False))
        return sorted(info.path for info in infos)

    def read_bytes(self, path: str) -> bytes:
        with self._fs.open_input_stream(self.normalize_path(path)) as fh:
            return fh.read()

    def write_bytes(self, path: str, data: bytes) -> None:
        # GCS object writes are atomic at finalize time
        with self._fs.open_output_stream(self.normalize_path(path)) as fh:
            fh.write(data)

    def remove_tree(self, path: str) -> None:
        norm = self.normalize_path(path)
        info = self._fs.get_file_info(norm)
        if info.type == pafs.FileType.Directory:
            self._fs.delete_dir(norm)
        elif info.type == pafs.FileType.File:
            self._fs.delete_file(norm)


register_storage_backend("gs", GCSStorageBackend)
```

Once registered, switching a local pipeline to GCS is a **one-line URI change**:

```python
# Local disk (today):
ws = PartitionedWorkspace("data/runs/exp_001", partition_cols=["store_id"])

# Google Cloud Storage (Phase 2):
ws = PartitionedWorkspace("gs://my-optistock-bucket/runs/exp_001", partition_cols=["store_id"])
```

### GCS Implementation Notes to Keep in Mind
- **Authentication:** Uses Google Application Default Credentials (`gcloud auth application-default login` locally; attached Service Account IAM role on Cloud Batch VMs — no static key files needed).
- **Atomic writes:** GCS object uploads are already atomic (readers never see half-written objects), so `write_bytes` does not need temp-file renames.
- **Directory listing:** Because GCS simulates directories via `/` prefixes, `list_partitions()` only scans prefix metadata (never reads Parquet bytes).

---

## 6. Phased Implementation Roadmap

### Phase 1 — Local Out-of-Core Hive-Partitioned Framework *(Completed)*
- **Goal:** Run the full OptiStock pipeline (`partition -> train -> predict/ddlt -> newsvendor -> simulate`) on a single PC with memory bounded by **one partition at a time**.
- **Delivered:**
  1. [`src/opti_stock/partitioned/storage.py`](../../src/opti_stock/partitioned/storage.py): `StorageBackend` ABC, `LocalStorageBackend` (atomic writes + zero-copy directory staging), and URI scheme registry (`register_storage_backend`, `resolve_storage_backend`).
  2. [`src/opti_stock/partitioned/hive.py`](../../src/opti_stock/partitioned/hive.py): `HiveDataset` with `write_dataframe`, streaming out-of-core `partition_from_parquet` / `partition_from_csv`, metadata-only `list_partitions`, single-partition `read_partition(key, columns=...)`, and atomic `write_partition`.
  3. [`src/opti_stock/partitioned/workspace.py`](../../src/opti_stock/partitioned/workspace.py): `PartitionedWorkspace` managing `manifest.json`, broadcast tables, Hive input/output datasets, staged forecaster bundles, and atomic `_checkpoints/<stage>__<key>.done.json` markers.
  4. [`src/opti_stock/partitioned/runner.py`](../../src/opti_stock/partitioned/runner.py): `PartitionedPipelineRunner` supporting fused (`run_all`) and staged (`run_train`, `run_inference`, `run_simulation`) execution with `gc.collect()`, checkpoint resume, `max_workers`, and `task_index`/`task_count` sharding.
  5. [`tests/test_partitioned_framework.py`](../../tests/test_partitioned_framework.py): Unit & end-to-end parity tests verifying exact numerical equivalence with monolithic in-memory Hurdle GLM (`GLMForecaster(hurdle=True)`) across training, DDLT, constrained newsvendor, and inventory simulation.

### Phase 2 — Containerization & GCS Storage Backend *(Next)*
- **Goal:** Register `GCSStorageBackend` for `gs://` URIs and package the worker in Docker.
- **Deliverables:**
  1. Add optional `[cloud]` extras in `pyproject.toml` (`gcsfs`, `fsspec`, `google-cloud-batch`).
  2. Implement and register `GCSStorageBackend` (`src/opti_stock/partitioned/gcs.py`) following the blueprint in Section 5, plus integration tests against `fake-gcs-server` or a dev GCS bucket.
  3. Production `Dockerfile` (CPU and CUDA variants) + CLI worker entrypoint:
     ```bash
     python -m opti_stock.partitioned.worker \
       --run-uri gs://my-bucket/runs/exp_001 \
       --stage all \
       --task-index $BATCH_TASK_INDEX \
       --task-count $BATCH_TASK_COUNT
     ```
  4. Local smoke test with Docker + `fake-gcs-server`.

### Phase 3 — GCP Cloud Batch Multi-VM Execution
- **Goal:** Distribute partitions across $N$ Spot VMs on GCP with automatic retries and aggregation.
- **Deliverables:**
  1. Partition planner & deterministic sharding (`manifest.json` assigning partitions to `task_index ∈ [0, K-1]` using LPT bin-packing by partition row count to avoid stragglers).
  2. GCP Cloud Batch job spec template (JSON/Terraform/Python `google-cloud-batch` submitter) with Spot VM provisioning, max retries, and structured Cloud Logging.
  3. Final aggregator job that reads `outputs/kpis/` across all partitions and generates the unified SvgFlow HTML report (`build_pipeline_report`, `build_inventory_policy_report`).

### Phase 4 — Production Operations & Observability
- **Goal:** Turn ad-hoc batch runs into repeatable production pipelines.
- **Deliverables:**
  1. Scheduled orchestration via **Cloud Workflows** or **Airflow/Composer**.
  2. **BigQuery External Tables** over `gs://bucket/outputs/` for live SQL & BI dashboards.
  3. Run-level telemetry (per-partition wall time, peak RSS, preemption count, cost estimates) logged to `manifest_summary.parquet`.
  4. Optional **global cross-store model mode** (for users who want one global GBDT trained on sampled/distributed data, while still sharding inference, DDLT, Newsvendor, and simulation by `store_id`).

---

## 7. Open Design Decisions to Confirm

1. **Global vs. Per-Group Models in Cloud Mode:**  
   Most OptiStock workflows train per `train_groups` (e.g., per `store_id` or `(store_id, cat_id)`), which maps 1:1 to independent workers. If you also plan to train a *single global* XGBoost/CatBoost model across all stores at once, that stage would run on one large GPU VM while inference/DDLT/Newsvendor/simulation fan out across Spot CPU VMs.
2. **Partitioning Granularity:**  
   If `train_groups=['store_id', 'cat_id']` but Newsvendor budget is per `store_id`, should the default storage partition be `store_id` (simpler, zero cross-partition joins for Newsvendor/Simulation) or `store_id/cat_id` (finer parallelism for training, with a `store_id`-level gather for Newsvendor)?
3. **DuckDB / Polars vs. PyArrow + Pandas:**  
   PyArrow (`pyarrow.dataset` + `pyarrow.parquet`) is already an optional dependency (`[m5]`) and pairs natively with `pandas` and `fsspec`/`gcsfs` without adding heavy new dependencies. DuckDB can always be layered on later for ad-hoc SQL over the Hive Parquet outputs.
