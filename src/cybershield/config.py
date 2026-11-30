"""Portable paths and local Spark configuration.

Install the checkout with ``python -m pip install -e .`` before using the
notebooks. Data paths belong to the checkout, rather than the user's home.
"""

import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import sys
from urllib.parse import unquote, urlsplit


def _is_project_root(path: Path) -> bool:
    return (path / "pyproject.toml").is_file() and (
        path / "src" / "cybershield" / "config.py"
    ).is_file()


def get_project_root() -> Path:
    """Locate this checkout, including when a notebook runs from a subfolder."""
    override = os.environ.get("CYBERSHIELD_PROJECT_ROOT")
    if override:
        root = Path(override).expanduser().resolve()
        if not _is_project_root(root):
            raise FileNotFoundError(
                f"CYBERSHIELD_PROJECT_ROOT does not point to a CyberShield "
                f"checkout: {root}. It must contain pyproject.toml and "
                "src/cybershield/config.py."
            )
        return root

    cwd = Path.cwd().resolve()
    candidates = [cwd, *cwd.parents, cwd / "cybershield", Path(__file__).resolve().parents[2]]
    for candidate in candidates:
        if _is_project_root(candidate):
            return candidate

    raise FileNotFoundError(
        "Could not locate the CyberShield checkout. Launch Jupyter from the "
        "project folder, install it with 'python -m pip install -e .', or set "
        "CYBERSHIELD_PROJECT_ROOT to the checkout's absolute path."
    )


def raw_data_dir() -> Path:
    """Return the local directory where UNSW-NB15 source files belong."""
    return get_project_root() / "data" / "raw"


def _spark_file_path(path: Path) -> str:
    # Hadoop's Path(string) escapes characters itself; passing %20 would
    # create a directory literally named %20 instead of a directory with spaces.
    return unquote(path.as_uri())


def find_feature_file() -> Path:
    """Find the feature metadata, accepting the dataset's NUSW filename."""
    directory = raw_data_dir()
    matches = sorted(path for path in directory.glob("*features.csv") if path.is_file())
    if not matches:
        raise FileNotFoundError(
            f"No feature metadata file was found in {directory}. Download the "
            "UNSW-NB15 feature CSV and place it there (for example, "
            "NUSW-NB15_features.csv or UNSW-NB15_features.csv)."
        )
    if len(matches) > 1:
        raise ValueError(
            f"Multiple feature metadata files were found in {directory}: "
            + ", ".join(path.name for path in matches)
            + ". Keep one feature metadata CSV in data/raw."
        )
    return matches[0]


def storage_path(*parts: str) -> str:
    """Return a Spark file URI, or an explicitly configured HDFS URI.

    Set CYBERSHIELD_HDFS_URI to a full URI such as
    ``hdfs://localhost:8020/cybershield`` to write to an existing HDFS service.
    """
    relative = PurePosixPath(*parts)
    if (
        relative.is_absolute()
        or ".." in relative.parts
        or any(PureWindowsPath(part).is_absolute() for part in parts)
    ):
        raise ValueError("Storage path components must be relative paths without '..'.")

    hdfs_uri = os.environ.get("CYBERSHIELD_HDFS_URI", "").strip()
    if hdfs_uri:
        try:
            parsed = urlsplit(hdfs_uri)
            valid_port = parsed.port is None or 1 <= parsed.port <= 65535
            valid = (
                parsed.scheme == "hdfs"
                and bool(parsed.hostname)
                and valid_port
                and not parsed.query
                and not parsed.fragment
            )
        except ValueError:
            valid = False
        if not valid:
            raise ValueError(
                "CYBERSHIELD_HDFS_URI must be a full HDFS URI, for example "
                "hdfs://localhost:8020/cybershield."
            )
        base = hdfs_uri.rstrip("/")
        if not relative.parts:
            return base
        return base + "/" + relative.as_posix()

    return _spark_file_path(get_project_root() / "data" / Path(*relative.parts))


def create_spark_session(app_name: str = "CyberShield"):
    """Start Spark on two local threads using the active Python environment."""
    from pyspark.sql import SparkSession

    os.environ["PYSPARK_PYTHON"] = sys.executable
    os.environ.setdefault("SPARK_LOCAL_IP", "127.0.0.1")
    warehouse = get_project_root() / "data" / "spark-warehouse"
    return (
        SparkSession.builder.appName(app_name)
        .master("local[2]")
        .config("spark.driver.memory", "2g")
        .config("spark.sql.shuffle.partitions", "8")
        .config("spark.pyspark.python", sys.executable)
        .config("spark.hadoop.fs.defaultFS", "file:///")
        .config("spark.sql.warehouse.dir", _spark_file_path(warehouse))
        .getOrCreate()
    )
