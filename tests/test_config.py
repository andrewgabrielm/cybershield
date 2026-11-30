"""Check portability using disposable checkouts, without starting Spark."""

import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from urllib.parse import urlsplit
from urllib.request import url2pathname

from cybershield import config


class PortableConfigTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="cybershield config ")
        self.addCleanup(temporary.cleanup)
        self.workspace = Path(temporary.name) / "Shared workspace"
        self.root = self.workspace / "cybershield"
        (self.root / "src" / "cybershield").mkdir(parents=True)
        (self.root / "src" / "cybershield" / "config.py").touch()
        (self.root / "pyproject.toml").touch()
        (self.root / "notebooks").mkdir()
        environment = patch.dict(os.environ, {}, clear=True)
        environment.start()
        self.addCleanup(environment.stop)

    def test_checkout_is_found_from_supported_launch_directories(self):
        for directory in (self.workspace, self.root, self.root / "notebooks"):
            with self.subTest(directory=directory):
                with patch.object(Path, "cwd", return_value=directory):
                    self.assertEqual(config.get_project_root(), self.root.resolve())

    def test_moving_and_renaming_checkout_keeps_paths_portable(self):
        moved = self.workspace / "Team copy with spaces"
        self.root.rename(moved)
        with patch.object(Path, "cwd", return_value=moved / "notebooks"):
            self.assertEqual(config.get_project_root(), moved.resolve())
            self.assertEqual(config.raw_data_dir(), moved.resolve() / "data" / "raw")

    def test_root_override_is_respected_and_invalid_override_is_explained(self):
        with patch.dict(os.environ, {"CYBERSHIELD_PROJECT_ROOT": str(self.root)}):
            self.assertEqual(config.get_project_root(), self.root.resolve())
        with patch.dict(os.environ, {"CYBERSHIELD_PROJECT_ROOT": str(self.workspace)}):
            with self.assertRaisesRegex(FileNotFoundError, "CYBERSHIELD_PROJECT_ROOT"):
                config.get_project_root()

    def test_missing_feature_metadata_reports_where_to_put_it(self):
        with patch.dict(os.environ, {"CYBERSHIELD_PROJECT_ROOT": str(self.root)}):
            with self.assertRaises(FileNotFoundError) as error:
                config.find_feature_file()
        self.assertIn(str(self.root / "data" / "raw"), str(error.exception))
        self.assertIn("Download", str(error.exception))
        self.assertIn("features.csv", str(error.exception))

    def test_legacy_feature_filename_works_and_duplicates_are_reported(self):
        raw = self.root / "data" / "raw"
        raw.mkdir(parents=True)
        legacy = raw / "NUSW-NB15_features.csv"
        legacy.write_text("No.,Name,Type,Description\n", encoding="utf-8")
        with patch.dict(os.environ, {"CYBERSHIELD_PROJECT_ROOT": str(self.root)}):
            self.assertEqual(config.find_feature_file(), legacy.resolve())
            duplicate = raw / "UNSW-NB15_features.csv"
            duplicate.write_text("No.,Name,Type,Description\n", encoding="utf-8")
            with self.assertRaises(ValueError) as error:
                config.find_feature_file()
        self.assertIn(legacy.name, str(error.exception))
        self.assertIn(duplicate.name, str(error.exception))

    def test_storage_defaults_to_local_even_with_global_hadoop_config(self):
        hadoop_config = self.workspace / "hadoop config"
        hadoop_config.mkdir()
        (hadoop_config / "core-site.xml").write_text(
            "<configuration><property><name>fs.defaultFS</name>"
            "<value>hdfs://localhost:8020</value></property></configuration>",
            encoding="utf-8",
        )
        with patch.dict(
            os.environ,
            {
                "CYBERSHIELD_PROJECT_ROOT": str(self.root),
                "HADOOP_CONF_DIR": str(hadoop_config),
            },
        ):
            uri = config.storage_path("processed", "sample with spaces")
        parsed = urlsplit(uri)
        self.assertEqual(parsed.scheme, "file")
        self.assertIn("sample with spaces", uri)
        self.assertNotIn("%20", uri)
        self.assertEqual(
            Path(url2pathname(parsed.path)),
            self.root.resolve() / "data" / "processed" / "sample with spaces",
        )

    def test_hdfs_storage_keeps_spaces_for_hadoop_to_encode(self):
        with patch.dict(
            os.environ,
            {"CYBERSHIELD_HDFS_URI": "hdfs://namenode:8020/team/cybershield"},
        ):
            self.assertEqual(
                config.storage_path("processed", "sample with spaces"),
                "hdfs://namenode:8020/team/cybershield/processed/sample with spaces",
            )

    def test_hdfs_requires_explicit_full_uri(self):
        with patch.dict(
            os.environ,
            {"CYBERSHIELD_HDFS_URI": "hdfs://namenode:8020/team/cybershield/"},
        ):
            self.assertEqual(
                config.storage_path("processed", "smoke_test"),
                "hdfs://namenode:8020/team/cybershield/processed/smoke_test",
            )
        for invalid in (
            "localhost:8020/cybershield",
            "https://namenode/cybershield",
            "hdfs://",
            "hdfs://namenode:invalid/cybershield",
        ):
            with self.subTest(uri=invalid):
                with patch.dict(os.environ, {"CYBERSHIELD_HDFS_URI": invalid}):
                    with self.assertRaisesRegex(ValueError, "CYBERSHIELD_HDFS_URI"):
                        config.storage_path("processed")


if __name__ == "__main__":
    unittest.main()
