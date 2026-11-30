"""Exercise the ingestion notebook's input checks without starting Spark."""

from contextlib import redirect_stdout
import csv
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch


NOTEBOOK = Path(__file__).resolve().parents[1] / "notebooks" / "01_data_ingestion.ipynb"
CELLS = {
    cell["id"]: "".join(cell.get("source", []))
    for cell in json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]
}


class NotebookInputTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="cybershield notebook ")
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.metadata = self.directory / "NUSW-NB15_features.csv"

    def write_metadata(self, names, encoding="utf-8-sig", header="Name"):
        with self.metadata.open("w", encoding=encoding, newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow([header, "Description"])
            writer.writerows((name, "Source's description \u2019") for name in names)

    def load_metadata(self):
        namespace = {}
        with patch("cybershield.find_feature_file", return_value=self.metadata):
            with redirect_stdout(StringIO()):
                exec(CELLS["066d7208"], namespace)
        return namespace

    def validate_names(self, namespace):
        with redirect_stdout(StringIO()):
            exec(CELLS["15dca2b1"], namespace)

    def test_feature_encodings_and_stray_whitespace_are_handled(self):
        for encoding in ("utf-8-sig", "cp1252"):
            with self.subTest(encoding=encoding):
                names = [f"feature_{index}" for index in range(49)]
                names[0] = " ct_src_ ltm "
                self.write_metadata(names, encoding)
                namespace = self.load_metadata()
                self.validate_names(namespace)
                self.assertEqual(namespace["column_names"][0], "ct_src_ltm")
                self.assertEqual(len(namespace["column_names"]), 49)

    def test_missing_name_header_is_explained(self):
        self.write_metadata(["srcip"], header="Unexpected")
        with self.assertRaisesRegex(ValueError, "must contain a 'Name' column"):
            self.load_metadata()

    def test_invalid_feature_names_are_rejected(self):
        valid = [f"feature_{index}" for index in range(49)]
        for names, message in (
            (valid[:-1], "Expected 49"),
            ([""] + valid[1:], "nonempty"),
            (["feature_1 "] + valid[1:], "unique"),
        ):
            with self.subTest(message=message):
                self.write_metadata(names)
                with self.assertRaisesRegex(ValueError, message):
                    self.validate_names(self.load_metadata())

    def read_raw(self):
        start_spark = Mock()
        namespace = {
            "storage_path": lambda category, name: str((self.directory / name).as_uri()),
            "create_spark_session": start_spark,
        }
        with patch("cybershield.raw_data_dir", return_value=self.directory):
            try:
                exec(CELLS["d3ecb00c"], namespace)
            finally:
                start_spark.assert_not_called()

    def test_missing_raw_files_are_reported_before_starting_spark(self):
        with self.assertRaisesRegex(FileNotFoundError, "all four original"):
            self.read_raw()

    def test_empty_raw_files_are_rejected_before_starting_spark(self):
        for index in range(1, 5):
            (self.directory / f"UNSW-NB15_{index}.csv").touch()
        with self.assertRaisesRegex(ValueError, "must not be empty"):
            self.read_raw()


if __name__ == "__main__":
    unittest.main()
