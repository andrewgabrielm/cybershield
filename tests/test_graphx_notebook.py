"""Check the GraphX launcher without starting a Scala JVM."""

from contextlib import redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
import sys
import tempfile
from types import ModuleType
import unittest
from unittest.mock import MagicMock, patch


NOTEBOOK = Path(__file__).resolve().parents[1] / "notebooks" / "04_graphx_analysis.ipynb"
LAUNCH_SOURCE = next(
    "".join(cell["source"])
    for cell in json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]
    if cell["id"] == "2ed90386"
)


class GraphXLauncherTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="GraphX project with spaces ")
        self.addCleanup(temporary.cleanup)
        self.project = Path(temporary.name)
        self.spark_home = self.project / "installed packages" / "pyspark"
        (self.spark_home / "bin").mkdir(parents=True)
        shell_name = "spark-shell.cmd" if os.name == "nt" else "spark-shell"
        self.shell = self.spark_home / "bin" / shell_name
        self.shell.touch()
        self.pyspark = ModuleType("pyspark")
        self.pyspark.__file__ = str(self.spark_home / "__init__.py")

    def launch(self, output="CYBERSHIELD_GRAPHX_SUCCESS\n", exit_code=0):
        process = MagicMock()
        process.__enter__.return_value = process
        process.stdin = StringIO()
        process.stdout = StringIO(output)
        process.wait.return_value = exit_code
        namespace = {
            "os": os,
            "Path": Path,
            "project_dir": self.project,
            "HDFS": "hdfs://configured-host:8020/team",
            "scala_source": 'println("CYBERSHIELD_GRAPHX_SUCCESS")\n',
        }
        with patch.dict(sys.modules, {"pyspark": self.pyspark}):
            with patch("subprocess.Popen", return_value=process) as start_process:
                with redirect_stdout(StringIO()):
                    exec(LAUNCH_SOURCE, namespace)
                return start_process.call_args

    def test_matching_spark_home_is_explicit_even_when_paths_have_spaces(self):
        with patch.dict(os.environ, {"SPARK_HOME": "/old/spark"}):
            arguments = self.launch()
        self.assertEqual(arguments.args[0][0], str(self.shell.resolve()))
        self.assertEqual(arguments.kwargs["env"]["SPARK_HOME"], str(self.spark_home.resolve()))
        self.assertEqual(arguments.kwargs["env"]["CYBERSHIELD_HDFS_URI"], "hdfs://configured-host:8020/team")
        self.assertFalse(arguments.kwargs.get("shell", False))

    def test_echoed_scala_command_is_not_a_success_marker(self):
        with self.assertRaisesRegex(RuntimeError, "GraphX failed"):
            self.launch('scala> println("CYBERSHIELD_GRAPHX_SUCCESS")\n')

    def test_nonzero_process_status_is_rejected(self):
        with self.assertRaisesRegex(RuntimeError, "exit code 1"):
            self.launch(exit_code=1)

    def test_missing_bundled_shell_has_an_actionable_error(self):
        self.shell.unlink()
        with self.assertRaisesRegex(FileNotFoundError, "Reinstall the project"):
            self.launch()


if __name__ == "__main__":
    unittest.main()
