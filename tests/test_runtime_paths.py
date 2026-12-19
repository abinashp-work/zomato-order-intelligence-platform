import json
import tempfile
import unittest
from pathlib import Path

from app.support import write_json


class RuntimePathTests(unittest.TestCase):
    def test_write_json_creates_parent(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "new" / "nested" / "result.json"
            write_json(path, {"status": "ok"})
            self.assertEqual(json.loads(path.read_text()), {"status": "ok"})
