import json
from pathlib import Path
import selectors
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class ServiceLeaseTests(unittest.TestCase):
    def test_eof_stops_owned_child_and_leaves_unrelated_process(self):
        with tempfile.TemporaryDirectory() as directory:
            unrelated = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])
            owned = None
            try:
                fixture = ('import os,time; from pathlib import Path; '
                           'path=Path(os.environ["LIVINPOLICYLAB_SERVICE_READY_PATH"]); '
                           'temp=path.with_suffix(".tmp"); temp.write_text("fixture"); temp.replace(path); '
                           'time.sleep(60)')
                owned = subprocess.Popen([sys.executable, str(ROOT/'scripts/managed_policy_service.py'),
                                          '--port', '0', '--output', str(Path(directory)/'run'),
                                          '--', sys.executable, '-c', fixture],
                                         stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0)
                selector = selectors.DefaultSelector()
                selector.register(owned.stdout, selectors.EVENT_READ)
                self.assertTrue(selector.select(10), 'Supervisor did not announce startup')
                row = json.loads(owned.stdout.readline())
                self.assertEqual(row['event'], 'started')
                provenance = json.loads((Path(directory)/'run/code_provenance.json').read_text())
                self.assertIn('utils/seeding.py', provenance['source_sha256'])
                self.assertIn('policy/InternVLAN1NavDP/model.py', provenance['source_sha256'])
                self.assertTrue(selector.select(10), 'Supervisor did not announce readiness')
                self.assertEqual(json.loads(owned.stdout.readline()), dict(event='ready', server_instance_id='fixture'))
                owned.stdin.close()
                owned.wait(timeout=25)
                self.assertIsNone(unrelated.poll())
                result = json.loads((Path(directory)/'run/service_result.json').read_text())
                self.assertEqual(result['reason'], 'controller_eof')
                self.assertIsNotNone(result['returncode'])
                try:
                    stat = (Path('/proc')/str(row['pid'])/'stat').read_text()
                    self.assertEqual(stat[stat.rfind(')')+2:].split()[0], 'Z')
                except FileNotFoundError:
                    pass
                selector.close()
            finally:
                unrelated.terminate()
                unrelated.wait()
                if owned:
                    if owned.poll() is None:
                        owned.kill()
                        owned.wait()
                    owned.stdout.close()
                    owned.stderr.close()


if __name__ == '__main__':
    unittest.main()
