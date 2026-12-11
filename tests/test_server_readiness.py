"""A listening port must belong to the server that eval.sh started."""
import os
from pathlib import Path
import socket
import subprocess
import sys
import unittest

SCRIPT = Path(__file__).resolve().parents[1] / 'utils/wait_for_policy_server.sh'


@unittest.skipUnless(sys.platform == 'linux', 'Linux process/socket ownership check')
class ReadinessTests(unittest.TestCase):
    def test_owned_listener_and_occupied_port(self):
        with socket.socket() as listener:
            listener.bind(('127.0.0.1', 0))
            listener.listen()
            port = str(listener.getsockname()[1])
            own = subprocess.run(['bash', str(SCRIPT), '127.0.0.1', port,
                                  str(os.getpid()), 'fixture', '0'], capture_output=True, text=True)
            self.assertEqual(own.returncode, 0, own.stdout + own.stderr)
            with subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)']) as loading:
                try:
                    other = subprocess.run(['bash', str(SCRIPT), '127.0.0.1', port,
                                            str(loading.pid), 'fixture', '0'],
                                           capture_output=True, text=True)
                    self.assertNotEqual(other.returncode, 0)
                    self.assertIn('belongs to another process', other.stderr)
                finally:
                    loading.terminate()
