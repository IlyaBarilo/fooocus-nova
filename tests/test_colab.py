import io
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from contextlib import redirect_stdout
from unittest.mock import Mock, patch

from notebooks import launch


class ColabTests(unittest.TestCase):
    def test_saved_cell_loads_current_launcher_and_stops_on_failed_update(self):
        notebook = launch.ROOT / 'notebooks/Fooocus-Nova-Colab.ipynb'
        cells = json.loads(notebook.read_text(encoding='utf-8'))['cells']
        cell, = (''.join(item['source']) for item in cells if item['cell_type'] == 'code')
        with tempfile.TemporaryDirectory() as folder, redirect_stdout(io.StringIO()) as out:
            root = Path(folder) / 'fooocus-nova'
            cell = cell.replace("'/content/fooocus-nova'", repr(str(root)))
            script = root / 'notebooks/launch.py'

            def sync(args):
                self.assertIn('https://github.com/IlyaBarilo/fooocus-nova.git', args)
                if 'clone' in args:
                    self.assertIn('--branch=main', args)
                    (root / '.git').mkdir(parents=True)
                    script.parent.mkdir()
                    script.write_text("print('first launcher')", encoding='utf-8')
                else:
                    self.assertIn('pull', args)
                    self.assertIn('--ff-only', args)
                    self.assertIn('main', args)
                    script.write_text("print('updated launcher')", encoding='utf-8')

            with patch.object(subprocess, 'check_call', side_effect=sync) as git:
                session = {}
                exec(cell, session)
                exec(cell, session)
                git.side_effect = subprocess.CalledProcessError(1, 'git')
                with self.assertRaises(subprocess.CalledProcessError):
                    exec(cell, session)
            self.assertEqual(out.getvalue().count('first launcher'), 1)
            self.assertEqual(out.getvalue().count('updated launcher'), 1)

    def test_only_restart_on_revision_change(self):
        session, open_window = {}, Mock()
        server = Mock()
        server.poll.return_value = None
        with patch.object(subprocess, 'check_output', side_effect=['old', 'old', 'new']), \
                patch.object(launch, 'prepare_python') as prepare, \
                patch.object(launch, 'start_server', return_value=server) as start, \
                patch.object(launch, 'stop_server') as stop, \
                patch.object(launch, 'follow_server', side_effect=KeyboardInterrupt) as follow, \
                redirect_stdout(io.StringIO()):
            for reconnect in (False, True, False):
                launch.main(session, open_window)
                follow.assert_called_with(server, open_window, reconnect=reconnect)
            self.assertEqual(start.call_count, 2)
            self.assertEqual(prepare.call_count, 2)
            stop.assert_called_once_with(server)
            self.assertEqual(session['nova_server_revision'], 'new')

    def test_only_offer_window_for_the_current_server(self):
        server = Mock(pid=42, returncode=0)
        server.poll.side_effect = [None, None, 0]
        open_window = Mock()
        with tempfile.TemporaryDirectory() as folder, redirect_stdout(io.StringIO()) as out:
            log = Path(folder) / 'log'
            log.write_text('Running on local URL: http://127.0.0.1:7866/\nprogress\n', encoding='utf-8')
            markers = iter(({'pid': 41, 'port': 7865}, {'pid': 42, 'port': 7866}))
            with patch.object(launch, 'LOG', log), patch.object(launch.time, 'sleep'), \
                    patch.object(launch, 'read_status', lambda path: next(markers) if path == launch.READY else {}):
                launch.follow_server(server, open_window)
            open_window.assert_called_once_with(7866, anchor_text='Открыть Fooocus Nova', skip_warning=True)
            self.assertNotIn('127.0.0.1', out.getvalue())
            self.assertIn('progress', out.getvalue())
