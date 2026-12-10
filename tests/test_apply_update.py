import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from installer import apply_update


class ApplyUpdateTests(unittest.TestCase):
    def test_archive_cannot_replace_user_data(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            path = root / 'Fooocus-Nova-Windows-v2.zip'
            with ZipFile(path, 'w') as archive:
                archive.writestr(f'{path.stem}/app/classic/build_info.json', '{"release_tag":"v2"}')
                archive.writestr(f'{path.stem}/data/models/user-model', 'replacement')
            with self.assertRaisesRegex(ValueError, 'вне файлов программы'):
                apply_update.stage_archive(path, root / 'staging', 'v2')
            self.assertFalse((root / 'staging/data/models/user-model').exists())

    def test_update_and_rollback_preserve_local_data_and_unmanaged_files(self):
        for fails in (False, True):
            with self.subTest(fails=fails), TemporaryDirectory() as folder:
                root = Path(folder)
                attempt = root / 'updates/v2/install-test'
                old = root / apply_update.BUILD_INFO
                old.parent.mkdir(parents=True)
                old.write_text('{"release_tag":"v1"}', encoding='utf-8')
                obsolete = old.parent / 'old-only.py'
                obsolete.touch()
                legacy_installer = root / apply_update.LEGACY_INSTALLER
                legacy_installer.write_bytes(b'old launcher')
                staging = attempt / 'staging' / apply_update.BUILD_INFO
                staging.parent.mkdir(parents=True)
                staging.write_text('{"release_tag":"v2"}', encoding='utf-8')
                data_files = [root / name for name in ('data/models/checkpoints/user.safetensors',
                                                        'data/outputs/frame.png', 'data/runtime/settings.json',
                                                        'user-notes.txt')]
                for data in data_files:
                    data.parent.mkdir(parents=True, exist_ok=True)
                    data.write_bytes(b'preserved')
                with patch.object(apply_update, 'start_server') as start, \
                        patch.object(apply_update, 'wait_for_server',
                                     side_effect=[RuntimeError('test startup failure'), None] if fails else [None]), \
                        patch.object(apply_update, 'stop_process') as stop, \
                        patch.object(apply_update.webbrowser, 'open') as browser:
                    host = 'localhost' if fails else '127.0.0.1'
                    apply_update.install_and_restart(root, attempt, 7865, 'v1', 'v2', host)
                self.assertEqual(json.loads(old.read_bytes())['release_tag'], 'v1' if fails else 'v2')
                self.assertEqual(obsolete.exists(), fails)
                kept_launcher = legacy_installer if fails else attempt / 'backup' / apply_update.LEGACY_INSTALLER
                self.assertEqual(legacy_installer.exists(), fails)
                self.assertEqual(kept_launcher.read_bytes(), b'old launcher')
                self.assertEqual(start.call_count, 2 if fails else 1)
                self.assertEqual(stop.call_count, int(fails))
                browser.assert_called_once_with(f'http://{host}:7865/')
                self.assertTrue(all(data.read_bytes() == b'preserved' for data in data_files))
                result = (root / 'updates/last-update.txt').read_text(encoding='utf-8')
                self.assertIn('Восстановлена версия 1' if fails else 'Установлена версия 2', result)
                self.assertTrue((attempt / ('rejected' if fails else 'backup') / apply_update.BUILD_INFO).is_file())
