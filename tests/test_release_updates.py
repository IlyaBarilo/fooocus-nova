import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from types import SimpleNamespace

from app.classic import release_updates, ui_desktop


class ReleaseUpdatesTests(unittest.TestCase):
    def test_queued_update_accepts_local_origin_and_rejects_another_site(self):
        request = SimpleNamespace(client=SimpleNamespace(host='127.0.0.1'), url='ws://127.0.0.1:7865/queue/join',
                                  headers=SimpleNamespace(origin='http://127.0.0.1:7865'))
        self.assertTrue(ui_desktop.local_request(request))
        request.headers.origin = 'http://localhost:9000'
        self.assertFalse(ui_desktop.local_request(request))

    def test_latest_checks_both_assets_and_compares_all_parts(self):
        release = {
            'tag_name': 'v1.10.2.3',
            'assets': [
                {'name': 'Fooocus-Nova-Windows-v1.10.2.3.zip', 'state': 'uploaded', 'size': 100},
                {'name': 'Fooocus-Nova-Windows-v1.10.2.3.zip.sha256', 'state': 'uploaded'},
            ],
        }
        with patch.object(release_updates, 'read_github', return_value=json.dumps(release)) as request:
            latest = release_updates.latest_release()
        request.assert_called_once_with(release_updates.LATEST, missing_ok=True)
        self.assertEqual((latest.version, latest.size), ('1.10.2.3', 100))
        for older in ('1.9', '1.10.2.2', None):
            self.assertTrue(latest.newer_than(older))
        for current in ('1.10.2.3', '1.10.3', '2'):
            self.assertFalse(latest.newer_than(current))
        self.assertFalse(release_updates.WindowsRelease('v1', '1', 100).newer_than('1.0.0'))

        release['assets'].pop()
        with patch.object(release_updates, 'read_github', return_value=json.dumps(release)):
            self.assertIsNone(release_updates.latest_release().size)

    def test_no_published_release(self):
        missing = SimpleNamespace(returncode=0, stdout=b'{}\n404')
        with patch.object(release_updates.subprocess, 'run', return_value=missing):
            self.assertIsNone(release_updates.latest_release())

    def test_download_accepts_only_the_verified_archive(self):
        payload = b'valid archive fixture'
        release = release_updates.WindowsRelease('v1.2', '1.2', len(payload))
        checksum = (hashlib.sha256(payload).hexdigest() + f'  {release.filename}\n').encode('ascii')

        with TemporaryDirectory() as folder, patch.object(release_updates, 'UPDATE_DIR', Path(folder)):
            path = Path(folder) / release.tag / release.filename
            with patch.object(release_updates, 'read_github', return_value=b'invalid checksum'), \
                    patch.object(release_updates.install, 'curl_status') as curl:
                with self.assertRaisesRegex(ValueError, 'Некорректная контрольная сумма'):
                    release_updates.download_release(release)
                curl.assert_not_called()

            for content in (b'x' * len(payload), payload):
                def transfer(args, part, callback):
                    self.assertEqual(args[-1], f'{release_updates.DOWNLOADS}/{release.tag}/{release.filename}')
                    part.write_bytes(content)
                    return 0

                with patch.object(release_updates, 'read_github', return_value=checksum), \
                        patch.object(release_updates.install, 'curl_status', side_effect=transfer):
                    if content != payload:
                        with self.assertRaisesRegex(ValueError, 'SHA-256'):
                            release_updates.download_release(release)
                        self.assertFalse(path.exists())
                    else:
                        self.assertEqual(release_updates.download_release(release), path)
                        self.assertEqual(path.read_bytes(), payload)
                        self.assertEqual(path.with_suffix('.zip.sha256').read_bytes().split(), checksum.split())
