import hashlib
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib.util
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import Mock, patch
from zipfile import ZipFile

from app.classic import model_downloads, sdxl_setup
from app.classic import hardware_debug
from app.classic.release_version import BUILD_INFO, read_release_version, version_from_tag
from devtools.release.build_windows import build_windows

spec = importlib.util.spec_from_file_location("model_setup", Path(__file__).resolve().parents[1] / "installer/install.py")
setup = importlib.util.module_from_spec(spec)
spec.loader.exec_module(setup)


class InstallerTests(unittest.TestCase):
    def test_portable_app_contains_both_workers_and_no_user_cache(self):
        with tempfile.TemporaryDirectory() as folder:
            setup.bundle_app(Path(folder))
            root = Path(folder) / "App"
            self.assertIsNone(read_release_version(root / BUILD_INFO.relative_to(setup.ROOT)))
            for name in ("app/flux/infer.py", "app/qwen/infer.py", "Fooocus-Nova.bat", "installer/Setup.ps1",
                         "app/classic/modules/async_worker.py", "installer/parts.json",
                         "app/classic/sdxl_setup.py",
                         "app/classic/assets/nova-sky.svg", "app/classic/assets/nova-supernova.svg",
                         "app/classic/assets/nova-empty-frame.svg", "app/classic/assets/nova-tab-stars.svg",
                         "app/classic/assets/nova-icon.svg", "docs/media/interface.jpg",
                         "app/classic/span_upscale.py", "installer/CC-BY-4.0.txt",
                         "app/classic/lama_cuda.py", "app/flux/comfy_infer.py", "app/flux/comfy-requirements.txt",
                         "docs/installation.md", "docs/models.md", "docs/model-licenses.md",
                         "installer/classic-runtime.json", "app/vendor/fooocus/ORIGIN.md",
                         "app/vendor/fooocus/LICENSE", "app/vendor/fooocus/javascript/script.js",
                         "devtools/release/build_windows.py"):
                self.assertEqual((root / name).read_bytes(), (setup.ROOT / name).read_bytes())
            for package in setup.selection(["all"]):
                manifest = Path("manifests") / package / "model.json"
                self.assertEqual((root / manifest).read_bytes(), (setup.ROOT / manifest).read_bytes())
            for path in ("Install-Fooocus-Nova.bat", "local", "data", "updates", ".cache", "outputs", "AGENTS.md", ".gitignore", "devtools/gpu-check",
                         "devtools/release/check_windows.ps1", "Fooocus-v1-план-разработки.md",
                         "Fooocus-v1-этапы-разработки.md"):
                self.assertFalse((root / path).exists(), path)

    def test_windows_release_contains_vendored_sources_and_no_local_runtime(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            archive, checksum = build_windows("v0.1.2.3", output)
            self.assertEqual(checksum.read_text().split(), [hashlib.sha256(archive.read_bytes()).hexdigest(), archive.name])
            with ZipFile(archive) as package:
                root = "Fooocus-Nova-Windows-v0.1.2.3/"
                self.assertEqual(package.read(root + "app/vendor/fooocus/LICENSE"), (setup.ROOT / "LICENSE").read_bytes())
                info = BUILD_INFO.relative_to(setup.ROOT).as_posix()
                self.assertEqual(json.loads(package.read(root + info)), {"release_tag": "v0.1.2.3"})
                names = [name.removeprefix(root) for name in package.namelist()]
                self.assertEqual([name for name in names if name.lower().endswith(".bat")], ["Fooocus-Nova.bat"])
                self.assertIn("app/vendor/fooocus/ldm_patched/licenses-3rd/comfyui", names)
                self.assertIn("app/vendor/fooocus/ldm_patched/pfn/architecture/RRDB.py", names)
                self.assertNotIn("devtools/reference/README.md", names)
                self.assertNotIn("devtools/release/check_windows.ps1", names)
                self.assertNotIn("app/vendor/fooocus/extras/ip_adapter.py", names)
                self.assertNotIn("app/vendor/fooocus/extras/expansion.py", names)
                self.assertFalse(any("/pfn/architecture/face/" in name for name in names))
                self.assertTrue(any(name.startswith("app/vendor/fooocus/sdxl_styles/samples/") for name in names))
                for name in names:
                    self.assertFalse(name.startswith(("local/", "data/", "updates/")), name)
                    self.assertNotIn(Path(name).suffix.lower(), (".7z", ".whl", ".safetensors", ".pth", ".onnx", ".bin"))
                self.assertNotIn("base", setup.RUNTIME)
                self.assertNotIn("source", setup.RUNTIME)

    def test_release_version_preserves_parts_and_requires_valid_build_metadata(self):
        self.assertIsNone(read_release_version())
        with tempfile.TemporaryDirectory() as folder:
            metadata = Path(folder) / BUILD_INFO.name
            self.assertIsNone(read_release_version(metadata))
            for tag in ("v1", "v0.1", "v0.1.0", "v0.1.2.3"):
                with self.subTest(tag=tag):
                    metadata.write_text(json.dumps({"release_tag": tag}), encoding="utf-8")
                    self.assertEqual(read_release_version(metadata), tag.removeprefix("v"))
            for tag in ("V1", "v1\n", "v0.1.2.3.4", "v1-beta", None):
                with self.subTest(tag=tag):
                    with self.assertRaises(ValueError):
                        version_from_tag(tag)
                    metadata.write_text(json.dumps({"release_tag": tag}), encoding="utf-8")
                    self.assertIsNone(read_release_version(metadata))

    def test_all_and_dependencies(self):
        packages = setup.selection(["all"])
        self.assertEqual(len(packages), len(setup.CATALOG) + len(set(setup.DEPENDENCIES.values())))
        self.assertEqual(setup.selection(['flux', 'zimage']), ['flux', setup.SHARED_ENCODER, 'zimage'])
        for name in ("translate-ru-en", "swin2sr-lightweight", "swin2sr-realworld", "nomosuni-span", "zimage-base"):
            self.assertIn(name, packages)
            self.assertEqual(setup.selection([name]), [name])
        self.assertEqual(setup.selection(["qwen2512", "qwen"]), ["qwen2512", "qwen2512-lightning", "qwen", "qwen-lightning"])
        self.assertEqual(setup.selection(['qwen'], exact=True), ['qwen'])
        self.assertEqual(setup.selection(['qwen', 'qwen-lightning'], exact=True), ['qwen', 'qwen-lightning'])
        for name in packages:
            for item in setup.manifest_for(name)["files"]:
                parts = setup.chunks(item)
                self.assertEqual(sum(size for size, _ in parts), item["bytes"])
                self.assertTrue(all(size <= setup.GIB for size, _ in parts))
        self.assertEqual(setup.mirror_base("https://github.com/me/models/releases/tag/v1"),
                         "https://github.com/me/models/releases/download/v1")

    def test_inventory_lists_model_size_and_requires_dependency(self):
        installer = model_downloads.install
        self.assertEqual(set(installer.CATALOG), set(model_downloads.PURPOSES))
        manifests = {
            'qwen': {'repository': 'author/model', 'license': 'Apache-2.0', 'revision': 'test',
                     'files': [{'path': 'model.bin', 'bytes': 1024, 'sha256': 'model'}]},
            'qwen-lightning': {'repository': 'author/adapter', 'license': 'Apache-2.0', 'revision': 'test',
                               'files': [{'path': 'adapter.bin', 'bytes': 2048, 'sha256': 'adapter'}]},
        }
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp)
            with patch.object(installer, 'CACHE', cache), patch.object(installer, 'CATALOG', {'qwen': 'Qwen'}), \
                    patch.object(installer, 'manifest_for', side_effect=manifests.__getitem__):
                core = cache / 'qwen-models/test/model.bin'
                core.parent.mkdir(parents=True)
                core.write_bytes(b'\0' * 1024)
                listing, all_models, compatible = model_downloads.inventory(compatible=['qwen'])
                self.assertIn('3.0 КБ', listing)
                self.assertIn('Не загружено', listing)
                self.assertIn('SDXL (Fooocus)', listing)
                self.assertIn('6.62 ГБ', listing)
                self.assertIn('SDXL (Fooocus)<br><small>Juggernaut XL v8</small>', listing)
                self.assertIn('https://huggingface.co/RunDiffusion/Juggernaut-XL-v8#commercial-use', listing)
                self.assertNotIn('SDXL Base 1.0', listing)
                self.assertRegex(listing, r'SDXL \(Fooocus\)(?:(?!</tr>).)*<td>Не загружено</td>')
                self.assertIn('загружается отдельно из репозитория RunDiffusion', listing)
                self.assertIn('href="https://huggingface.co/author/model/tree/test"', listing)
                self.assertIn('href="https://huggingface.co/author/adapter/tree/test"', listing)
                self.assertIn('data-model-package="qwen"', listing)
                self.assertNotIn('data-model-package="sdxl"', listing)
                self.assertNotIn('class="sdxl-install"', listing)
                local, *counts = model_downloads.inventory(compatible=['qwen'], sdxl_setup=True)
                self.assertIn('class="sdxl-install">Установить Juggernaut XL v8</button>', local)
                self.assertEqual(counts, [all_models, compatible])
                self.assertEqual(all_models, (1, 2048))
                self.assertEqual(compatible, all_models)
                self.assertEqual(model_downloads.button_label(compatible, compatible=True), 'Скачать подходящие (1) · 2.0 КБ')
                self.assertEqual(model_downloads.button_label((0, 0), compatible=True), 'Скачать подходящие · всё загружено')
                self.assertEqual(model_downloads.button_label((0, 0)), 'Проверить скачанные модели')
                adapter = cache / 'qwen-lightning-models/test/adapter.bin'
                adapter.parent.mkdir(parents=True)
                adapter.with_suffix('.bin.part').write_bytes(b'\0' * 1024)
                listing, all_models, _ = model_downloads.inventory(compatible=['qwen'])
                self.assertEqual(all_models, (1, 1024))
                self.assertIn('data-model-files="{&quot;model&quot;:null,&quot;adapter&quot;:1024}"', listing)
                adapter.write_bytes(b'\0' * 2048)
                checkpoint = cache / 'SDXL & local.safetensors'
                checkpoint.write_bytes(b'\0' * 4096)
                listing, all_models, compatible = model_downloads.inventory(checkpoint, compatible=['qwen'], sdxl_setup=True)
                self.assertIn('class="sdxl-install">Установить Juggernaut XL v8</button>', listing)
                stock = cache / installer.SDXL_FILE.swapcase()
                stock.touch()
                self.assertNotIn('class="sdxl-install"', model_downloads.inventory(stock, sdxl_setup=True)[0])
                self.assertIn('<td>Загружено</td>', listing)
                self.assertIn('SDXL &amp; local.safetensors', listing)
                self.assertIn('4.0 КБ', listing)
                self.assertRegex(listing, r'data-model-package="qwen"[^>]+ disabled>')
                self.assertRegex(listing, r'SDXL \(Fooocus\)(?:(?!</tr>).)*<td>Загружено</td>')
                self.assertEqual(all_models, (0, 0))
                self.assertEqual(compatible, (0, 0))

    def test_select_models_expands_only_checked_packages(self):
        select = model_downloads.selected_packages
        self.assertEqual(select(['qwen', 'lama', 'qwen']), ['qwen', 'qwen-lightning', 'lama'])
        self.assertEqual(select([]), [])
        for invalid in (['all'], ['lama', 'qwen-lightning'], ['lama', []], 'lama'):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                select(invalid)

    def test_suitable_packages_follow_the_available_cuda_memory(self):
        cpu = model_downloads.compatible_packages(0)
        self.assertIn('lama', cpu)
        self.assertIn('swin2sr-x2', cpu)
        self.assertIn('translate-ru-en', cpu)
        self.assertFalse(set(cpu) & model_downloads.GPU_MINIMUMS.keys())
        vram8 = model_downloads.compatible_packages(8192)
        self.assertNotIn('zimage-base', vram8)
        self.assertIn('qwen2512-lightning', setup.selection(vram8))
        self.assertIn('qwen-lightning', setup.selection(vram8))
        vram16 = model_downloads.compatible_packages(16384)
        self.assertIn('zimage-base', vram16)
        self.assertIn('boogu-turbo-fp8', vram16)
        self.assertNotIn('ernie-image-turbo', vram16)
        self.assertIn('ernie-image-turbo', model_downloads.compatible_packages(24576))

    def test_button_excludes_reusable_files_and_installer_reuses_later_package(self):
        installer = model_downloads.install
        data = b'shared between models'
        item = {'path': 'weights.bin', 'bytes': len(data), 'sha256': hashlib.sha256(data).hexdigest()}
        manifest = {'revision': 'rev', 'repository': 'author/model', 'license': 'Apache-2.0', 'files': [item]}
        catalog = {'first': 'First', 'second': 'Second'}
        with tempfile.TemporaryDirectory() as tmp, patch.object(installer, 'CACHE', Path(tmp)), \
                patch.object(installer, 'CATALOG', catalog), patch.object(installer, 'manifest_for', return_value=manifest), \
                patch.object(installer, 'download', side_effect=AssertionError):
            cached = installer.model_files('second', manifest)[0][0]
            cached.parent.mkdir(parents=True)
            cached.write_bytes(data)
            _, all_models, compatible = model_downloads.inventory(compatible=['first'])
            self.assertEqual(all_models, (1, 0))
            self.assertEqual(compatible, (1, len(data)))
            installer.install_models(list(catalog), None, '', None, official=False)
            self.assertEqual(installer.model_files('first', manifest)[0][0].read_bytes(), data)

    def test_offline_roundtrip_and_corrupt_part(self):
        data = b"abcdefghij"
        sha = lambda b: hashlib.sha256(b).hexdigest()
        item = {"sha256": sha(data), "bytes": len(data)}
        parts = [sha(data[i:i+4]) for i in range(0, len(data), 4)]
        with tempfile.TemporaryDirectory() as tmp, patch.object(setup, "GIB", 4), \
                patch.dict(setup.PARTS, {sha(data): parts}), patch.object(setup, "download", side_effect=AssertionError):
            folder = Path(tmp)
            src, dst = folder / "source", folder / "dest"
            src.write_bytes(data)
            assets = folder / "backup" / "models" / "assets"
            setup.export_parts(src, item, assets)
            setup.assemble(dst, item, folder, "")
            self.assertEqual(dst.read_bytes(), data)
            (assets / setup.asset(parts[1])).write_bytes(b"oops")
            with self.assertRaises(ValueError):
                setup.assemble(dst, item, folder, "")
            self.assertEqual(dst.read_bytes(), data)
            self.assertFalse(dst.with_name("dest.assembling").exists())

    def test_loose_model_files_are_found_once_and_verified_by_full_content(self):
        prefix = b'x' * 1024
        data = prefix + b'correct'
        config = b'{"ok": true}'
        items = [{'path': 'encoder/weights.bin', 'bytes': len(data), 'sha256': hashlib.sha256(data).hexdigest()},
                 {'path': 'encoder/config.json', 'bytes': len(config), 'sha256': hashlib.sha256(config).hexdigest()}]
        manifest = {'revision': 'rev', 'repository': 'author/model', 'files': items}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            catalog = root / 'source'
            preferred = catalog / 'lama' / 'encoder'
            nested = catalog / 'renamed' / 'backup' / 'place'
            preferred.mkdir(parents=True)
            nested.mkdir(parents=True)
            (preferred / 'weights.bin').write_bytes(prefix + b'corrupt')
            (nested / 'WEIGHTS.BIN').write_bytes(data)
            (nested / 'config.json').write_bytes(config)
            cache = root / 'cache'
            with patch.object(setup, 'CACHE', cache), patch.object(setup, 'manifest_for', return_value=manifest), \
                    patch.object(setup, 'download', side_effect=AssertionError), \
                    patch.object(setup.ModelDirectory, 'scan', autospec=True, side_effect=setup.ModelDirectory.scan) as scan:
                setup.install_models(['lama'], catalog, '', None, official=False)
                self.assertEqual(scan.call_count, 1)
            self.assertEqual((cache / 'lama-models/rev/encoder/weights.bin').read_bytes(), data)
            self.assertEqual((cache / 'lama-models/rev/encoder/config.json').read_bytes(), config)

    def test_resume_button_shows_remaining_bytes(self):
        button = model_downloads.resume_button_label
        self.assertEqual(button({'total_bytes': 5000, 'done_bytes': 1400}, (1, 5000)),
                         'Продолжить загрузку · осталось 3.5 КБ')
        self.assertEqual(button({'total_bytes': 5000, 'done_bytes': 1400, 'source': 'Каталог', 'file_done': 1400}, (1, 5000)),
                         'Продолжить загрузку · осталось 4.9 КБ')
        self.assertEqual(button({}, (1, 2048)), 'Продолжить загрузку · осталось 2.0 КБ')
        self.assertEqual(button({'total_bytes': 5000, 'done_bytes': 1400}, (1, 1024), catalog=True),
                         'Продолжить загрузку · осталось 1.0 КБ')

    def test_catalog_refresh_lists_nested_files_and_estimates_remaining_download(self):
        downloads = model_downloads
        installer = downloads.install
        full = {'path': 'encoder/weights.bin', 'bytes': 3072, 'sha256': 'whole'}
        split = {'path': 'transformer/model.bin', 'bytes': 4096, 'sha256': 'split'}
        manifest = {'revision': 'rev', 'repository': 'author/model', 'license': 'Apache-2.0'}
        manifests = {'first': {**manifest, 'files': [full]}, 'second': {**manifest, 'files': [full, split]}}
        def part_assets(item):
            return (('sha256-head.bin', 2048, 'head'), ('sha256-tail.bin', 2048, 'tail')) if item == split else (
                ('sha256-whole.bin', 3072, 'whole'),)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / 'source'
            nested = source / 'models & backups' / 'renamed'
            nested.mkdir(parents=True)
            weights = nested / 'WEIGHTS.BIN'
            weights.write_bytes(bytes(3072))
            (nested / 'model.bin').write_bytes(bytes(4095))
            (nested / 'sha256-head.bin').write_bytes(bytes(2048))
            (nested / installer.SDXL_FILE).write_bytes(bytes(2048))
            mirror_cache = root / 'cache' / 'installer-downloads'
            mirror_cache.mkdir(parents=True)
            (mirror_cache / 'sha256-tail.bin.part').write_bytes(bytes(1024))

            with (
                patch.object(installer, 'CACHE', mirror_cache.parent),
                patch.object(installer, 'CATALOG', {'first': 'First', 'second': 'Second'}),
                patch.object(installer, 'manifest_for', side_effect=manifests.__getitem__),
                patch.object(installer, 'part_assets', side_effect=part_assets),
                patch.object(installer, 'matches', side_effect=AssertionError),
                patch.object(installer, 'download', side_effect=AssertionError),
                patch.object(downloads, 'SDXL_SIZE', 2048),
            ):
                catalog = downloads.scan_catalog(f'"{source}"')
                listing, all_models, compatible = downloads.inventory(compatible=['first'], catalog=catalog, mirror=True)
                self.assertIn('Каталог и загрузка', listing)
                self.assertIn('Не загружено', listing)
                sdxl_row, first_row, second_row = listing.split('<tbody>', 1)[1].split('</tr>')[:3]
                self.assertIn('Локальные веса', sdxl_row)
                self.assertIn(f'models &amp; backups/renamed/{installer.SDXL_FILE}', sdxl_row)
                self.assertIn('models &amp; backups/renamed/WEIGHTS.BIN', first_row)
                self.assertNotIn('sha256-head.bin', first_row)
                self.assertIn('К скачиванию — 0 Б', first_row)
                self.assertIn('models &amp; backups/renamed/WEIGHTS.BIN', second_row)
                self.assertIn('models &amp; backups/renamed/sha256-head.bin', second_row)
                self.assertNotIn('/model.bin', second_row)
                self.assertIn('К скачиванию — 1.0 КБ', second_row)
                self.assertEqual(all_models, (2, 1024))
                self.assertEqual(compatible, (1, 0))
                report = downloads.catalog_report(catalog, all_models, compatible, True)
                self.assertIn('в каталоге и его подпапках — 3.', report)
                self.assertIn('для всех моделей — <strong>1.0 КБ</strong>', report)
                self.assertIn('для подходящих — <strong>0 Б</strong>', report)
                self.assertEqual(downloads.button_label(compatible, compatible=True, catalog=True),
                                 'Установить подходящие (1) · 0 Б к скачиванию')

                _, all_models, _ = downloads.inventory(compatible=['first'], catalog=catalog)
                self.assertEqual(all_models, (2, 4096))
                _, all_models, _ = downloads.inventory(compatible=['first'], catalog=catalog, official=False)
                self.assertEqual(all_models, (2, 2048))
                weights.unlink()
                rescanned = downloads.scan_catalog(str(source))
                listing, all_models, compatible = downloads.inventory(compatible=['first'], catalog=rescanned, mirror=True)
                self.assertNotIn('WEIGHTS.BIN', listing)
                self.assertIn('Файлы не найдены', listing)
                self.assertEqual(all_models, (2, 4096))
                self.assertEqual(compatible, (1, 3072))
                self.assertFalse(downloads.scan_catalog(str(source / 'absent')).available)

    def test_legacy_cancelled_checksum_pass_is_not_a_download(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'status.json'
            path.write_text(json.dumps(dict(state='cancelled', download_selection='all',
                                            source='Проверка', total_bytes=0)), encoding='utf-8')
            with patch.multiple(model_downloads, STATUS=path, active_job=None):
                self.assertEqual(model_downloads.status()['download_selection'], 'verify')

    def test_numbered_parts_verify_the_complete_file_when_no_chunk_hashes_are_published(self):
        data = b"abcdefghij"
        digest = hashlib.sha256(data).hexdigest()
        item = {"sha256": digest, "bytes": len(data)}
        with tempfile.TemporaryDirectory() as tmp, patch.object(setup, "GIB", 4):
            folder = Path(tmp)
            source, dest = folder / "source", folder / "dest"
            source.write_bytes(data)
            setup.export_parts(source, item, folder / "assets")
            setup.assemble(dest, item, folder, "")
            self.assertEqual(dest.read_bytes(), data)
            (folder / "assets" / f"sha256-{digest}.part002.bin").write_bytes(b"oops")
            with self.assertRaisesRegex(ValueError, "failed verification"):
                setup.assemble(dest, item, folder, "")
            self.assertEqual(dest.read_bytes(), data)

    def test_release_resumes_partial_asset(self):
        data = b"0123456789"
        sha = hashlib.sha256(data).hexdigest()
        requests = []
        progress = []

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                requests.append((self.path, self.headers.get("Range")))
                start = int(self.headers["Range"][6:-1])
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {start}-{len(data)-1}/{len(data)}")
                self.send_header("Content-Length", str(len(data)-start))
                self.end_headers()
                self.wfile.write(data[start:])

            def log_message(self, *args):
                pass

        with tempfile.TemporaryDirectory() as tmp, ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
            folder = Path(tmp)
            with patch.object(setup, "CACHE", folder):
                cache = folder / "installer-downloads"
                cache.mkdir()
                (cache / (setup.asset(sha) + ".part")).write_bytes(data[:3])
                threading.Thread(target=server.serve_forever, daemon=True).start()
                try:
                    setup.assemble(folder / "installed", {"sha256": sha, "bytes": len(data)}, None,
                                   f"http://127.0.0.1:{server.server_port}/release",
                                   lambda source: lambda count: progress.append((source, count)))
                finally:
                    server.shutdown()
                self.assertEqual(requests, [("/release/" + setup.asset(sha), "bytes=3-")])
                self.assertEqual((folder / "installed").read_bytes(), data)
                self.assertEqual(progress[-1], ('GitHub Releases', len(data)))

    def test_cancelled_download_leaves_partial_file_and_retry_resumes(self):
        data = bytes(range(256)) * 2048
        sha = hashlib.sha256(data).hexdigest()
        requests = []
        release_first_request = threading.Event()

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                requested_range = self.headers.get("Range")
                requests.append(requested_range)
                start = int(requested_range[6:-1]) if requested_range else 0
                self.send_response(206 if requested_range else 200)
                if requested_range:
                    self.send_header("Content-Range", f"bytes {start}-{len(data) - 1}/{len(data)}")
                self.send_header("Content-Length", str(len(data) - start))
                self.end_headers()
                if start:
                    self.wfile.write(data[start:])
                else:
                    self.wfile.write(data[:len(data) // 2])
                    self.wfile.flush()
                    release_first_request.wait(15)

            def log_message(self, *args):
                pass

        with tempfile.TemporaryDirectory() as tmp, ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
            target = Path(tmp) / 'weights'
            partial = target.with_suffix('.part')
            url = f'http://127.0.0.1:{server.server_port}/weights'
            threading.Thread(target=server.serve_forever, daemon=True).start()

            def stop_after_bytes(count):
                if count:
                    raise setup.DownloadCancelled

            try:
                with self.assertRaises(setup.DownloadCancelled):
                    setup.download(url, target, len(data), sha, transfer=stop_after_bytes)
                offset = partial.stat().st_size
                self.assertGreater(offset, 0)
                self.assertFalse(target.exists())
                setup.download(url, target, len(data), sha)
                self.assertEqual(requests[-1], f'bytes={offset}-')
                self.assertEqual(target.read_bytes(), data)
            finally:
                release_first_request.set()
                server.shutdown()

    def test_preload_reports_cancellation_before_installing(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(setup, 'install_models') as install_models:
            status, cancel = (Path(tmp) / name for name in ('status.json', 'cancel'))
            cancel.touch()
            setup.preload_models(['lama'], None, '', True, status, cancel_file=cancel)
            self.assertEqual(json.loads(status.read_text(encoding='utf-8'))['state'], 'cancelled')
            install_models.assert_not_called()

    def test_preload_keeps_final_progress_on_cancel(self):
        with tempfile.TemporaryDirectory() as tmp:
            status, cancel = (Path(tmp) / name for name in ('status.json', 'cancel'))

            def install_until_cancelled(*args, progress, **kwargs):
                progress(1, 2, 'Пакет', 'model.bin', 'Источник проекта', 500, 3000, 500, 5000)
                cancel.touch()
                progress(1, 2, 'Пакет', 'model.bin', 'Источник проекта', 1400, 3000, 1400, 5000)

            with patch.object(setup, 'CACHE', Path(tmp)), \
                    patch.object(setup, 'install_models', side_effect=install_until_cancelled):
                setup.preload_models(['lama'], None, '', True, status,
                                     cancel_file=cancel, download_selection='compatible')
            state = json.loads(status.read_text(encoding='utf-8'))
            self.assertEqual(state['state'], 'cancelled')
            self.assertEqual(state['download_selection'], 'compatible')
            self.assertEqual(state['done_bytes'], 1400)
            self.assertEqual(state['total_bytes'], 5000)
            self.assertIn('Получено 1.4 КБ из 4.9 КБ', model_downloads.presentation(state))

    def test_verification_uses_its_own_cancel_label_and_file_progress(self):
        state = dict(state='running', download_selection='verify', current=2, total=3, model='Пакет',
                     filename='model.bin', source='Проверка', file_done=1024, file_size=2048, cancel_token='test')
        html = model_downloads.presentation(state)
        self.assertIn('Сверка SHA-256', html)
        self.assertIn('Отменить проверку', html)
        self.assertIn('Проверено в текущем файле — 1.0 КБ из 2.0 КБ', html)
        self.assertIn('<progress value="1.5" max="3">', html)
        self.assertIn('Проверка отменена.', model_downloads.presentation(dict(state, state='cancelled')))
        self.assertIn('Проверка моделей завершена.', model_downloads.presentation(dict(state, state='ready')))
        self.assertIn('Отменить загрузку', model_downloads.presentation(dict(state, download_selection='all')))

    def test_automatic_download_shows_file_size_without_opening_settings(self):
        state = dict(state='running', download_selection='automatic', current=2, total=3, model='Пакет',
                     filename='model.bin', source='Источник проекта', file_done=1024, file_size=2048,
                     done_bytes=3072, total_bytes=5120, bytes_per_second=1024, remaining_seconds=2, cancel_token='test')
        html = model_downloads.presentation(state, compact=True)
        self.assertIn('>Текущий файл — 1.0 КБ из 2.0 КБ · Получено 3.0 КБ из 5.0 КБ', html)
        self.assertIn('1.0 КБ/с · Осталось: 2 с', html)
        self.assertIn('data-download-cancel="test">Отменить</button>', html)

    def test_bulk_downloads_share_cancellation_and_ignore_stale_tokens(self):
        processes = [Mock(pid=100, returncode=0), Mock(pid=101, returncode=0)]
        for process in processes:
            process.poll.return_value = None
        downloads = model_downloads
        with tempfile.TemporaryDirectory() as tmp, patch.object(downloads, 'active_job', None), \
                patch.object(downloads, 'STATUS', Path(tmp) / 'status.json'), \
                patch.object(downloads, 'LOG', Path(tmp) / 'download.log'), \
                patch.object(downloads, 'runtime_missing', return_value=False), \
                patch.object(downloads.subprocess, 'Popen', side_effect=processes) as launch:
            previous_token = None
            for packages, process in zip((None, ['lama']), processes):
                with self.subTest(packages=packages):
                    selection = 'all' if packages is None else 'compatible'
                    job = downloads.start('', '', True, packages=packages, download_selection=selection)
                    args = launch.call_args.args[0]
                    self.assertEqual(args[args.index('--models') + 1], 'all' if packages is None else 'lama')
                    self.assertEqual(args[args.index('--cancel-file') + 1], str(job.cancel_file))
                    self.assertEqual(args[args.index('--download-selection') + 1], selection)
                    token = downloads.status()['cancel_token']
                    downloads.cancel(previous_token)
                    self.assertFalse(job.cancel_file.exists())
                    downloads.cancel(token)
                    self.assertTrue(job.cancel_file.is_file())
                    self.assertEqual(downloads.status()['state'], 'cancelling')
                    self.assertIsNone(downloads.start('', '', True, packages=packages))
                    downloads.STATUS.write_text(json.dumps({'pid': process.pid, 'state': 'ready',
                                                            'done_bytes': 1400, 'total_bytes': 5000}))
                    process.poll.return_value = 0
                    state = downloads.status()
                    self.assertEqual(state['state'], 'cancelled')
                    self.assertEqual(state['download_selection'], selection)
                    self.assertEqual(state['done_bytes'], 1400)
                    self.assertFalse(job.cancel_file.exists())
                    previous_token = token

    def test_inventory_marks_incompatible_gpu_models_without_removing_them(self):
        downloads = model_downloads
        listing, *_ = downloads.inventory(compatible=downloads.compatible_packages(0), sdxl_required=4)
        self.assertRegex(listing, r'SDXL \(Fooocus\)(?:(?!</tr>).)*Недоступна · нужно 4 ГБ VRAM')
        self.assertRegex(listing, r'Boogu Turbo FP8(?:(?!</tr>).)*Недоступна · нужно 16 ГБ VRAM')
        self.assertNotRegex(listing, r'Big-LaMa(?:(?!</tr>).)*Недоступна')
        listing, *_ = downloads.inventory(compatible=downloads.compatible_packages(16 * 1024), sdxl_minimum=8)
        self.assertRegex(listing, r'SDXL \(Fooocus\)(?:(?!</tr>).)*GPU \(CUDA\) · 8 ГБ VRAM')
        self.assertNotRegex(listing, r'Boogu Turbo FP8(?:(?!</tr>).)*Недоступна')
        self.assertRegex(listing, r'ERNIE-Image-Turbo(?:(?!</tr>).)*Недоступна · нужно 24 ГБ VRAM')

    def test_auto_download_policy_blocks_missing_packages_but_keeps_manual_downloads(self):
        downloads = model_downloads
        with tempfile.TemporaryDirectory() as tmp, patch.object(downloads, 'active_job', None), \
                patch.object(downloads, 'STATUS', Path(tmp) / 'status.json'), \
                patch.object(downloads, 'LOG', Path(tmp) / 'download.log'), \
                patch.object(downloads, 'DISABLED', Path(tmp) / 'disabled'), \
                patch.object(downloads, 'runtime_missing', return_value=False), \
                patch.object(downloads, 'packages_ready', return_value=False) as ready, \
                patch.object(downloads.subprocess, 'Popen') as launch:
            self.assertFalse(downloads.automatic_disabled())
            downloads.set_automatic_disabled(True)
            self.assertTrue(downloads.automatic_disabled())
            with self.assertRaisesRegex(ValueError, 'Автоматическое скачивание выключено'):
                downloads.ensure(['lama'], '', '', True)
            launch.assert_not_called()
            ready.return_value = True
            downloads.ensure(['lama'], '', '', True)
            launch.assert_not_called()
            downloads.start('', '', True, packages=['lama'], download_selection='compatible')
            launch.assert_called_once()
            downloads.set_automatic_disabled(False)
            self.assertFalse(downloads.automatic_disabled())
            self.assertFalse(downloads.active_job.cancel_requested.is_set())

    def test_sdxl_download_matches_fooocus_default_and_displays_its_own_terms(self):
        preset = json.loads((setup.ROOT / 'app/vendor/fooocus/presets/default.json').read_text(encoding='utf-8'))
        config = json.loads((setup.ROOT / 'devtools/reference/config.json').read_text(encoding='utf-8'))
        self.assertEqual(preset['default_model'], setup.SDXL_FILE)
        self.assertEqual(config['default_model'], setup.SDXL_FILE)
        self.assertEqual(config['checkpoint_downloads'], {})
        self.assertEqual(setup.SDXL_DOWNLOAD['bytes'], 7105348592)
        self.assertEqual(setup.SDXL_DOWNLOAD['sha256'],
                         'aeb7e9e6897a1e58b10494bd989d001e3d4bc9b634633cd7b559838f612c2867')
        listing = model_downloads.inventory(sdxl_setup=True)[0]
        self.assertIn(setup.SDXL_DOWNLOAD['license'], listing)
        self.assertIn('https://huggingface.co/RunDiffusion/Juggernaut-XL-v8#commercial-use', listing)
        self.assertIn('CreativeML Open RAIL-M', listing)
        self.assertNotIn('aria-haspopup="dialog"', listing)
        self.assertNotIn('showModal', sdxl_setup.SETUP)
        self.assertNotIn('checkbox', sdxl_setup.SETUP)
        self.assertEqual(sdxl_setup.checkpoint_label(None), 'Juggernaut XL v8')
        self.assertEqual(sdxl_setup.checkpoint_label(setup.SDXL_FILE.upper()), 'Juggernaut XL v8')
        self.assertEqual(sdxl_setup.checkpoint_label('custom.safetensors'), 'custom')

    def test_juggernaut_download_is_separate_from_bulk_and_offline_installation(self):
        for args in (['--models', 'all'], ['--bundle', 'offline'], ['--release', 'https://example.org'],
                     ['--no-official'], ['--offline', 'offline'], ['--export-release', 'models']):
            argv = ['install.py', '--models-only', '--download-selection', 'juggernaut-xl-v8', *args]
            with self.subTest(args=args), patch.object(setup.sys, 'argv', argv), \
                    patch.object(setup.sys, 'stderr'), patch.object(setup, 'preload_models') as preload:
                with self.assertRaises(SystemExit) as error:
                    setup.main()
                self.assertEqual(error.exception.code, 2)
                preload.assert_not_called()

    def test_sdxl_starts_on_selection_and_respects_the_automatic_download_setting(self):
        downloads = model_downloads
        self.assertNotIn('juggernaut-xl-v8', setup.selection(['all']))
        args = ['--download-selection', 'juggernaut-xl-v8']
        with patch.object(downloads, 'status', return_value={}) as status, \
                patch.object(downloads, 'automatic_disabled', return_value=True) as disabled, \
                patch.object(downloads, '_launch') as launch:
            with self.assertRaisesRegex(ValueError, 'Автоматическое скачивание выключено'):
                downloads.start_sdxl(automatic=True)
            launch.assert_not_called()
            downloads.start_sdxl(automatic=False)
            launch.assert_called_once_with(args, 'juggernaut-xl-v8', automatic=False)
            launch.reset_mock()
            disabled.return_value = False
            downloads.start_sdxl(automatic=True)
            launch.assert_called_once_with(args, 'juggernaut-xl-v8', automatic=True)
            status.return_value = {'state': 'running'}
            with self.assertRaisesRegex(ValueError, 'Дождитесь'):
                downloads.start_sdxl(automatic=True)
            downloads.start('', '', True, download_selection='all')
            self.assertEqual(launch.call_count, 1)
        with patch.object(setup.sys, 'argv', ['install.py', '--models-only', *args]), \
                patch.object(setup, 'installation_lock'), patch.object(setup, 'download_juggernaut') as fetch, \
                patch.object(setup, 'install_models') as bulk:
            setup.main()
            fetch.assert_called_once()
            bulk.assert_not_called()

    def test_sdxl_actions_follow_download_state(self):
        self.assertEqual(sdxl_setup.setup_action({}), 'Скачать · 6,62 ГиБ')
        self.assertEqual(sdxl_setup.setup_action({'state': 'cancelled', 'download_selection': 'all'}),
                         'Скачать · 6,62 ГиБ')
        state = {'download_selection': setup.SDXL_SELECTION, 'state': 'cancelled'}
        self.assertEqual(sdxl_setup.setup_action(state), 'Продолжить загрузку')
        state['state'] = 'error'
        self.assertEqual(sdxl_setup.setup_action(state), 'Повторить загрузку')
        for options in ({'running': True}, {'official': False}):
            listing = model_downloads.inventory(sdxl_setup=True, **options)[0]
            self.assertIn('class="sdxl-install" disabled>', listing)

    def test_sdxl_verifies_before_activation_and_preserves_existing_checkpoint(self):
        data = b'official test file'
        with tempfile.TemporaryDirectory() as tmp, patch.object(setup, 'ROOT', Path(tmp)), \
                patch.dict(setup.SDXL_DOWNLOAD, bytes=len(data), sha256=hashlib.sha256(data).hexdigest()):
            target = Path(tmp) / 'data/models/checkpoints' / setup.SDXL_FILE
            partial = target.with_suffix('.safetensors.part')
            phases = []

            def progress(*args):
                phases.append(args[4])
                if args[4] == 'Проверка':
                    self.assertFalse(target.exists())

            def receive(args, path, transfer):
                self.assertEqual(args[-1], 'https://huggingface.co/RunDiffusion/Juggernaut-XL-v8/'
                                           'resolve/5c38059bf38387bed17f70e5c1e5c00544caf41e/'
                                           'juggernautXL_v8Rundiffusion.safetensors')
                self.assertEqual(path, partial)
                self.assertIn('--continue-at', args)
                path.write_bytes(data)
                transfer(len(data))
                return 0

            with patch.object(setup, 'curl_status', side_effect=receive):
                setup.download_juggernaut(progress)
            self.assertIn('RunDiffusion', phases)
            self.assertIn('Проверка', phases)
            self.assertEqual(target.read_bytes(), data)
            self.assertFalse(partial.exists())
            with patch.object(setup, 'curl_status', side_effect=AssertionError):
                target.write_bytes(b'local')
                with self.assertRaisesRegex(ValueError, 'уже существует'):
                    setup.download_juggernaut(Mock())
                self.assertEqual(target.read_bytes(), b'local')
            target.unlink()

            def receive_corrupt(args, path, transfer):
                path.write_bytes(b'!' * len(data))
                return 0

            with patch.object(setup, 'curl_status', side_effect=receive_corrupt):
                with self.assertRaisesRegex(ValueError, 'SHA-256'):
                    setup.download_juggernaut(Mock())
                self.assertFalse(target.exists())
                self.assertFalse(partial.exists())

    def test_downloader_cli_accepts_automatic_selection(self):
        argv = ['install.py', '--models', 'lama', '--models-only', '--missing-only',
                '--download-selection', 'automatic']
        with patch.object(setup.sys, 'argv', argv), patch.object(setup, 'preload_models') as preload:
            setup.main()
        preload.assert_called_once()
        self.assertEqual(preload.call_args.args[0], ['lama'])
        self.assertEqual(preload.call_args.kwargs['download_selection'], 'automatic')

    def test_disabling_automatic_downloads_cancels_the_active_automatic_job(self):
        downloads = model_downloads
        process = Mock(pid=999, returncode=0)
        process.poll.return_value = None
        with tempfile.TemporaryDirectory() as tmp, patch.multiple(downloads, active_job=None,
                STATUS=Path(tmp) / 'status.json', LOG=Path(tmp) / 'download.log', DISABLED=Path(tmp) / 'disabled'), \
                patch.object(downloads, 'runtime_missing', return_value=False), \
                patch.object(downloads.subprocess, 'Popen', return_value=process) as launch:
            job = downloads.start('', '', True, packages=['lama'], automatic=True)
            args = launch.call_args.args[0]
            self.assertEqual(args[args.index('--download-selection') + 1], 'automatic')
            downloads.set_automatic_disabled(True)
            self.assertTrue(job.cancel_file.is_file())
            self.assertEqual(downloads.status()['state'], 'cancelling')
            process.poll.return_value = 0
            self.assertEqual(downloads.status()['state'], 'cancelled')

    def test_hardware_debug_profile_is_persisted_and_does_not_invent_a_gpu(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(hardware_debug, 'SETTINGS', Path(tmp) / 'debug.json'):
            self.assertEqual(hardware_debug.load().vram_mib(8192), 8192)
            hardware_debug.save(False, '16,5')
            profile = hardware_debug.load()
            self.assertEqual(profile.vram_mib(8192), 16896)
            self.assertEqual(profile.vram_mib(0), 0)
            with self.assertRaises(ValueError):
                hardware_debug.save(False, 'NaN')
            self.assertEqual(hardware_debug.load(), profile)
            hardware_debug.save(True, '16.5')
            self.assertEqual(hardware_debug.load().vram_mib(8192), 0)
            hardware_debug.save(False, '')
            self.assertEqual(hardware_debug.load(), hardware_debug.Profile())

    def test_first_use_downloads_only_requested_missing_files(self):
        data = b'apscaler weights'
        item = {'path': 'weights.bin', 'bytes': len(data), 'sha256': hashlib.sha256(data).hexdigest()}
        manifest = {'revision': 'rev', 'repository': 'author/model', 'files': [item]}
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / 'source'
            pack = folder / 'swin2sr-x2'
            pack.mkdir(parents=True)
            (pack / 'weights.bin').write_bytes(data)
            cache = Path(tmp) / 'cache'
            progress = []
            with patch.object(setup, 'CACHE', cache), patch.object(setup, 'manifest_for', return_value=manifest) as lookup, \
                    patch.object(setup, 'download', side_effect=AssertionError):
                setup.install_models(['swin2sr-x2'], folder, '', None, official=False, missing_only=True,
                                     progress=lambda *args: progress.append(args))
                self.assertEqual(lookup.call_args.args, ('swin2sr-x2',))
                self.assertEqual(lookup.call_count, 1)
                self.assertEqual(progress[-1][4:], ('Каталог', len(data), len(data), len(data), len(data)))
                with patch.object(setup, 'matches', side_effect=AssertionError):
                    setup.install_models(['swin2sr-x2'], folder, '', None, official=False, missing_only=True)
            self.assertEqual((cache / 'swin2sr-x2-models/rev/weights.bin').read_bytes(), data)

    def test_preload_prefers_directory_then_release_then_project(self):
        bodies = {name: name.encode() for name in ('from-parts', 'direct', 'mirror', 'official')}
        items = [{'path': name, 'bytes': len(body), 'sha256': hashlib.sha256(body).hexdigest()}
                 for name, body in bodies.items()]
        manifest = {'revision': 'rev', 'repository': 'author/model', 'files': items}
        release = 'https://github.com/me/models/releases/download/v1'
        requested = []

        def fetch(url, target, size, sha):
            requested.append(url)
            if url == release + '/' + setup.asset(items[3]['sha256']):
                raise OSError('Release asset missing')
            name = 'mirror' if url.startswith(release) else 'official'
            self.assertEqual(sha, hashlib.sha256(bodies[name]).hexdigest())
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(bodies[name])

        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / 'shared models'
            (folder / 'assets').mkdir(parents=True)
            (folder / 'assets' / setup.asset(items[0]['sha256'])).write_bytes(bodies['from-parts'])
            (folder / 'assets' / setup.asset(items[2]['sha256'])).write_bytes(b'wrong!')
            (folder / 'model').mkdir()
            (folder / 'model' / 'direct').write_bytes(bodies['direct'])
            cache = Path(tmp) / 'cache'
            with patch.object(setup, 'CACHE', cache), patch.object(setup, 'manifest_for', return_value=manifest), \
                    patch.object(setup, 'download', side_effect=fetch):
                setup.install_models(['model'], folder, release, None, official=True)
            self.assertEqual(requested, [release + '/' + setup.asset(items[2]['sha256']),
                                         release + '/' + setup.asset(items[3]['sha256']),
                                         'https://huggingface.co/author/model/resolve/rev/official'])
            for name, body in bodies.items():
                self.assertEqual((cache / 'model-models/rev' / name).read_bytes(), body)

    def test_preload_folder_only_does_not_contact_network(self):
        item = {'path': 'missing', 'bytes': 1, 'sha256': hashlib.sha256(b'x').hexdigest()}
        manifest = {'revision': 'rev', 'repository': 'author/model', 'files': [item]}
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            with patch.object(setup, 'CACHE', folder / 'cache'), patch.object(setup, 'manifest_for', return_value=manifest), \
                    patch.object(setup, 'download', side_effect=AssertionError):
                with self.assertRaisesRegex(ValueError, 'отсутствует или повреждена'):
                    setup.install_models(['model'], folder, '', None, official=False)
