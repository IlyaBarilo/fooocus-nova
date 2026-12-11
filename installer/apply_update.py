"""Replace release files after the desktop server exits and roll back on startup failure."""

import json
from pathlib import Path
import shutil
import stat
import sys
from zipfile import ZipFile

LEGACY_INSTALLER = Path('Install-Fooocus-Nova.bat')
MANAGED = tuple(map(Path, (
    'app', 'installer', 'manifests', 'docs', 'devtools/reference', 'devtools/release/build_windows.py',
    'README.md', 'LICENSE', 'Fooocus-Nova.bat',
))) + (LEGACY_INSTALLER,)
BUILD_INFO = Path('app/classic/build_info.json')
LAUNCHER = Path('devtools/reference/reference.py')


def versioned_archive(path):
    with ZipFile(path) as archive:
        return json.loads(archive.read(f'{path.stem}/{BUILD_INFO.as_posix()}'))['release_tag']


def stage_archive(path, staging, tag):
    if versioned_archive(path) != tag:
        raise ValueError('Версия внутри ZIP не совпадает с версией выпуска.')
    with ZipFile(path) as archive:
        for item in archive.infolist():
            parts = item.filename.removesuffix('/').split('/')
            if (parts[0] != path.stem or len(parts) < 2 or stat.S_ISLNK(item.external_attr >> 16)
                    or any(not part or part.endswith(('.', ' ')) or ':' in part or '\\' in part
                           or Path(part).is_reserved() for part in parts)):
                raise ValueError('Некорректный путь в Windows ZIP.')
            relative = Path(*parts[1:])
            if not any(relative.is_relative_to(group) for group in MANAGED):
                raise ValueError(f'В архиве есть путь вне файлов программы: {relative}.')
            if item.is_dir():
                continue
            target = staging / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(item) as source, target.open('xb') as destination:
                shutil.copyfileobj(source, destination)
    if not all((staging / path).is_file() for path in (LAUNCHER, BUILD_INFO, Path('Fooocus-Nova.bat'))):
        raise ValueError('В ZIP отсутствуют файлы запуска Fooocus Nova.')


def move_file(source, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    source.replace(destination)


def save_result(attempt, message):
    print(message, flush=True)
    latest = attempt.parent.parent / 'last-update.txt'
    temp = attempt / 'result.txt'
    temp.write_text(message, encoding='utf-8')
    temp.replace(latest)


def install_and_restart(root, attempt, previous_tag, tag, boot):
    staging, backup, rejected = (attempt / name for name in ('staging', 'backup', 'rejected'))
    groups = [path for path in MANAGED if (staging / path).exists()
              or (path == LEGACY_INSTALLER and (root / path).is_file())]
    moved = []
    try:
        for relative in groups:
            target = root / relative
            if target.exists():
                move_file(target, backup / relative)
            moved.append(relative)
            if (staging / relative).exists():
                move_file(staging / relative, target)
        boot(tag)
    except Exception as error:
        print(f'Не удалось запустить {tag}: {error}', flush=True)
        for relative in reversed(moved):
            target = root / relative
            if not (staging / relative).exists() and target.exists():
                move_file(target, rejected / relative)
            if (backup / relative).exists():
                move_file(backup / relative, target)
        if not isinstance(error, EOFError):
            try:
                boot(previous_tag)
            except EOFError:
                pass  # The console closed during rollback. The restored files are ready for the next launch.
            except (OSError, RuntimeError) as error:
                raise RuntimeError(f'Файлы версии {previous_tag[1:]} восстановлены, но сервер не запустился: {error}') from error
        message = f'Обновление до {tag[1:]} не запустилось. Восстановлена версия {previous_tag[1:]}'
        message += f'. Журналы сохранены в {attempt}.'
    else:
        message = f'Установлена версия {tag[1:]}. Резервная копия сохранена в {backup}.'
    save_result(attempt, message)
    return message


def main():
    root, attempt = map(Path, sys.argv[1:3])
    previous_tag, tag = sys.argv[3:5]
    sys.path.insert(0, str(root))
    from installer import desktop_session

    channel = sys.stdout
    sys.stdout = sys.stderr

    def send(message):
        try:
            print(json.dumps(message), file=channel, flush=True)
        except OSError as error:
            raise EOFError('Окно Fooocus Nova закрыто.') from error

    def boot(version):
        send({'boot': version})
        line = sys.stdin.readline()
        if not line:
            raise EOFError('Окно Fooocus Nova закрыто.')
        error = json.loads(line).get('error')
        if error:
            raise RuntimeError(error)

    try:
        with desktop_session.exclusive(root / desktop_session.UPDATE_LOCK):
            message = install_and_restart(root, attempt, previous_tag, tag, boot)
    except Exception as error:
        save_result(attempt, f'Обновление остановлено. {error} Файлы операции и журнал сохранены в {attempt}.')
        raise
    try:
        send({'result': message})
    except EOFError:
        pass


if __name__ == '__main__':
    main()
