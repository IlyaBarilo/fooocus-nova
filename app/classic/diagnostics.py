"""Local, exportable measurements for the Fooocus FIFO worker."""
import csv
from datetime import datetime, timezone
import io
import json
import os
from pathlib import Path
import re
import subprocess
import threading
import time
import uuid
import zipfile

import psutil
from PIL import Image


ROOT = Path(__file__).resolve().parents[2]
LOGS = ROOT / "local" / "outputs" / "diagnostics"
PREFERENCE = ROOT / "local" / "runtime" / "classic" / "diagnostics.json"
RECORD_FOLDER = re.compile(r"[0-9]{8}-[0-9]{6}-[0-9a-f]{12}")
log_lock = threading.Lock()
active_recordings = set()
STATUS_LABELS = {"running": "в работе", "finished": "завершено", "cancelled": "отменено", "error": "ошибка"}


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(uuid.uuid4().hex + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temp, path)


def enabled():
    try:
        return json.loads(PREFERENCE.read_text(encoding="utf-8"))["enabled"]
    except (OSError, KeyError, ValueError):
        return True


def set_enabled(value):
    save_json(PREFERENCE, {"enabled": bool(value)})


def record(task):
    with log_lock:
        if enabled():
            try:
                recording = Recording(task)
                active_recordings.add(recording)
                return recording
            except Exception as error:
                print("Diagnostics:", error)
    return None


def clear_logs():
    with log_lock:
        for recording in active_recordings:
            recording.stop.set()
        for recording in active_recordings:
            recording.thread.join()
        active_recordings.clear()
        root = LOGS.resolve()
        for folder in root.glob("*"):
            if not RECORD_FOLDER.fullmatch(folder.name) or not folder.is_dir() or folder.resolve() != folder:
                continue
            (folder / "memory.csv").unlink(missing_ok=True)
            (folder / "operation.json").unlink(missing_ok=True)
            if not any(folder.iterdir()):
                folder.rmdir()


class Recording:
    def __init__(self, task):
        self.started = time.monotonic()
        now = datetime.now(timezone.utc)
        self.folder = LOGS / (now.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:12])
        self.folder.mkdir(parents=True)
        speed = getattr(task, "performance_selection", None)
        self.row = dict(started_utc=now.isoformat(), operation=task.generator,
                        model=getattr(task, "upscale_model", None) or task.generator,
                        mode=getattr(speed, "value", None), status="running",
                        ram_total_mib=round(psutil.virtual_memory().total / 1024**2))
        if getattr(task, "history_parent", None):
            self.row["operation"] = getattr(task, "edit_operation", "sdxl-inpaint")
        if getattr(task, "upscale_model", None):
            self.row["operation"] = "Увеличить"
        elif task.generator == "Изменить словами":
            self.row["model"] = "Qwen-Image-Edit-2511"
            self.row["steps"] = task.edit_steps
            self.row["mode"] = "Speed" if task.edit_steps == 4 else "Quality"
        elif task.generator == "FLUX.2 Klein 4B" and getattr(task, "source_key", None):
            from flux_jobs import SPEED_STEPS
            self.row["operation"] = "flux2-klein-edit"
            self.row["steps"] = SPEED_STEPS[speed.value]
        elif task.generator == "Удалить объект":
            import history_edits
            self.row["model"] = getattr(task, "removal_model", None) or history_edits.removal_model(history_edits.AUTO_MODEL)
        elif getattr(task, "base_model_name", None) and task.generator == "SDXL (Fooocus)":
            self.row["model"] = task.base_model_name
        self.row["source"] = getattr(task, "source_key", None) or getattr(task, "history_parent", None)
        self.row["requested_size"] = str(getattr(task, "aspect_ratios_selection", "")).split(" ")[0]
        save_json(self.folder / "operation.json", self.row)
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.sample, daemon=True)
        self.thread.start()

    def sample(self):
        proc = psutil.Process()
        peaks = {}
        try:
            with (self.folder / "memory.csv").open("w", newline="", encoding="utf-8") as file:
                writer = csv.writer(file)
                writer.writerow(["elapsed_s", "gpu", "name", "driver", "total_vram_mib", "used_vram_mib", "rss_mib"])
                while True:
                    rss = 0
                    for child in [proc, *proc.children(recursive=True)]:
                        try:
                            rss += child.memory_info().rss
                        except (psutil.NoSuchProcess, psutil.AccessDenied):
                            continue
                    rss = round(rss / 1024**2)
                    self.row["peak_rss_mib"] = max(self.row.get("peak_rss_mib", 0), rss)
                    elapsed = round(time.monotonic() - self.started, 3)
                    try:
                        data = subprocess.check_output(
                            ["nvidia-smi", "--query-gpu=index,name,driver_version,memory.total,memory.used",
                             "--format=csv,noheader,nounits"], text=True, timeout=3,
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0), stderr=subprocess.DEVNULL)
                        for index, name, driver, total, used in csv.reader(io.StringIO(data), skipinitialspace=True):
                            writer.writerow([elapsed, index, name, driver, total, used, rss])
                            peaks[index] = dict(name=name, driver=driver, total_mib=int(total),
                                                peak_mib=max(int(used), peaks.get(index, {}).get("peak_mib", 0)))
                    except (OSError, subprocess.SubprocessError, ValueError) as error:
                        self.row["gpu_sampling_error"] = str(error)
                        writer.writerow([elapsed, "", "", "", "", "", rss])
                    file.flush()
                    if self.stop.wait(1):
                        break
        except Exception as error:
            self.row["sampling_error"] = str(error)
        self.row["gpus"] = peaks

    def finish(self, task, error):
        try:
            self.row["seconds"] = round(time.monotonic() - self.started, 3)
            self.stop.set()
            self.thread.join()
            self.row.update(status="cancelled" if task.last_stop == "stop" else "error" if error else "finished",
                            output_count=len(task.results))
            if error:
                self.row["error"] = str(error)[-2000:]
            for result in task.results:
                if isinstance(result, (str, Path)):
                    image_path = ROOT / "local" / "outputs/classic" / result
                    if image_path.is_file():
                        try:
                            with Image.open(image_path) as image:
                                self.row["output_size"] = list(image.size)
                                metrics = json.loads(image.info.get("fooocus_flux") or image.info.get("qwen_edit_metrics") or "{}")
                                for key in ("revision", "steps", "dtype", "offload", "pipeline_setup_s",
                                            "pipeline_call_s", "peak_cuda_allocated_bytes", "device"):
                                    if key in metrics:
                                        self.row[key] = metrics[key]
                        except (OSError, ValueError):
                            pass
                        break
            with log_lock:
                if self in active_recordings:
                    active_recordings.remove(self)
                    save_json(self.folder / "operation.json", self.row)
        except Exception as issue:
            print("Diagnostics:", issue)


def export_logs():
    dest = ROOT / "local" / "runtime" / "classic" / "exports"
    dest.mkdir(parents=True, exist_ok=True)
    path = dest / ("fooocus-nova-diagnostics-" + uuid.uuid4().hex[:12] + ".zip")
    lines = []
    with log_lock, zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        for operation in sorted(LOGS.glob("*/operation.json")):
            data = operation.read_bytes()
            row = json.loads(data)
            status = STATUS_LABELS.get(row["status"], row["status"])
            lines.append(f"{row['started_utc']}  {row['operation']}  {status}  "
                         f"{row.get('seconds', '…')} с  ОЗУ {row.get('peak_rss_mib', '…')} МБ  "
                         + ", ".join(f"{gpu['name']}: {gpu['peak_mib']} МБ" for gpu in row.get("gpus", {}).values()))
            archive.writestr("operations/" + operation.parent.name + "/operation.json", data)
            samples = operation.with_name("memory.csv")
            if samples.is_file():
                archive.write(samples, "operations/" + operation.parent.name + "/memory.csv")
        for folder in sorted((ROOT / "local" / "outputs/checks/gpu").glob("*")):
            if not (folder / "report.json").is_file():
                continue
            report = json.loads((folder / "report.json").read_text(encoding="utf-8"))
            lines.append(f"Стендовый прогон {folder.name} — {report['host']['gpu']}")
            for case, row in report["cases"].items():
                lines.append(f"  {case}  {row['model']}  {row['status']}  {row.get('seconds', '—')} с  "
                             f"VRAM {row.get('vram_peak_mib', '—')} МБ  ОЗУ {row.get('rss_peak_mib', '—')} МБ")
            for file in sorted(folder.iterdir()):
                if file.is_file() and file.suffix in (".json", ".jsonl", ".csv", ".stderr"):
                    archive.write(file, "benchmarks/" + folder.name + "/" + file.name)
        summary = "\n".join(lines) or "Записанных операций пока нет."
        archive.writestr("summary.txt", summary)
    return summary, str(path)
