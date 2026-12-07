"""Thermal watchdog: pauses training when the GPU runs hot, resumes when it cools.

Every 15 s: read GPU temperature/power. If temp >= PAUSE_C, suspend every training
process (python -m train.* and its data workers). Resume once temp <= RESUME_C.
If temp ever reaches KILL_C, kill them (checkpoints are saved every eval).
Logs to runs/thermal.log.

Usage: python -m tools.thermal_guard [--pause 85 --resume 72 --kill 92]
"""
from __future__ import annotations

import argparse
import time

import psutil
import pynvml


def training_procs():
    out = []
    for p in psutil.process_iter(["pid", "name", "cmdline"]):
        try:
            cmd = " ".join(p.info["cmdline"] or [])
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
        if "train.phase" in cmd:
            out.append(p)
            try:
                out += p.children(recursive=True)
            except psutil.NoSuchProcess:
                pass
    # dedupe: suspending a process twice and resuming once would leave it frozen
    uniq = {}
    for p in out:
        try:
            if p.name().lower() != "conhost.exe":
                uniq[p.pid] = p
        except psutil.NoSuchProcess:
            pass
    return list(uniq.values())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pause", type=int, default=85)
    ap.add_argument("--resume", type=int, default=72)
    ap.add_argument("--kill", type=int, default=92)
    ap.add_argument("--every", type=float, default=15)
    a = ap.parse_args()
    pynvml.nvmlInit()
    h = pynvml.nvmlDeviceGetHandleByIndex(0)
    paused = []
    log = open("runs/thermal.log", "a", buffering=1)
    log.write(f"{time.strftime('%H:%M:%S')} guard started pause>={a.pause} resume<={a.resume} kill>={a.kill}\n")
    peak = 0
    while True:
        t = pynvml.nvmlDeviceGetTemperature(h, pynvml.NVML_TEMPERATURE_GPU)
        w = pynvml.nvmlDeviceGetPowerUsage(h) / 1000
        peak = max(peak, t)
        stamp = time.strftime("%H:%M:%S")
        if t >= a.kill:
            for p in training_procs():
                try:
                    p.kill()
                except psutil.NoSuchProcess:
                    pass
            log.write(f"{stamp} KILL temp={t}C power={w:.0f}W - training killed\n")
            paused = []
        elif t >= a.pause and not paused:
            paused = training_procs()
            for p in paused:
                try:
                    p.suspend()
                except psutil.NoSuchProcess:
                    pass
            log.write(f"{stamp} PAUSE temp={t}C power={w:.0f}W - suspended {len(paused)} procs\n")
        elif paused and t <= a.resume:
            for p in paused:
                try:
                    p.resume()
                except psutil.NoSuchProcess:
                    pass
            log.write(f"{stamp} RESUME temp={t}C\n")
            paused = []
        else:
            log.write(f"{stamp} temp={t}C power={w:.0f}W peak={peak}C {'PAUSED' if paused else ''}\n")
        time.sleep(a.every)


if __name__ == "__main__":
    main()
