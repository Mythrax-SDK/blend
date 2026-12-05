#!/usr/bin/env python3
"""Scrolling live spectrogram of what the default output device is playing.

    python live_spectrogram.py              # after EasyEffects (what the headset receives)
    python live_spectrogram.py --pre        # before EasyEffects (what the apps send)
    python live_spectrogram.py --source NAME.monitor

Needs PipeWire's PulseAudio tools (parec, pactl), NumPy and Matplotlib with a Qt or GTK backend.
"""
import argparse
import subprocess
import threading

import numpy as np

RATE, NFFT, HOP = 48000, 8192, 1024
ROWS = 256  # log-spaced frequency rows, 20 Hz to 20 kHz


def default_monitor():
    sinks = subprocess.run(["pactl", "list", "sinks", "short"], capture_output=True, text=True, check=True)
    names = [line.split("\t")[1] for line in sinks.stdout.splitlines() if "\t" in line]
    default = subprocess.run(["pactl", "get-default-sink"], capture_output=True, text=True, check=True).stdout.strip()
    if default == "easyeffects_sink":
        # EasyEffects is the default: prefer the hardware sink that is actually playing.
        running = [line.split("\t")[1] for line in sinks.stdout.splitlines()
                   if line.rstrip().endswith("RUNNING") and "easyeffects" not in line]
        default = running[0] if running else next((n for n in names if "easyeffects" not in n), default)
    return default + ".monitor"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pre", action="store_true", help="show the audio before EasyEffects")
    ap.add_argument("--source", help="PipeWire/PulseAudio source to capture (default: output monitor)")
    ap.add_argument("--seconds", type=float, default=12.0, help="history shown (default 12)")
    ap.add_argument("--floor", type=float, default=-100.0, help="darkest level in dBFS (default -100)")
    ap.add_argument("--frames", type=int, default=0, help=argparse.SUPPRESS)  # for testing
    ap.add_argument("--save", help=argparse.SUPPRESS)
    a = ap.parse_args()

    import matplotlib
    if a.save:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation

    source = a.source or ("easyeffects_sink.monitor" if a.pre else default_monitor())
    procs = {}

    cols = int(a.seconds * RATE / HOP)
    image = np.full((ROWS, cols), a.floor)
    window = np.hanning(NFFT)
    scale = 2.0 / window.sum()
    freqs = np.fft.rfftfreq(NFFT, 1 / RATE)
    edges = np.geomspace(20, 20000, ROWS + 1)
    # Each row takes the loudest FFT bin in its band; narrow bass rows interpolate instead.
    lo = np.searchsorted(freqs, edges[:-1])
    hi = np.maximum(np.searchsorted(freqs, edges[1:]), lo + 1)
    centres = np.sqrt(edges[:-1] * edges[1:])
    sparse = hi - lo <= 1

    queues = {}  # capture key -> spectrum rows (power) waiting to be drawn
    lock = threading.Lock()
    peak = [0.0]

    def reader(key, command):
        rec = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        procs[key] = rec
        ring = np.zeros(NFFT)
        chunk = HOP * 8  # bytes per hop: 2 channels x 4 bytes
        while True:
            raw = rec.stdout.read(chunk)
            if len(raw) < chunk:
                break
            stereo = np.frombuffer(raw, dtype="<f4").reshape(-1, 2)
            ring = np.concatenate([ring[HOP:], stereo.mean(axis=1)])
            mag = np.abs(np.fft.rfft(ring * window)) * scale
            row = np.maximum.reduceat(mag, lo)[:ROWS]
            row[sparse] = np.interp(centres[sparse], freqs, mag)
            with lock:
                queues.setdefault(key, []).append(row ** 2)
                peak[0] = max(peak[0], float(np.abs(stereo).max()))
        with lock:
            procs.pop(key, None)

    def capture(key, target):
        command = ["parec", *target, f"--rate={RATE}", "--channels=2", "--format=float32le", "--latency-msec=30"]
        threading.Thread(target=reader, args=(key, command), daemon=True).start()

    capture("mix", ["-d", source])

    fig, ax = plt.subplots(figsize=(12, 6))
    fig.canvas.manager.set_window_title("Live spectrogram")
    mesh = ax.imshow(image, origin="lower", aspect="auto", cmap="magma", vmin=a.floor, vmax=-20,
                     extent=(-a.seconds, 0, 0, ROWS), interpolation="nearest")
    ticks = [20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000]
    ax.set_yticks([ROWS * np.log(t / 20) / np.log(1000) for t in ticks])
    ax.set_yticklabels(["20", "50", "100", "200", "500", "1k", "2k", "5k", "10k", "20k"])
    ax.set_xlabel("Seconds ago")
    ax.set_ylabel("Frequency (Hz)")
    title = ax.set_title(source, loc="left", fontsize=10)
    fig.colorbar(mesh, ax=ax, label="Level (dBFS)")
    fig.tight_layout()
    held = [0.0, 0]

    def update(_):
        nonlocal image
        with lock:
            drained = [rows for rows in queues.values() if rows]
            queues.clear()
            level, peak[0] = peak[0], 0.0
        if drained:
            # Sum the apps' power, lining each one up against the newest column.
            width = min(max(len(rows) for rows in drained), cols)
            power = np.zeros((ROWS, width))
            for rows in drained:
                rows = rows[-width:]
                power[:, width - len(rows):] += np.stack(rows, axis=1)
            block = 10 * np.log10(power + 1e-18)
            image = np.concatenate([image[:, block.shape[1]:], block], axis=1)
            mesh.set_data(image)
        # Hold the peak readout for about two seconds so it can be read.
        held[1] -= 1
        if level >= held[0] or held[1] <= 0:
            held[0], held[1] = level, 40
        db = 20 * np.log10(held[0] + 1e-9)
        title.set_text(f"{source}    peak {db:+.1f} dBFS" + ("   CLIPPING" if held[0] >= 1.0 else ""))
        title.set_color("red" if held[0] >= 1.0 else "black")
        return mesh, title

    try:
        if a.save:
            import time
            for _ in range(a.frames or 60):
                time.sleep(0.05)
                update(None)
            fig.savefig(a.save, dpi=100)
        else:
            anim = FuncAnimation(fig, update, interval=50, cache_frame_data=False)  # noqa: F841
            plt.show()
    finally:
        for proc in list(procs.values()):
            if proc is not None:
                proc.terminate()


if __name__ == "__main__":
    main()
