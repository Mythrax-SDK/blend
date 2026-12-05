#!/usr/bin/env python3
"""Scrolling live spectrogram of what the default output device is playing.

    python live_spectrogram.py              # after EasyEffects (what the headset receives)
    python live_spectrogram.py --pre        # before EasyEffects (what the apps send)
    python live_spectrogram.py --source NAME.monitor

Needs PipeWire's PulseAudio tools (parec, pactl), NumPy and Matplotlib with a Qt or GTK backend.
"""
import argparse
from collections import deque
import json
import subprocess
import threading

import numpy as np

RATE, NFFT, HOP = 48000, 8192, 1024
ROWS = 256  # log-spaced frequency rows, 20 Hz to 20 kHz

BAND_EDGES = np.geomspace(20, 20000, ROWS + 1)
_FREQUENCIES = np.fft.rfftfreq(NFFT, 1 / RATE)
_BAND_BINS = np.searchsorted(_FREQUENCIES, BAND_EDGES)
_BAND_BINS[-1] = np.searchsorted(_FREQUENCIES, BAND_EDGES[-1], side="right")
_EMPTY_BANDS = np.diff(_BAND_BINS) == 0
_BAND_CENTRES = np.sqrt(BAND_EDGES[:-1] * BAND_EDGES[1:])
_WINDOW = np.hanning(NFFT)
_WINDOW *= 2.0 / _WINDOW.sum()  # a bin-centred full-scale sine has unit amplitude


def spectrum_power(stereo):
    """Return peak amplitude squared per band, taking the louder ear at each frequency."""
    spectra = np.fft.rfft(stereo * _WINDOW[:, None], axis=0)
    power = np.max(np.abs(spectra) ** 2, axis=1)
    rows = np.maximum.reduceat(power[:_BAND_BINS[-1]], _BAND_BINS[:-1])
    # Some narrow bass bands lie between adjacent FFT bins.
    rows[_EMPTY_BANDS] = np.interp(_BAND_CENTRES[_EMPTY_BANDS], _FREQUENCIES, power)
    return rows


def select_monitor(sinks, default, graph):
    """Resolve the EasyEffects output meter's link to a Pulse monitor source."""
    monitors = {s["name"]: s["monitor_source"] for s in sinks
                if s.get("monitor_source") and s["name"] != "easyeffects_sink"}
    nodes = {obj["id"]: obj["info"]["props"].get("node.name") for obj in graph
             if obj["type"] == "PipeWire:Interface:Node"}
    # Pulse names can differ from PipeWire node names. The reported monitor
    # source, not a synthesized ".monitor" suffix, is the actual parec device.
    by_node = {s.get("properties", {}).get("node.name", s["name"]): monitors[s["name"]]
               for s in sinks if s["name"] in monitors}
    routed = set()
    for obj in graph:
        if obj["type"] != "PipeWire:Interface:Link":
            continue
        link = obj["info"]
        if nodes.get(link["output-node-id"]) != "ee_soe_output_level" or link["state"] in ("error", "unlinked"):
            continue
        dest = nodes.get(link["input-node-id"])
        if dest in by_node:
            routed.add(by_node[dest])
    if len(routed) == 1:
        return routed.pop()

    # Without EasyEffects, the default names the sink to monitor, even if other
    # sinks are playing. With EasyEffects, their RUNNING state cannot identify
    # which one receives its output when a link is absent or the graph is unavailable.
    ee_present = any(s["name"] == "easyeffects_sink" for s in sinks) or "ee_soe_output_level" in nodes.values()
    if not ee_present and default in monitors:
        return monitors[default]
    if len(monitors) == 1:
        return next(iter(monitors.values()))
    choices = ", ".join(sorted(routed or monitors.values())) or "see pactl list short sources"
    raise SystemExit(f"Cannot identify one output monitor. Select one with --source NAME ({choices}).")


def default_monitor():
    try:
        sinks = json.loads(subprocess.check_output(["pactl", "-f", "json", "list", "sinks"], text=True))
        default = subprocess.check_output(["pactl", "get-default-sink"], text=True).strip()
    except (OSError, subprocess.CalledProcessError, json.JSONDecodeError) as error:
        raise SystemExit(f"Cannot query PulseAudio outputs: {error}. Select a monitor with --source NAME.") from None
    try:
        graph = json.loads(subprocess.check_output(["pw-dump"], stderr=subprocess.DEVNULL, text=True))
    except (OSError, subprocess.CalledProcessError, json.JSONDecodeError):
        graph = []
    return select_monitor(sinks, default, graph)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pre", action="store_true", help="show the audio before EasyEffects")
    ap.add_argument("--source", help="PipeWire/PulseAudio source to capture (default: output monitor)")
    ap.add_argument("--seconds", type=float, default=12.0, help="history shown (default 12)")
    ap.add_argument("--floor", type=float, default=-100.0, help="darkest level in dBFS (default -100)")
    ap.add_argument("--frames", type=int, default=0, help=argparse.SUPPRESS)  # for testing
    ap.add_argument("--save", help=argparse.SUPPRESS)
    a = ap.parse_args()
    if not np.isfinite(a.seconds) or a.seconds < HOP / RATE:
        ap.error(f"--seconds must cover at least one analysis hop ({HOP / RATE:.3f} s)")
    if not np.isfinite(a.floor) or a.floor >= -20:
        ap.error("--floor must be below -20 dBFS")

    import matplotlib
    if a.save:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation

    source = a.source or ("easyeffects_sink.monitor" if a.pre else default_monitor())
    # PipeWire can silently route a recorder with an unknown source to the default input.
    try:
        subprocess.run(["pactl", "get-source-mute", source], stdout=subprocess.DEVNULL, check=True)
    except (OSError, subprocess.CalledProcessError):
        ap.exit(1, f"Cannot access source '{source}'. Check pactl list short sources.\n")

    cols = int(a.seconds * RATE / HOP)
    image = np.full((ROWS, cols), a.floor)

    pending = deque(maxlen=cols)
    lock = threading.Lock()
    peak = 0.0
    ended = threading.Event()

    def reader(rec):
        nonlocal peak
        ring = np.zeros((NFFT, 2))
        chunk = HOP * 8  # bytes per hop: 2 channels x 4 bytes
        try:
            while len(raw := rec.stdout.read(chunk)) == chunk:
                stereo = np.frombuffer(raw, dtype="<f4").reshape(-1, 2)
                ring[:-HOP] = ring[HOP:]
                ring[-HOP:] = stereo
                row = spectrum_power(ring)
                with lock:
                    pending.append(row)
                    peak = max(peak, float(np.abs(stereo).max()))
        finally:
            ended.set()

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
    received_audio = False

    def update(_):
        nonlocal image, peak, received_audio
        if ended.is_set():
            plt.close(fig)
            return mesh, title
        with lock:
            drained = list(pending)
            pending.clear()
            level, peak = peak, 0.0
        if drained:
            received_audio = True
            block = 10 * np.log10(np.stack(drained, axis=1) + 1e-18)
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

    command = ["parec", "-d", source, "--property=node.dont-fallback=true", "--property=node.dont-reconnect=true",
               f"--rate={RATE}", "--channels=2", "--format=float32le", "--latency-msec=30"]
    try:
        rec = subprocess.Popen(command, stdout=subprocess.PIPE)
    except OSError as exc:
        ap.exit(1, f"Could not start audio capture: {exc}\n")
    thread = threading.Thread(target=reader, args=(rec,), daemon=True)
    thread.start()
    try:
        if a.save:
            import time
            for _ in range(a.frames or 60):
                time.sleep(0.05)
                update(None)
                if ended.is_set():
                    break
        else:
            anim = FuncAnimation(fig, update, interval=50, cache_frame_data=False)  # noqa: F841
            plt.show()
        if ended.is_set() or rec.poll() is not None:
            ap.exit(1, f"Audio capture from '{source}' ended. Check the source with pactl list short sources.\n")
        if a.save:
            if not received_audio:
                ap.exit(1, f"No audio frames received from '{source}'.\n")
            fig.savefig(a.save, dpi=100)
    finally:
        rec.terminate()
        try:
            rec.wait(timeout=2)
        except subprocess.TimeoutExpired:
            rec.kill()
            rec.wait()
        thread.join()
        rec.stdout.close()
        plt.close(fig)


if __name__ == "__main__":
    main()
