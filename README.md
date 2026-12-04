# Blend

Blend builds stereo playback presets for EasyEffects on Linux. Start with **Tight Kick + Galaxy S26+ Vocals** if you like deep bass and want to follow the singer through a busy chorus. Try **Fidelity Surround** on headphones if you're more interested in how a stereo recording fills the space around you. [Quick start](#quick-start-on-arch-linux-or-cachyos) · [Preset commands](#choosing-a-preset)

### Tight Kick bass

Listen to a kick over a sustained synth bass. Ideally you can feel the weight of the bass note and still pick out the front edge of each drum hit. Blend adjusts the filter's timing so the low thump and the higher-frequency attack arrive closer together. A compressor working below 65 Hz reins in the biggest sub-bass peaks. The Universal preset carries the AirPods reference's deep bass contour. The laptop preset puts the punch around 125–150 Hz, where small speakers have a better chance of reproducing it.

### Galaxy S26+ Vocals

On a track with a centered lead vocal and wide guitars, listen for how easily you can follow the words when the guitars come in. Inspired by the Galaxy S26+ speaker response, Blend gives the center a gentle lift around 1.25 and 2.3 kHz and eases back around 4.2 kHz. That brings out vocal presence while keeping the upper mids smooth. The adjustment follows whatever the left and right channels have in common, so a centered snare gets some of that shaping too. [S26+ speaker measurements](https://www.notebookcheck.net/Will-the-Exynos-2600-save-the-unwanted-flagship-Samsung-Galaxy-S26-review.1272005.0.html#c15994743)

### Spatial audio on headphones

Try **Fidelity Surround** (`--surround`) with a live stereo recording. Blend uses room impulse responses that capture how a speaker reaches each ear, including the direct sound and its reflections. It feeds the difference between left and right into a virtual surround pair. Listen for applause or wide guitar delays wrapping farther around you while a centered singer stays up front. A mono recording sends nothing to that extra pair. [ASH Listening Set](https://github.com/ShanonPearce/ASH-Listening-Set#binaural-room-impulse-responses)

**Tight Kick** leaves the room ambience to the recording. For more directional cues, `--atmos` places virtual speakers to the sides, behind you, and overhead, with room reverb set to zero by default. For a game or player that already renders binaural audio, `--binaural` keeps its left and right ear signals independent. When comparing presets, replay the same passage at a similar perceived volume.

## Quick start on Arch Linux or CachyOS

For a native PipeWire desktop, install the generator, playback engine, and effect plugins. On an existing PulseAudio desktop, installing `pipewire-pulse` switches the PulseAudio server implementation. [Arch PipeWire guide](https://wiki.archlinux.org/title/PipeWire) · [EasyEffects package](https://archlinux.org/packages/extra/x86_64/easyeffects/)

```bash
sudo pacman -Syu --needed git python python-numpy python-scipy \
    easyeffects lsp-plugins-lv2 calf pipewire pipewire-audio pipewire-pulse pipewire-alsa wireplumber

git clone https://github.com/novesce/blend.git
cd blend
python blend.py --tight-kick --universal
```

Start EasyEffects, open its **Output** presets and select **Blend Tight Kick Galaxy S26+ Vocals (Universal)**. To load it from a terminal while EasyEffects is running:

```bash
easyeffects -l 'Blend Tight Kick Galaxy S26+ Vocals (Universal)'
easyeffects -a output
```

Choose your physical headphones or speakers as the system output. Play a song and check that the app appears in the EasyEffects output player list. `wpctl status` shows the devices and streams. To reuse a preset on reconnect, associate it with the device and port in EasyEffects' preset autoload settings. Enable EasyEffects at login if you want it processing from the start of each session.

For Bluetooth headphones, systems that still need Bluetooth support can install and start BlueZ. Pair the device and select its stereo playback profile in your desktop sound settings.

```bash
sudo pacman -S --needed bluez bluez-utils
sudo systemctl enable --now bluetooth.service
```

### Optional Arch package

To install the `blend-audio` command with pacman, build the included VCS package as your normal user. From the root of the clone:

```bash
sudo pacman -S --needed base-devel
(cd packaging/arch && makepkg -si)
blend-audio --tight-kick --universal
```

The package builds from the GitHub repository. It includes the reference filters, data credits, and license texts. The audio packages in the quick start provide native playback.

## Choosing a preset

Run these from the clone, or substitute `blend-audio` for `python blend.py` after installing the Arch package.

| Output or mix | Command |
| --- | --- |
| AirPods Max / Max 2 with Tight Kick and Galaxy S26+ Vocals | `python blend.py --tight-kick --galaxy-s26-plus` |
| Uncalibrated stereo headphones, IEMs, or unfamiliar output | `python blend.py --tight-kick --universal` |
| Laptop speakers | `python blend.py --tight-kick --speakers laptop` |
| Full-range desktop speakers | `python blend.py --tight-kick --speakers desktop` |
| A measured headphone, such as Sennheiser HD600 | `python blend.py --tight-kick --hp hd600` |
| A local AutoEQ, Equalizer APO, or REW correction | `python blend.py --tight-kick --eq my-headphones.txt` |
| Stereo music with virtual room and surround cues | `python blend.py --surround` |
| Stereo music through a virtual speaker layout with height cues | `python blend.py --atmos` |
| An existing binaural mix with independent ear channels | `python blend.py --binaural` |

The AirPods command writes **Blend Atmos Binaural Tight Kick Galaxy S26+ Vocals (AirPods Max)** using the project's saved AirPods Max reference. Running `--tight-kick` alone selects the earlier **Galaxy Mids Voice Focus Plus** variant. All spatial modes take stereo PCM input. Any Dolby Atmos object decoding or head tracking happens upstream.

Run `python blend.py --help` for the full CLI. The Universal, AirPods and speaker Tight Kick presets work offline with the bundled data. Measured headphone and room modes fetch the ASH file index and relevant filters on first use, then cache them under `$XDG_CACHE_HOME/ashbuild` or `~/.cache/ashbuild`.

## Other Linux distributions and Flatpak

Use a PipeWire session with WirePlumber and EasyEffects 8.x. For native EasyEffects, install your distribution's LSP LV2 and Calf LV2 packages. Tight Kick uses LSP's limiter and multiband compressor. Some other Blend presets also use Calf. The generator needs Git, Python 3.10 or newer, NumPy and SciPy. You can install the Python dependencies in a virtual environment from the clone:

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
```

Alternatively, install EasyEffects from Flathub and launch it once. From the clone, generate the preset into its data directory and select it in the app. [EasyEffects on Flathub](https://flathub.org/apps/com.github.wwmm.easyeffects)

```bash
flatpak install flathub com.github.wwmm.easyeffects
flatpak run com.github.wwmm.easyeffects
```

```bash
python blend.py --tight-kick --universal \
    --ee-dir "$HOME/.var/app/com.github.wwmm.easyeffects/data/easyeffects"
```

Blend detects existing Flatpak data first. If you also use native EasyEffects, target it explicitly with `--ee-dir "${XDG_DATA_HOME:-$HOME/.local/share}/easyeffects"`. To generate files without installing them, pass `--out ./presets`. Keep both the `output/` JSON and the matching `irs/` filter.

## CUDA and processing rate

With a working NVIDIA driver on Arch or CachyOS, install `python-cupy` to enable CUDA. The default `--compute auto` picks a working backend. Use `--compute cuda` to require GPU generation or `--compute cpu` to require CPU generation. [Arch CuPy package](https://archlinux.org/packages/extra/x86_64/python-cupy/)

```bash
sudo pacman -S --needed python-cupy
python blend.py --tight-kick --galaxy-s26-plus --compute cuda
```

The default Tight Kick filter is 48 kHz. Set `--ir-rate 96000` for a PipeWire graph running at 96 kHz. Match the **processing graph rate**, even when the song's sample rate differs. Matching the rates avoids a convolver level change observed in EasyEffects 8.3.3.

## Tests and licenses

`python -m unittest -v test_tight_kick` checks bass and vocal preservation, exports at different rates, and recovery from an interrupted preset write. It also compares CPU and CUDA synthesis when a compatible GPU is available. Tests generate their presets in temporary directories.

The Python code and tests use **GNU GPL version 3 only**. The bundled acoustic data have separate terms, including CC BY-NC-SA 4.0 for the voicing curves and Tight Kick reference impulse. See the notices before redistributing filters or using the measurement data commercially. [GPLv3](LICENSE) · [Audio data licenses and attribution](THIRD_PARTY.md)
