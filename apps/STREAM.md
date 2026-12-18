# Comfort / streaming

Run from the repository root. Use the README environment with Python 3.11 and NumPy 2.
The desktop player additionally uses PyQt5 with QtMultimedia. In the activated
audio-pause environment run the following.

    conda install -c conda-forge "pyqt=5" "numpy>=2"
    python -m pytest -q
    python apps/stream.py

The default demo synthesizes a chord. Local files are optional and must stay
under ignored data/clips/. For the private listening examples place the original
12-second Strings-12s.wav and 7-second Vocal-7s.wav clips there. Never commit recordings.

- Open file loads a WAV or MP3 supported by libsndfile. Playback is 48 kHz mono.
- Freeze sustains the current position. Resume continues. Pause mutes.
- Target (s) and Freeze at target play two seconds of lead-in. Stop unlocks presets.
- Sine + Noise / Vocal, Transient Off, Noise 35% is the listening choice for the
  vocal excerpt at 4.000 s. This is not a universal optimum. Reset returns to 100%.
- Use position copies the playhead to Target. Transcribe target runs the existing
  apps/transcribe.py in a separate process on the original file at that time.
  Look in outputs/notes_*/ for the keyboard PNG, pitched and solo WAVs, and run.log.
  This is offline analysis. No microphone or sample-accurate live pitch preview.
- Export 5 s renders a new hold, not a recording of slider movements.

The shared entry point is apps.comfort.comfort_freezer(x, fs, t0). It inherits
SineNoiseFreezer. The GUI sends controls to a separate Qt output worker.
Analysis occurs in this worker with buffered output, so slow devices can still
underrun. The two reference methods use the team's shared defaults. Waveform Loop
is experimental. No changes to shared defaults, training data, model or evaluation.
