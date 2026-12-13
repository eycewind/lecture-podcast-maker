# Lecture Podcast Maker

Turns lecture slides (PDF) and a two-host podcast script into:

- **an MP3 podcast** with two AI voices,
- **a 1080p MP4 video** that shows each slide while the hosts discuss it, timed to the audio,
- **a YouTube description** with chapter timestamps and credits.

Everything runs locally. Voices come from [Chatterbox](https://github.com/resemble-ai/chatterbox), an open-source text-to-speech model that runs on an NVIDIA GPU.

```
script.txt + slides.pdf + 2 voice clips  ──►  make_episode.py  ──►  episode.mp3, episode.mp4, chapters
```

## Requirements

- Windows or Linux
- An NVIDIA GPU with 8 GB or more of VRAM (tested on an RTX 4060 Laptop GPU: a 20-minute episode takes about 8 minutes)
- [Miniconda](https://docs.anaconda.com/miniconda/) or Anaconda
- About 10 GB of free disk space (environment, PyTorch, about 3 GB of model files)

It also runs on CPU only, but about 5 times slower.

## Setup

```bat
conda create -n chatterbox python=3.11 -y
conda activate chatterbox
pip install -r requirements.txt
conda install -c conda-forge ffmpeg -y
```

### Then install the GPU build of PyTorch

On Windows, `pip` installs a CPU-only PyTorch by default. Replace it with the CUDA build that matches your GPU:

| GPU | Command |
|---|---|
| RTX 30xx / 40xx | `pip install torch==2.6.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu124 --force-reinstall` |
| RTX 50xx (Blackwell) | `pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu128 --force-reinstall` |

RTX 50-series cards need a PyTorch build for CUDA 12.8 or newer (PyTorch 2.7+). `chatterbox-tts` may pin an older torch; if pip warns about that after the command above, try the speed test first, since it usually still works.

### Check it

```bat
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
python tools/chatterbox_speed_test.py
```

The first line should print `True` and your GPU's name. The speed test downloads the model (about 3 GB, once) and prints how fast it generates speech. A factor below 1.0x real time means an episode is generated faster than it plays.

## Voices

Each host needs a **10 to 20 second reference clip**: clean speech, one speaker, no music or background noise. Chatterbox copies the voice and speaking style from it. Put the clips in a `voices` folder:

```bat
mkdir voices
ffmpeg -ss 00:03:00 -t 15 -i source.mp3 -ac 1 -ar 24000 -af loudnorm voices\host_a.wav
```

To hear how a clip sounds cloned, in three delivery styles:

```bat
python tools/chatterbox_style_test.py voices\host_a.wav
```

**Use only voices you have the right to use.** For anything published, use your own voice, a voice with the speaker's written permission, or a voice not cloned from a real person (for example, Chatterbox's built-in voice). Voice files are excluded from this repository by `.gitignore`.

## Writing a script

A script is a plain text file. See [`examples/cs320_week4_script.txt`](examples/cs320_week4_script.txt).

```
# series: Neurons from Scratch
# title: CS320 Week 4 - Activation, Loss and Cost Functions
# course: CS320 Artificial Neural Networks and Deep Learning
# voice S: voices/host_a.wav
# voice A: voices/host_b.wav
# pitch A: 0.97
# credit: Lecture slides by ...

[slide 1 | Introduction]
S: Welcome back to the show.
A: Today we're looking at loss functions.

[slide 2 | Mean squared error]
S[lively]: Wait, why square the error?
A: Because it punishes large mistakes much harder.

[slide 3]
A: A slide marker with no title changes the slide without starting a new chapter.
```

| Element | Meaning |
|---|---|
| `# voice X: file.wav` | Reference clip for speaker `X` (any short name) |
| `# pitch X: 0.97` | Optional pitch change for speaker `X` (below 1 = lower, 1.0 = unchanged) |
| `# credit: ...` | Added to the YouTube description (repeatable) |
| `[slide N \| Title]` | Show page `N` of the PDF from here on; the title becomes a YouTube chapter |
| `X: text` | A line spoken by `X` |
| `X[lively]: text` | Delivery style: `neutral` (default), `lively` or `expressive` |

Tips:
- Write numbers and math as they should be spoken ("zero point one", "y hat", "e to the z").
- Two slide markers in a row (for example, a section-title slide) hold the first one on screen for about 3 seconds.

## Making an episode

```bat
python make_episode.py examples\cs320_week4_script.txt --pdf CS320_Week4.pdf
```

The output goes into a folder named after the script:

```
cs320_week4_script/
  <title>.mp3
  <title>.mp4
  <title> - YouTube description.txt
  segs/      one cached audio file per spoken line
  slides/    rendered slide images
```

Options:

| Flag | Use |
|---|---|
| `--only-audio` | Make only the MP3 and the description |
| `--tts dummy` | Test the pipeline quickly with a tone instead of voices |
| `--allow-cpu` | Run without a GPU (the script stops otherwise, to avoid a slow run by accident) |
| `--out DIR` | Choose the output folder |

**It's resumable.** Every spoken line is cached in `segs/`. If a run stops, run the same command again and it continues where it stopped. If you edit a line, change a style tag or a pitch, only the affected lines are generated again. To redo one line, delete its file in `segs/`.

## Troubleshooting

| Problem | Fix |
|---|---|
| `TypeError: 'NoneType' object is not callable` at `PerthImplicitWatermarker` | `pip install "setuptools<81"` (already in requirements.txt) |
| "No CUDA GPU visible" when connected over SSH on Windows | SSH sessions on Windows often can't use the GPU. Run it at the machine or over Remote Desktop, or start it from a Task Scheduler task set to run only when the user is logged on |
| `torch.cuda.is_available()` is `False` | The CPU-only PyTorch is installed; repeat the GPU PyTorch step |
| Symlink warnings from `huggingface_hub` | Harmless; set `HF_HUB_DISABLE_SYMLINKS_WARNING=1` to hide them |
| A line sounds wrong | Edit its text (or delete its file in `segs/`) and run again |

## Notes

- Chatterbox adds an inaudible watermark (Resemble AI's PerTh) to all generated audio, marking it as AI-generated.
- If you publish episodes, say in the description that the voices are AI-generated. The generated description already includes that line.
