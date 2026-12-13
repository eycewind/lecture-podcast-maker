"""
make_episode.py - turn a tagged podcast script + lecture PDF into:
  <out>/<name>.mp3            podcast audio
  <out>/<name>.mp4            slide video synced to the audio (1080p)
  <out>/<name> - YouTube description.txt   title, chapters, credits

Usage (in the chatterbox conda env):
  python make_episode.py cs320_week4_script.txt --pdf CS320_Week4.pdf
  python make_episode.py script.txt --pdf slides.pdf --only-audio
  python make_episode.py script.txt --pdf slides.pdf --tts dummy     # quick pipeline test, no AI voice
  python make_episode.py script.txt --pdf slides.pdf --allow-cpu     # no GPU: allow the (slow) CPU

Resumable: every spoken line is cached in <out>/segs. Re-running only voices lines
that are new or edited. Delete a segment file to force it to be redone.
Needs: chatterbox-tts, torch (CUDA build for GPU), pymupdf, numpy, soundfile, ffmpeg on PATH.
"""
import argparse, hashlib, re, subprocess, sys, time, shutil
from pathlib import Path
import numpy as np
import soundfile as sf

SR = 24000
STYLES = {  # name: (exaggeration, cfg_weight)
    "neutral": (0.5, 0.5),
    "lively": (0.75, 0.4),
    "expressive": (1.0, 0.3),
}
GAP_CHUNK, GAP_LINE, GAP_SLIDE = 0.12, 0.35, 0.45
TITLE_HOLD = 2.5   # seconds a slide with no talk under it (a section title) stays on screen
MAX_CHARS = 260
LINE_RE = re.compile(r"^([A-Za-z]\w*)(?:\[(\w+)\])?:\s*(.+)$")
SLIDE_RE = re.compile(r"^\[slide\s+(\d+)\s*(?:\|\s*(.*?))?\]\s*$", re.I)


# ---------------------------------------------------------------- script parsing
def parse_script(path):
    meta, voices, pitch, credits, events = {}, {}, {}, [], []
    for n, raw in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        line = raw.strip()
        if not line:
            continue
        if line.startswith("#"):
            m = re.match(r"#\s*([\w ]+?)\s*:\s*(.+)$", line)
            if m:
                key, val = m.group(1).strip().lower(), m.group(2).strip()
                if key.startswith("voice "):
                    voices[key.split()[1].upper()] = val
                elif key.startswith("pitch "):
                    pitch[key.split()[1].upper()] = float(val)
                elif key == "credit":
                    credits.append(val)
                else:
                    meta[key] = val
            continue
        m = SLIDE_RE.match(line)
        if m:
            events.append(("slide", int(m.group(1)), (m.group(2) or "").strip()))
            continue
        m = LINE_RE.match(line)
        if not m:
            sys.exit(f"Line {n}: can't parse: {raw}")
        spk, style, text = m.group(1).upper(), (m.group(2) or "neutral").lower(), m.group(3).strip()
        if style not in STYLES:
            sys.exit(f"Line {n}: unknown style [{style}]; use one of {list(STYLES)}")
        events.append(("line", spk, style, text))
    if not any(e[0] == "slide" for e in events):
        sys.exit("Script has no [slide N] markers.")
    return meta, voices, pitch, credits, events


def chunk_text(text):
    sents = re.split(r"(?<=[.?!])\s+", text)
    chunks, cur = [], ""
    for s in sents:
        if cur and len(cur) + 1 + len(s) > MAX_CHARS:
            chunks.append(cur); cur = s
        else:
            cur = f"{cur} {s}".strip()
    if cur:
        chunks.append(cur)
    return chunks


# ---------------------------------------------------------------- audio helpers
def trim(a, thresh_db=-45, pad=0.04):
    if a.size == 0:
        return a
    win = int(SR * 0.01)
    n = len(a) // win
    if n == 0:
        return a
    rms = np.sqrt(np.mean(a[: n * win].reshape(n, win) ** 2, axis=1) + 1e-12)
    loud = np.where(20 * np.log10(rms) > thresh_db)[0]
    if loud.size == 0:
        return a
    s = max(0, loud[0] * win - int(pad * SR))
    e = min(len(a), (loud[-1] + 1) * win + int(pad * SR))
    return a[s:e]


def silence(sec):
    return np.zeros(int(SR * sec), dtype=np.float32)


def ffmpeg(*args):
    r = subprocess.run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", *args])
    if r.returncode:
        sys.exit("ffmpeg failed: " + " ".join(args))


def pitch_shift(wav_path, factor):
    if abs(factor - 1.0) < 1e-3:
        return
    tmp = wav_path.with_suffix(".p.wav")
    ffmpeg("-i", str(wav_path), "-af",
           f"asetrate={SR*factor:.0f},aresample={SR},atempo={1/factor:.5f}", str(tmp))
    tmp.replace(wav_path)


# ---------------------------------------------------------------- TTS backends
class ChatterboxTTS:
    def __init__(self, allow_cpu=False):
        import torch
        from chatterbox.tts import ChatterboxTTS as CB
        self.torch = torch
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        if dev == "cpu" and not allow_cpu:
            sys.exit("No CUDA GPU visible to this session (common over SSH on Windows, or with a CPU-only torch).\n"
                     "Check: python -c \"import torch; print(torch.cuda.is_available())\"\n"
                     "Re-run with --allow-cpu to use the CPU anyway (about 5x slower).")
        print(f"Loading Chatterbox on {dev} ...", flush=True)
        self.model = CB.from_pretrained(device=dev)

    def say(self, text, voice, style, seed):
        exg, cfg = STYLES[style]
        self.torch.manual_seed(seed)
        wav = self.model.generate(text, audio_prompt_path=voice, exaggeration=exg, cfg_weight=cfg)
        return wav.squeeze(0).detach().cpu().numpy().astype(np.float32)


class DummyTTS:  # for testing the pipeline: a soft tone, ~2.6 words per second
    def say(self, text, voice, style, seed):
        dur = max(0.4, len(text.split()) / 2.6)
        t = np.arange(int(SR * dur)) / SR
        f = 180 + (seed % 7) * 20
        return (0.1 * np.sin(2 * np.pi * f * t)).astype(np.float32)


# ---------------------------------------------------------------- main steps
def voice_lines(events, voices, pitch, tts, segdir):
    segs = []
    lines = [e for e in events if e[0] == "line"]
    t0 = time.time()
    for i, (_, spk, style, text) in enumerate(lines):
        if spk not in voices:
            sys.exit(f"No '# voice {spk}: file.wav' line in the script header.")
        vfile, pf = voices[spk], pitch.get(spk, 1.0)
        key = hashlib.sha1(f"{spk}|{style}|{text}|{vfile}|{pf}|{type(tts).__name__}".encode()).hexdigest()[:10]
        out = segdir / f"{i:04d}_{key}.wav"
        if not out.exists():
            parts = []
            for c in chunk_text(text):
                seed = int(hashlib.sha1(c.encode()).hexdigest()[:8], 16)
                parts += [trim(tts.say(c, vfile, style, seed)), silence(GAP_CHUNK)]
            sf.write(out, np.concatenate(parts[:-1]), SR)
            pitch_shift(out, pf)
            done = i + 1
            el = time.time() - t0
            print(f"  [{done}/{len(lines)}] {spk}: {text[:60]}...  ({el/60:.1f} min elapsed)", flush=True)
        segs.append(out)
    return segs


def assemble(events, segs):
    audio, slides, t, li = [], [], 0.0, 0
    for k, e in enumerate(events):
        if e[0] == "slide":
            if audio:
                audio.append(silence(GAP_SLIDE)); t += GAP_SLIDE
            slides.append((t, e[1], e[2]))
            if k + 1 < len(events) and events[k + 1][0] == "slide":
                audio.append(silence(TITLE_HOLD)); t += TITLE_HOLD
        else:
            a, _ = sf.read(segs[li], dtype="float32"); li += 1
            audio += [a, silence(GAP_LINE)]
            t += len(a) / SR + GAP_LINE
    return np.concatenate(audio), slides, t


def render_slides(pdf, numbers, outdir):
    try:
        import pymupdf as fitz
    except ImportError:
        import fitz
    doc = fitz.open(pdf)
    paths = {}
    for n in sorted(set(numbers)):
        if n < 1 or n > len(doc):
            sys.exit(f"Slide {n} is not in the PDF ({len(doc)} pages).")
        p = outdir / f"slide_{n:03d}.png"
        if not p.exists():
            page = doc[n - 1]
            zoom = 1920 / page.rect.width
            page.get_pixmap(matrix=fitz.Matrix(zoom, zoom)).save(str(p))
        paths[n] = p
    return paths


def build_video(slides, total, slide_png, wav, mp4, workdir):
    lst = workdir / "slides_concat.txt"
    with open(lst, "w", encoding="utf-8") as f:
        for k, (t, n, _) in enumerate(slides):
            end = slides[k + 1][0] if k + 1 < len(slides) else total
            f.write(f"file '{slide_png[n].resolve().as_posix()}'\nduration {max(end - t, 0.05):.3f}\n")
        f.write(f"file '{slide_png[slides[-1][1]].resolve().as_posix()}'\n")
    ffmpeg("-f", "concat", "-safe", "0", "-i", str(lst), "-i", str(wav),
           "-vf", "scale=1920:1080:force_original_aspect_ratio=decrease,"
                  "pad=1920:1080:(ow-iw)/2:(oh-ih)/2:color=white,fps=24,format=yuv420p",
           "-c:v", "libx264", "-preset", "veryfast", "-tune", "stillimage", "-crf", "20",
           "-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags", "+faststart", str(mp4))


def chapters(slides):
    out = []
    for t, _, title in slides:
        if not title:
            continue
        if out and t - out[-1][0] < 10:      # YouTube needs >= 10 s per chapter
            continue
        out.append((0.0 if not out else t, title))
    return out


def fmt(t):
    t = int(t)
    return f"{t//3600}:{t%3600//60:02d}:{t%60:02d}" if t >= 3600 else f"{t//60:02d}:{t%60:02d}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("script")
    ap.add_argument("--pdf", required=True)
    ap.add_argument("--out", help="output folder (default: next to the script, named after it)")
    ap.add_argument("--tts", choices=["chatterbox", "dummy"], default="chatterbox")
    ap.add_argument("--only-audio", action="store_true")
    ap.add_argument("--allow-cpu", action="store_true", help="run Chatterbox on the CPU if no GPU is visible")
    a = ap.parse_args()

    script = Path(a.script)
    meta, voices, pitch, credits, events = parse_script(script)
    name = re.sub(r'[\\/:*?"<>|]', "", meta.get("title", script.stem)).strip()
    out = Path(a.out) if a.out else script.parent / script.stem
    segdir = out / "segs"; segdir.mkdir(parents=True, exist_ok=True)
    for spk, v in voices.items():
        vp = Path(v)
        if not vp.is_absolute() and not vp.exists():
            vp = script.parent / v
        if a.tts == "chatterbox" and not vp.exists():
            sys.exit(f"Voice file for {spk} not found: {vp}")
        voices[spk] = str(vp)
    if not a.only_audio and not Path(a.pdf).exists():
        sys.exit(f"Slides PDF not found: {a.pdf}")
    if not shutil.which("ffmpeg"):
        sys.exit("ffmpeg not found on PATH (conda install -c conda-forge ffmpeg).")

    n_lines = sum(e[0] == "line" for e in events)
    print(f"'{name}': {n_lines} lines, {sum(e[0]=='slide' for e in events)} slide cues -> {out}")
    tts = ChatterboxTTS(a.allow_cpu) if a.tts == "chatterbox" else DummyTTS()
    segs = voice_lines(events, voices, pitch, tts, segdir)

    print("Assembling audio ...", flush=True)
    audio, slides, total = assemble(events, segs)
    raw = out / "episode_raw.wav"; sf.write(raw, audio, SR)
    wav = out / "episode.wav"
    ffmpeg("-i", str(raw), "-af", "loudnorm=I=-16:TP=-1.5:LRA=11", "-ar", "48000", str(wav))
    raw.unlink()
    ffmpeg("-i", str(wav), "-c:a", "libmp3lame", "-b:a", "128k", str(out / f"{name}.mp3"))
    print(f"  {out / (name + '.mp3')}  ({fmt(total)})")

    ch = chapters(slides)
    desc = [meta.get("title", name), meta.get("course", ""), "",
            f"An episode of {meta.get('series', 'the podcast')}: a conversational walkthrough of the lecture slides.",
            "The narration uses AI-generated voices.", "", "Chapters"]
    desc += [f"{fmt(t)} {title}" for t, title in ch]
    if credits:
        desc += ["", "Credits"] + credits
    (out / f"{name} - YouTube description.txt").write_text("\n".join(desc) + "\n", encoding="utf-8")

    if a.only_audio:
        return
    print("Rendering slides and video ...", flush=True)
    sdir = out / "slides"; sdir.mkdir(exist_ok=True)
    png = render_slides(a.pdf, [n for _, n, _ in slides], sdir)
    build_video(slides, total, png, wav, out / f"{name}.mp4", out)
    print(f"  {out / (name + '.mp4')}\nDone.")


if __name__ == "__main__":
    main()
