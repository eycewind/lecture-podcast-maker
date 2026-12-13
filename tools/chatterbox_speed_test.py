# Chatterbox CPU speed test
# Setup (Python 3.10 or 3.11 recommended):
#   python3 -m venv ~/cbx && source ~/cbx/bin/activate
#   pip install chatterbox-tts
# Run:
#   python chatterbox_speed_test.py            # uses all cores
#   python chatterbox_speed_test.py 10         # limit to 10 threads (one socket)
import sys, time, torch, torchaudio as ta
from chatterbox.tts import ChatterboxTTS

if len(sys.argv) > 1:
    torch.set_num_threads(int(sys.argv[1]))
print("threads:", torch.get_num_threads())

device = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", device, torch.cuda.get_device_name(0) if device == "cuda" else "")
t0 = time.time()
model = ChatterboxTTS.from_pretrained(device=device)
print(f"model load: {time.time() - t0:.1f}s (first run also downloads ~2 GB)")

text = ("Okay, so the slide after the logic gates is the learning rule. "
        "If the prediction is correct, the error is zero, and nothing changes. "
        "The perceptron only learns from its mistakes.")

for label, exaggeration in [("calm", 0.4), ("lively", 0.7)]:
    t0 = time.time()
    wav = model.generate(text, exaggeration=exaggeration, cfg_weight=0.5)
    gen = time.time() - t0
    audio = wav.shape[-1] / model.sr
    ta.save(f"test_{label}.wav", wav, model.sr)
    print(f"{label}: {audio:.1f}s of audio in {gen:.1f}s  ->  {gen / audio:.2f}x real time")

print("A 34-min episode would take roughly 34 x that factor, in minutes.")
