# Chatterbox expressiveness test
#   python chatterbox_style_test.py                 # default voice
#   python chatterbox_style_test.py my_voice.wav    # clone style from a 10-20 s reference clip
import sys, time, torch, torchaudio as ta
from chatterbox.tts import ChatterboxTTS

device = "cuda" if torch.cuda.is_available() else "cpu"
ref = sys.argv[1] if len(sys.argv) > 1 else None
model = ChatterboxTTS.from_pretrained(device=device)

text = ("Wait, so a single neuron can never learn ex-or? Not ever? "
        "Never! And honestly, that one little failure held back the whole field for years.")

variants = [("neutral", 0.5, 0.5), ("expressive", 1.0, 0.3), ("dramatic", 1.3, 0.25)]
tag = "ref" if ref else "default"
for name, exg, cfg in variants:
    t0 = time.time()
    wav = model.generate(text, audio_prompt_path=ref, exaggeration=exg, cfg_weight=cfg)
    gen = time.time() - t0; audio = wav.shape[-1] / model.sr
    ta.save(f"style_{tag}_{name}.wav", wav, model.sr)
    print(f"{name:10s} exg={exg} cfg={cfg}: {audio:.1f}s audio in {gen:.1f}s -> {gen/audio:.2f}x real time")
