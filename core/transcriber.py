from core.config import ASR_MODEL, ASR_DIR,DEVICE
import time
import onnx_asr
import onnxruntime as ort

_asr = None # for lazy loading

def load_model():
    "Load Parakeet on GPU if available, otherwise on CPU."
    gpu = DEVICE != "cpu" and "CUDAExecutionProvider" in ort.get_available_providers()
    if gpu:
        ort.preload_dlls()  # load CUDA libs installed by pip
    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if gpu else ["CPUExecutionProvider"]
    asr = onnx_asr.load_model(ASR_MODEL, path=str(ASR_DIR / "fp32"), providers=providers)  # same model for both
    print(f"ASR model loaded on {'GPU' if gpu else 'CPU'}")
    vad = onnx_asr.load_vad("silero") # a tiny model (Silero VAD) to detect speech segments and remove long silences
    return asr.with_vad(vad) # cuts audio into segments, runs ASR on each segment, and merges the results
 


def transcribe(wav_path):
    """Transcribe a wav file to text using Parakeet ASR with same shape as capttions"""
    global _asr
    if _asr is None:
        _asr = load_model()
    segments = []
    for seg in _asr.recognize(str(wav_path)):
        text = seg.text.strip()
        if text:
            segments.append({"start": round(seg.start, 2), "end": round(seg.end, 2), "text": text})
    return segments


if __name__ == "__main__":

    from core.config import AUDIO_DIR

    wav = AUDIO_DIR / "wjZofJX0v4M.wav"
    start = time.time()
    segments = transcribe(wav)
    print(f"\nTranscribed {len(segments)} segments in {time.time() - start:.2f} seconds:")
    print(segments[:4])