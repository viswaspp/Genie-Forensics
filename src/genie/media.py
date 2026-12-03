"""
GENIE-Forensics — Step 1: Multimodal Media Decoder
Resolves media modalities and decodes image, audio (log-STFT), and video frames into normalized tensors.
"""

from pathlib import Path
import warnings
import numpy as np
import torch
from PIL import Image
from scipy.signal import resample_poly, stft
import soundfile as sf
import cv2
from math import gcd

Image.MAX_IMAGE_PIXELS = 25_000_000
IMAGE = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
AUDIO = {".wav", ".flac", ".mp3", ".ogg"}
VIDEO = {".mp4", ".mov", ".avi", ".mkv"}


def modality(path):
    extension = Path(path).suffix.lower()
    if extension in IMAGE:
        return "image"
    if extension in AUDIO:
        return "audio"
    if extension in VIDEO:
        return "video"
    raise ValueError("Unsupported media extension")


def crop(image, size):
    w, h = image.size
    if min(w, h) < size:
        raise ValueError("Media smaller than configured crop")
    x, y = (w - size) // 2, (h - size) // 2
    image = image.crop((x, y, x + size, y + size)).convert("RGB")
    return torch.from_numpy(np.array(image, dtype=np.float32) / 255).permute(2, 0, 1)


def image_units(path, config):
    with warnings.catch_warnings():
        warnings.simplefilter("error", Image.DecompressionBombWarning)
        with Image.open(path) as image:
            tensor = crop(image, config["size"])
            w, h = image.size
    return tensor[None], [{"region": "center_crop", "original_width": w,
                            "original_height": h, "size": config["size"]}]


def audio_units(path, config):
    target = config["sample_rate"]
    with sf.SoundFile(path) as stream:
        rate = stream.samplerate
        if rate <= 0 or rate > 384000 or stream.channels > 8:
            raise ValueError("Unsupported audio sample rate or channel count")
        samples = stream.read(int(rate * config["max_audio_seconds"]), dtype="float32", always_2d=True)
    if len(samples) < 512 or not np.isfinite(samples).all():
        raise ValueError("Audio too short or invalid")
    waveform = samples.mean(axis=1)
    divisor = gcd(rate, target)
    waveform = resample_poly(waveform, target // divisor, rate // divisor)
    _, times, spectrum = stft(waveform, fs=target, nperseg=512, noverlap=384, boundary=None)
    magnitude = np.log1p(np.abs(spectrum)).astype(np.float32)
    size = config["size"]
    units, regions = [], []
    for start in range(0, magnitude.shape[1], size):
        part = magnitude[:, start:start + size]
        valid = part.shape[1]
        part = np.pad(part, ((0, 0), (0, size - valid)))
        tensor = torch.from_numpy(part)[None, None]
        tensor = torch.nn.functional.interpolate(tensor, size=(size, size), mode="bilinear", align_corners=False)
        units.append(tensor[0].repeat(3, 1, 1))
        regions.append({"start_seconds": max(0.0, float(times[start]) - 256 / target),
                        "end_seconds": min(len(waveform) / target, float(times[start + valid - 1]) + 256 / target),
                        "representation": "log_STFT_magnitude", "max_frequency_hz": target / 2})
    return torch.stack(units), regions


def video_units(path, config):
    capture = cv2.VideoCapture(str(path))
    units, regions = [], []
    try:
        count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = capture.get(cv2.CAP_PROP_FPS)
        width = capture.get(cv2.CAP_PROP_FRAME_WIDTH)
        height = capture.get(cv2.CAP_PROP_FRAME_HEIGHT)
        if not capture.isOpened() or count <= 0 or not np.isfinite(fps) or fps <= 0:
            raise ValueError("Cannot reliably sample video")
        if width * height > 25_000_000:
            raise ValueError("Video frame exceeds pixel limit")
        indexes = np.unique(np.linspace(0, count - 1, min(count, config["max_video_frames"]), dtype=int))
        for index in indexes:
            capture.set(cv2.CAP_PROP_POS_FRAMES, int(index))
            ok, frame = capture.read()
            if not ok:
                raise ValueError("Video frame decode failed")
            image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            units.append(crop(image, config["size"]))
            regions.append({"requested_frame_index": int(index), "approximate_seconds": float(index / fps),
                            "region": "center_crop", "size": config["size"]})
    finally:
        capture.release()
    return torch.stack(units), regions


def decode(path, config):
    kind = modality(path)
    return {"image": image_units, "audio": audio_units, "video": video_units}[kind](path, config)
