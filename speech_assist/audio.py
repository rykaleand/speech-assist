"""Audio validation and conversion."""
import subprocess
import wave
from pathlib import Path

def wav_info(path: Path) -> tuple[bytes, float]:
    with wave.open(str(path), "rb") as audio:
        if (audio.getnchannels(), audio.getsampwidth(), audio.getframerate(),
                audio.getcomptype()) != (1, 2, 16000, "NONE"):
            raise ValueError("Expected mono PCM WAV, 16-bit, 16000 Hz")
        duration = audio.getnframes() / audio.getframerate()
        pcm = audio.readframes(audio.getnframes())
    if not 0 < duration <= 30 or len(pcm) > 1_000_000:
        raise ValueError("Pilot accepts recordings between 0 and 30 seconds; split longer audio")
    return pcm, duration


def prepare_audio(source: Path, target: Path) -> tuple[bytes, float]:
    if not source.is_file():
        raise ValueError("Audio file does not exist")
    try:
        wav_info(source)
    except (ValueError, wave.Error, EOFError):
        try:
            subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", str(source),
                            "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le",
                            "-n", str(target)], check=True, capture_output=True)
        except FileNotFoundError:
            raise ValueError("Install FFmpeg or supply a mono 16-bit 16000 Hz WAV") from None
        except subprocess.CalledProcessError:
            raise ValueError("FFmpeg could not decode the audio") from None
    else:
        target.write_bytes(source.read_bytes())
    return wav_info(target)
