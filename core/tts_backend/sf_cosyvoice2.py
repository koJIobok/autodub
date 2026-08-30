from openai import OpenAI
from pathlib import Path
import base64
from core.utils import *

def wav_to_base64(wav_file_path):
    with open(wav_file_path, 'rb') as audio_file:
        audio_content = audio_file.read()
    base64_audio = base64.b64encode(audio_content).decode('utf-8')
    return base64_audio
