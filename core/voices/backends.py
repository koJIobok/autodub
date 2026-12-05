"""Voice backends behind one interface: presets and cloning, local and cloud.

Each backend declares whether it can clone, whether it is usable right now (key
present, package installed, server up), and how to synthesise one line. The
dubbing stage only ever talks to this interface, so adding a backend does not
touch the pipeline.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Callable

from core.utils import load_key, rprint

PRESET = "preset"
CLONE = "clone"


@dataclass
class Backend:
    id: str
    label: str
    modes: tuple  # (PRESET,) | (CLONE,) | (PRESET, CLONE)
    local: bool
    synth: Callable  # (text, save_as, entry) -> None
    check: Callable = lambda: (True, "")
    presets: Callable = lambda: []
    notes: str = ""

    def supports(self, mode: str) -> bool:
        return mode in self.modes

    def available(self) -> tuple:
        try:
            return self.check()
        except Exception as exc:
            return False, str(exc)


# --------------------------------------------------------------------------
# Preset (catalogue voice) backends
# --------------------------------------------------------------------------


def _synth_edge(text: str, save_as: str, entry: dict) -> None:
    import subprocess

    voice = entry.get("preset") or load_key("edge_tts.voice")
    os.makedirs(os.path.dirname(save_as) or ".", exist_ok=True)
    subprocess.run(
        ["edge-tts", "--voice", voice, "--text", text, "--write-media", save_as],
        check=True,
    )


def _edge_presets() -> list:
    """Voices edge-tts offers, filtered to the target language when possible."""
    try:
        import asyncio

        import edge_tts

        voices = asyncio.run(edge_tts.list_voices())
        return [
            {"id": v["ShortName"], "label": f"{v['ShortName']} ({v['Gender']})"}
            for v in voices
        ]
    except Exception:
        return [{"id": load_key("edge_tts.voice"), "label": load_key("edge_tts.voice")}]


def _synth_azure(text: str, save_as: str, entry: dict) -> None:
    from core.tts_backend.azure_tts import azure_tts

    azure_tts(text, save_as)


def _synth_openai(text: str, save_as: str, entry: dict) -> None:
    from core.tts_backend.openai_tts import openai_tts

    openai_tts(text, save_as)


def _synth_fish(text: str, save_as: str, entry: dict) -> None:
    from core.tts_backend.fish_tts import fish_tts

    fish_tts(text, save_as)


def _synth_custom(text: str, save_as: str, entry: dict) -> None:
    from core.tts_backend.custom_tts import custom_tts

    custom_tts(text, save_as)


# --------------------------------------------------------------------------
# Cloning backends — cloud
# --------------------------------------------------------------------------


def _synth_sf_fish(text: str, save_as: str, entry: dict) -> None:
    from core.tts_backend.sf_fishtts import siliconflow_fish_tts

    ref_audio, ref_text = entry.get("ref_audio"), entry.get("ref_text")
    if not ref_audio:
        raise ValueError("Нет референса для клонирования")
    siliconflow_fish_tts(
        text, save_as, mode="dynamic", ref_audio=ref_audio, ref_text=ref_text
    )


def _synth_cosyvoice(text: str, save_as: str, entry: dict) -> None:
    import base64
    from pathlib import Path

    from openai import OpenAI

    ref_audio, ref_text = entry.get("ref_audio"), entry.get("ref_text")
    if not ref_audio:
        raise ValueError("Нет референса для клонирования")

    with open(ref_audio, "rb") as f:
        encoded = base64.b64encode(f.read()).decode("utf-8")

    client = OpenAI(
        api_key=load_key("sf_cosyvoice2.api_key"),
        base_url="https://api.siliconflow.cn/v1",
    )
    path = Path(save_as)
    path.parent.mkdir(parents=True, exist_ok=True)
    with client.audio.speech.with_streaming_response.create(
        model="FunAudioLLM/CosyVoice2-0.5B",
        voice="",
        input=text,
        response_format="wav",
        extra_body={
            "references": [
                {"audio": f"data:audio/wav;base64,{encoded}", "text": ref_text}
            ]
        },
    ) as response:
        response.stream_to_file(path)


_f5_302_urls: dict = {}


def _synth_f5tts_302(text: str, save_as: str, entry: dict) -> None:
    from core.tts_backend._302_f5tts import _f5_tts, upload_file_to_302

    ref_audio = entry.get("ref_audio")
    if not ref_audio:
        raise ValueError("Нет референса для клонирования")

    # One upload per reference, reused for every line of that speaker.
    if ref_audio not in _f5_302_urls:
        _f5_302_urls[ref_audio] = upload_file_to_302(ref_audio)
    if not _f5_302_urls[ref_audio]:
        raise RuntimeError("Не удалось загрузить референс в 302.ai")

    if not _f5_tts(text=text, refer_url=_f5_302_urls[ref_audio], save_path=save_as):
        raise RuntimeError("302.ai F5-TTS вернул ошибку")


# --------------------------------------------------------------------------
# Cloning backends — local
# --------------------------------------------------------------------------

_f5_local_model = None


def _f5_local() -> "object":
    """Load the local F5-TTS model once and keep it on the GPU."""
    global _f5_local_model
    if _f5_local_model is not None:
        return _f5_local_model

    from f5_tts.api import F5TTS

    cfg = load_key("voices").get("f5tts_local", {}) or {}
    kwargs = {"model": cfg.get("model", "F5TTS_v1_Base")}
    if cfg.get("ckpt_file"):
        kwargs["ckpt_file"] = cfg["ckpt_file"]
    if cfg.get("vocab_file"):
        kwargs["vocab_file"] = cfg["vocab_file"]

    rprint(f"[cyan]🧠 Загружается локальная F5-TTS: {kwargs['model']}[/cyan]")
    _f5_local_model = F5TTS(**kwargs)
    return _f5_local_model


def _synth_f5tts_local(text: str, save_as: str, entry: dict) -> None:
    ref_audio, ref_text = entry.get("ref_audio"), entry.get("ref_text")
    if not ref_audio:
        raise ValueError("Нет референса для клонирования")

    os.makedirs(os.path.dirname(save_as) or ".", exist_ok=True)
    _f5_local().infer(
        ref_file=ref_audio,
        ref_text=ref_text or "",
        gen_text=text,
        file_wave=save_as,
        remove_silence=True,
    )


def _check_f5_local() -> tuple:
    try:
        import importlib.util

        if importlib.util.find_spec("f5_tts") is None:
            raise ImportError
    except ImportError:
        return False, "не установлен пакет f5-tts (pip install f5-tts)"
    return True, ""


def _synth_gpt_sovits(text: str, save_as: str, entry: dict) -> None:
    from core.tts_backend.gpt_sovits_tts import gpt_sovits_tts, start_gpt_sovits_server

    ref_audio, ref_text = entry.get("ref_audio"), entry.get("ref_text")
    if not ref_audio:
        raise ValueError("Нет референса для клонирования")

    start_gpt_sovits_server()
    prompt_lang = load_key("whisper.language")
    if prompt_lang == "auto":
        prompt_lang = load_key("whisper.detected_language")
    gpt_sovits_tts(
        text,
        load_key("target_language"),
        save_as,
        ref_audio,
        prompt_lang,
        ref_text,
    )


# --------------------------------------------------------------------------
# Registry of backends
# --------------------------------------------------------------------------


def _needs_key(key: str, label: str) -> Callable:
    def check():
        value = str(load_key(key) or "").strip()
        if not value or value.upper().startswith("YOUR"):
            return False, f"не задан {label}"
        return True, ""

    return check


BACKENDS = {
    b.id: b
    for b in [
        Backend(
            id="edge_tts",
            label="Edge TTS — готовые голоса",
            modes=(PRESET,),
            local=False,
            synth=_synth_edge,
            presets=_edge_presets,
            notes="Бесплатно, без ключа. Много языков, клонирование не поддерживает.",
        ),
        Backend(
            id="azure_tts",
            label="Azure TTS (через 302.ai)",
            modes=(PRESET,),
            local=False,
            synth=_synth_azure,
            check=_needs_key("azure_tts.api_key", "ключ azure_tts.api_key"),
        ),
        Backend(
            id="openai_tts",
            label="OpenAI TTS (через 302.ai)",
            modes=(PRESET,),
            local=False,
            synth=_synth_openai,
            check=_needs_key("openai_tts.api_key", "ключ openai_tts.api_key"),
        ),
        Backend(
            id="fish_tts",
            label="Fish Audio — персонажи",
            modes=(PRESET,),
            local=False,
            synth=_synth_fish,
            check=_needs_key("fish_tts.api_key", "ключ fish_tts.api_key"),
        ),
        Backend(
            id="sf_fish_tts",
            label="SiliconFlow Fish — клонирование",
            modes=(PRESET, CLONE),
            local=False,
            synth=_synth_sf_fish,
            check=_needs_key("sf_fish_tts.api_key", "ключ sf_fish_tts.api_key"),
        ),
        Backend(
            id="sf_cosyvoice2",
            label="CosyVoice2 — клонирование",
            modes=(CLONE,),
            local=False,
            synth=_synth_cosyvoice,
            check=_needs_key("sf_cosyvoice2.api_key", "ключ sf_cosyvoice2.api_key"),
        ),
        Backend(
            id="f5tts_302",
            label="F5-TTS через 302.ai — клонирование",
            modes=(CLONE,),
            local=False,
            synth=_synth_f5tts_302,
            check=_needs_key("f5tts.302_api", "ключ f5tts.302_api"),
        ),
        Backend(
            id="f5tts_local",
            label="F5-TTS локально — клонирование (GPU)",
            modes=(CLONE,),
            local=True,
            synth=_synth_f5tts_local,
            check=_check_f5_local,
            notes="Без оплаты за минуту. Для русского укажите ckpt_file/vocab_file "
            "русской модели в config.yaml → voices.f5tts_local.",
        ),
        Backend(
            id="gpt_sovits",
            label="GPT-SoVITS локально — клонирование (GPU)",
            modes=(CLONE,),
            local=True,
            synth=_synth_gpt_sovits,
            notes="Требует запущенный сервер GPT-SoVITS. Только zh/en.",
        ),
        Backend(
            id="custom_tts",
            label="Свой TTS",
            modes=(PRESET,),
            local=True,
            synth=_synth_custom,
            notes="Реализуйте core/tts_backend/custom_tts.py.",
        ),
    ]
}


def get_backend(backend_id: str) -> Backend:
    if backend_id not in BACKENDS:
        raise ValueError(
            f"Неизвестный бэкенд озвучки: {backend_id}. "
            f"Доступны: {', '.join(sorted(BACKENDS))}"
        )
    return BACKENDS[backend_id]


def cloning_backends() -> list:
    return [b for b in BACKENDS.values() if b.supports(CLONE)]


def preset_backends() -> list:
    return [b for b in BACKENDS.values() if b.supports(PRESET)]
