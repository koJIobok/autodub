import pandas as pd
from typing import List, Tuple
import concurrent.futures

from core._3_2_split_meaning import split_sentence
from core.prompts import get_align_prompt
from rich.panel import Panel
from rich.console import Console
from rich.table import Table
from core.utils import *
from core.utils.models import *
console = Console()

# ! You can modify your own weights here
# Chinese and Japanese 2.5 characters, Korean 2 characters, Thai 1.5 characters, full-width symbols 2 characters, other English-based and half-width symbols 1 character
def calc_len(text: str) -> float:
    text = str(text) # force convert
    def char_weight(char):
        code = ord(char)
        if 0x4E00 <= code <= 0x9FFF or 0x3040 <= code <= 0x30FF:  # Chinese and Japanese
            return 1.75
        elif 0xAC00 <= code <= 0xD7A3 or 0x1100 <= code <= 0x11FF:  # Korean
            return 1.5
        elif 0x0E00 <= code <= 0x0E7F:  # Thai
            return 1
        elif 0xFF01 <= code <= 0xFF5E:  # full-width symbols
            return 1.75
        else:  # other characters (e.g. English and half-width symbols)
            return 1

    return sum(char_weight(char) for char in text)

def align_subs(src_sub: str, tr_sub: str, src_part: str) -> Tuple[List[str], List[str], str]:
    align_prompt = get_align_prompt(src_sub, tr_sub, src_part)
    
    def valid_align(response_data):
        if 'align' not in response_data:
            return {"status": "error", "message": "Missing required key: `align`"}
        if len(response_data['align']) < 2:
            return {"status": "error", "message": "Align does not contain more than 1 part as expected!"}
        return {"status": "success", "message": "Align completed"}
    parsed = ask_gpt(align_prompt, resp_type='json', valid_def=valid_align, log_title='align_subs')
    align_data = parsed['align']
    src_parts = src_part.split('\n')
    tr_parts = [item[f'target_part_{i+1}'].strip() for i, item in enumerate(align_data)]
    
    whisper_language = load_key("whisper.language")
    language = load_key("whisper.detected_language") if whisper_language == 'auto' else whisper_language
    joiner = get_joiner(language)
    tr_remerged = joiner.join(tr_parts)
    
    table = Table(title="🔗 Aligned parts")
    table.add_column("Language", style="cyan")
    table.add_column("Parts", style="magenta")
    table.add_row("SRC_LANG", "\n".join(src_parts))
    table.add_row("TARGET_LANG", "\n".join(tr_parts))
    console.print(table)
    
    return src_parts, tr_parts, tr_remerged

def split_align_subs(src_lines: List[str], tr_lines: List[str], speakers: List[str]):
    subtitle_set = load_key("subtitle")
    MAX_SUB_LENGTH = subtitle_set["max_length"]
    TARGET_SUB_MULTIPLIER = subtitle_set["target_multiplier"]
    remerged_tr_lines = tr_lines.copy()
    
    to_split = []
    for i, (src, tr) in enumerate(zip(src_lines, tr_lines)):
        src, tr = str(src), str(tr)
        if len(src) > MAX_SUB_LENGTH or calc_len(tr) * TARGET_SUB_MULTIPLIER > MAX_SUB_LENGTH:
            to_split.append(i)
            table = Table(title=f"📏 Line {i} needs to be split")
            table.add_column("Type", style="cyan")
            table.add_column("Content", style="magenta")
            table.add_row("Source Line", src)
            table.add_row("Target Line", tr)
            console.print(table)
    
    @except_handler("Error in split_align_subs")
    def process(i):
        split_src = split_sentence(src_lines[i], num_parts=2).strip()
        src_parts, tr_parts, tr_remerged = align_subs(src_lines[i], tr_lines[i], split_src)
        src_lines[i] = src_parts
        tr_lines[i] = tr_parts
        # Every piece of a split line keeps the speaker of the line it came from.
        speakers[i] = [speakers[i]] * len(src_parts)
        remerged_tr_lines[i] = tr_remerged
    
    with concurrent.futures.ThreadPoolExecutor(max_workers=load_key("max_workers")) as executor:
        executor.map(process, to_split)
    
    def flatten(values):
        return [item for value in values
                for item in (value if isinstance(value, list) else [value])]

    return flatten(src_lines), flatten(tr_lines), remerged_tr_lines, flatten(speakers)

def split_for_sub_main():
    """Split translated lines into on-screen subtitle lines.

    Two artifacts come out of this: the split version used for the subtitle
    files, and a remerged version whose rows still line up with the translation
    (and therefore with the speaker of each line), which is what dubbing uses.
    """
    console.print("[bold green]🚀 Start splitting subtitles...[/bold green]")

    from core.review import load_final_translation

    df = load_final_translation()
    src = df['Source'].tolist()
    trans = df['Translation'].tolist()
    speakers = (
        df['speaker'].astype(str).tolist()
        if 'speaker' in df.columns
        else ['SPEAKER_00'] * len(df)
    )

    subtitle_set = load_key("subtitle")
    MAX_SUB_LENGTH = subtitle_set["max_length"]
    TARGET_SUB_MULTIPLIER = subtitle_set["target_multiplier"]

    split_src, split_trans, remerged, split_speakers = src, trans, trans, speakers
    for attempt in range(3):
        console.print(Panel(f"🔄 Split attempt {attempt + 1}", expand=False))
        split_src, split_trans, remerged, split_speakers = split_align_subs(
            src.copy(), trans, speakers.copy()
        )

        short_enough = all(
            len(str(line)) <= MAX_SUB_LENGTH for line in split_src
        ) and all(
            calc_len(tr) * TARGET_SUB_MULTIPLIER <= MAX_SUB_LENGTH
            for tr in split_trans
        )
        if short_enough:
            break

        # `remerged` describes the rows we just fed in, so keep them aligned.
        src, trans, speakers = split_src, split_trans, split_speakers

    # `remerged` is indexed against the input of the final attempt.
    row_speakers = speakers[:len(remerged)] + ['SPEAKER_00'] * max(0, len(remerged) - len(speakers))
    row_src = list(src[:len(remerged)]) + [None] * max(0, len(remerged) - len(src))

    pd.DataFrame({
        'Source': split_src,
        'Translation': split_trans,
        'speaker': split_speakers,
    }).to_excel(_5_SPLIT_SUB, index=False)

    pd.DataFrame({
        'Source': row_src,
        'Translation': remerged,
        'speaker': row_speakers,
    }).to_excel(_5_REMERGED, index=False)

if __name__ == '__main__':
    split_for_sub_main()
