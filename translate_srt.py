#!/usr/bin/env python3
"""
Offline SRT Translator using NLLB-200-distilled-600M
- Cross-platform (Linux/macOS/Windows)
- Zero hardcoded paths, HF cache managed automatically
- Automatic target language detection with persistent config
"""
import os
import sys
import argparse
import json
import locale
import torch
import pysrt
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from rich.console import Console
from rich.progress import Progress, TextColumn, BarColumn, TaskProgressColumn

console = Console()
DEFAULT_MODEL = "facebook/nllb-200-distilled-600M"
CONFIG_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "nllb_config.json")

# Map OS locale prefixes to NLLB language codes
LOCALE_MAP = {
    'it': 'ita_Latn', 'fr': 'fra_Latn', 'de': 'deu_Latn', 'es': 'spa_Latn',
    'pt': 'por_Latn', 'ru': 'rus_Cyrl', 'zh': 'zho_Hans', 'ja': 'jpn_Jpan',
    'ko': 'kor_Hang', 'ar': 'ara_Arab', 'nl': 'nld_Latn', 'pl': 'pol_Latn',
    'uk': 'ukr_Cyrl', 'cs': 'ces_Latn', 'ro': 'ron_Latn', 'sv': 'swe_Latn',
    'el': 'ell_Grek', 'tr': 'tur_Latn', 'hi': 'hin_Deva', 'id': 'ind_Latn',
    'th': 'tha_Thai', 'vi': 'vie_Latn'
}

def get_target_language(cli_target: str) -> str:
    """Priority: CLI flag > config file > auto-detect system language (saved)"""
    if cli_target:
        return cli_target

    if os.path.exists(CONFIG_FILE):
        try:
            with open(CONFIG_FILE, 'r', encoding='utf-8') as f:
                cfg = json.load(f)
                if cfg.get('target_language'):
                    return cfg['target_language']
        except Exception:
            pass

    # Auto-detect system language
    lang_prefix = ''
    try:
        loc = locale.getlocale(locale.LC_CTYPE)
        if loc and loc[0]:
            lang_prefix = loc[0].split('_')[0].lower()
    except Exception:
        pass
    
    if not lang_prefix:
        env_lang = os.environ.get('LANG', os.environ.get('LANGUAGE', ''))
        lang_prefix = env_lang.split('_')[0].lower() if '_' in env_lang else env_lang[:2].lower()

    detected = LOCALE_MAP.get(lang_prefix, 'eng_Latn')
    
    # Save to config for future runs
    try:
        with open(CONFIG_FILE, 'w', encoding='utf-8') as f:
            json.dump({'target_language': detected, 'version': 1}, f, indent=2)
        console.print(f"[dim]ℹ️ Target language auto-detected as {detected}. Saved to nllb_config.json[/dim]")
    except Exception:
        console.print(f"[dim]ℹ️ Target language auto-detected as {detected} (config save failed, will detect again next run)[/dim]")
        
    return detected

def main():
    parser = argparse.ArgumentParser(
        description="Offline SRT translator powered by Meta's NLLB-200. Batch-translates subtitles while preserving timestamps and formatting.",
        epilog="""\
Examples:
  %(prog)s film.srt                     # Auto-detects target, saves to nllb_config.json
  %(prog)s film_valid.srt -t jpn_Jpan   # Override target for this run only
  %(prog)s input.srt -d cpu -b 16       # Force CPU, smaller batch
  %(prog)s --help                       # Show this help message
        """,
        formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("input", help="Input .srt file (recommended: pre-validated)")
    parser.add_argument("-o", "--output", help="Output .srt file (default: <input>_<tgt_lang>.srt)")
    parser.add_argument("-s", "--src", default="eng_Latn", help="Source language code (default: eng_Latn)")
    parser.add_argument("-t", "--tgt", default=None, help="Target language code. Auto-detects & saves to nllb_config.json on first run")
    parser.add_argument("-b", "--batch", type=int, default=32, help="Batch size (default: 32)")
    parser.add_argument("-d", "--device", default="auto", choices=["auto", "cuda", "mps", "cpu"], 
                        help="Inference device: auto (detects best), cuda, mps (Apple Silicon), cpu")
    parser.add_argument("-m", "--model", default=DEFAULT_MODEL, help="Hugging Face model ID or local path")
    
    args = parser.parse_args()

    if not os.path.exists(args.input):
        console.print(f"[red]❌ File not found: {args.input}[/red]")
        sys.exit(1)

    # Resolve target language
    tgt_lang = get_target_language(args.tgt)
    
    # Set output default based on resolved language
    if not args.output:
        args.output = os.path.splitext(args.input)[0] + f"_{tgt_lang[:3]}.srt"

    # Smart device detection
    if args.device == "auto":
        if torch.cuda.is_available():
            active_device = "cuda"
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            active_device = "mps"
        else:
            active_device = "cpu"
    else:
        active_device = args.device

    dtype = torch.float16 if active_device in ("cuda", "mps") else torch.float32
    console.print(f"[cyan]⏳ Loading model...[/cyan]")
    console.print(f"[dim]Model: {args.model} | Device: {active_device.upper()} | Precision: {dtype} | Batch: {args.batch}[/dim]")

    try:
        tokenizer = AutoTokenizer.from_pretrained(args.model)
        model = AutoModelForSeq2SeqLM.from_pretrained(args.model, dtype=dtype).to(active_device).eval()
        forced_bos_token_id = tokenizer.convert_tokens_to_ids(tgt_lang)

        if not forced_bos_token_id:
            console.print(f"[red]❌ Target language code '{tgt_lang}' not recognized by model.[/red]")
            sys.exit(1)
        console.print("[green]✅ Model ready.[/green]")
    except Exception as e:
        console.print(f"[red]❌ Failed to load model: {e}[/red]")
        sys.exit(1)

    try:
        subs = pysrt.open(args.input)
    except Exception as e:
        console.print(f"[red]❌ Failed to parse SRT: {e}[/red]")
        sys.exit(1)

    if not subs:
        console.print("[red]❌ Empty or invalid SRT file.[/red]")
        sys.exit(1)

    total = len(subs)
    console.print(f"[dim]📄 Translating {total} subtitles → {args.output}[/dim]")

    with Progress(
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        console=console,
        transient=True
    ) as progress:
        task = progress.add_task(f"[cyan]Translating ({active_device.upper()})...", total=total)

        for i in range(0, total, args.batch):
            chunk = subs[i:i+args.batch]
            texts = [s.text for s in chunk]

            try:
                inputs = tokenizer(texts, return_tensors="pt", padding=True, truncation=True, max_length=512).to(active_device)
                with torch.no_grad():
                    outputs = model.generate(
                        **inputs,
                        forced_bos_token_id=forced_bos_token_id,
                        max_new_tokens=256,
                        num_beams=4,
                        early_stopping=True
                    )
                translations = tokenizer.batch_decode(outputs, skip_special_tokens=True)
                for s, t in zip(chunk, translations):
                    s.text = t.strip()
            except Exception as e:
                console.print(f"\n[red]⚠️ Batch {i//args.batch + 1} failed: {e}[/red]")
                pass

            progress.update(task, advance=len(chunk))

    try:
        subs.save(args.output, encoding="utf-8")
        console.print(f"\n[green]✅ Translation saved: {args.output}[/green]")
    except Exception as e:
        console.print(f"\n[red]❌ Failed to save output: {e}[/red]")
        sys.exit(1)

if __name__ == "__main__":
    main()
