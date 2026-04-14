#!/usr/bin/env python3
"""
Offline SRT Translator using NLLB-200-distilled-600M
- Cross-platform (Linux/macOS/Windows)
- Zero hardcoded paths, HF cache managed automatically
- Automatic GPU/CPU/MPS fallback
"""
import os
import sys
import argparse
import torch
import pysrt
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from rich.console import Console
from rich.progress import Progress, TextColumn, BarColumn, TaskProgressColumn

console = Console()
DEFAULT_MODEL = "facebook/nllb-200-distilled-600M"

def main():
    parser = argparse.ArgumentParser(
        description="Offline SRT translator powered by Meta's NLLB-200. Batch-translates subtitles while preserving timestamps and formatting.",
        epilog="""\
Examples:
  %(prog)s film.srt                     # Translates to film_it.srt (auto-GPU)
  %(prog)s film_valid.srt -d cpu -b 16  # Force CPU, batch size 16
  %(prog)s input.srt -s fra_Latn -t ita_Latn -o output.srt  # FR -> ITA, custom name
  %(prog)s --help                       # Show this help message
        """,
        formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("input", help="Input .srt file (recommended: pre-validated)")
    parser.add_argument("-o", "--output", help="Output .srt file (default: <input>_it.srt)")
    parser.add_argument("-s", "--src", default="eng_Latn", help="Source language code (default: eng_Latn)")
    parser.add_argument("-t", "--tgt", default="ita_Latn", help="Target language code (default: ita_Latn)")
    parser.add_argument("-b", "--batch", type=int, default=32, help="Batch size (default: 32)")
    parser.add_argument("-d", "--device", default="auto", choices=["auto", "cuda", "mps", "cpu"], 
                        help="Inference device: auto (detects best), cuda, mps (Apple Silicon), cpu")
    parser.add_argument("-m", "--model", default=DEFAULT_MODEL, help="Hugging Face model ID or local path")
    
    args = parser.parse_args()

    if not os.path.exists(args.input):
        console.print(f"[red]❌ File not found: {args.input}[/red]")
        sys.exit(1)

    if not args.output:
        args.output = os.path.splitext(args.input)[0] + "_it.srt"

    # Smart device detection (cross-platform)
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
        forced_bos_token_id = tokenizer.convert_tokens_to_ids(args.tgt)

        if not forced_bos_token_id:
            console.print(f"[red]❌ Target language code '{args.tgt}' not recognized by model.[/red]")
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
