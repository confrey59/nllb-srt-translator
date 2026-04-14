#!/usr/bin/env python3
"""
SRT Validator & Cleaner
- Cross-platform (Linux/macOS/Windows)
- Zero hardcoded paths
- Exit 0 = valid/fixed, Exit 1 = blocking errors
"""
import os
import sys
import argparse
import pysrt
from rich.console import Console
from rich.table import Table

console = Console()

def validate_and_clean(input_path: str, output_path: str, strict: bool = False) -> bool:
    try:
        subs = pysrt.open(input_path)
    except Exception as e:
        console.print(f"[red]❌ Failed to parse file: {e}[/red]")
        return False

    if not subs:
        console.print("[red]❌ Empty or invalid SRT file.[/red]")
        return False

    errors = []
    warnings = []
    fixed = 0

    for i, sub in enumerate(subs, 1):
        if sub.index <= 0:
            errors.append(f"Line {i}: Invalid index")
        if sub.start >= sub.end:
            errors.append(f"Line {i}: Invalid timestamps (start >= end)")

        original = sub.text
        cleaned = original.replace("\\N", " ").replace("\\n", " ")
        cleaned = " ".join(cleaned.split())

        if not cleaned:
            msg = f"Line {i}: Empty text"
            if strict:
                errors.append(msg)
            else:
                warnings.append(msg)

        sub.text = cleaned
        if original != sub.text:
            fixed += 1

    table = Table(title="SRT Validation Report")
    table.add_column("Type", style="bold")
    table.add_column("Details")
    table.add_column("Count")

    if errors:
        table.add_row("❌ Errors", "\n".join(errors[:5]), str(len(errors)))
    if warnings:
        table.add_row("⚠️ Warnings", "\n".join(warnings[:5]), str(len(warnings)))
    table.add_row("🔧 Fixed", "Whitespace normalized, \\N/\\n converted", str(fixed))
    console.print(table)

    if errors:
        console.print("[red]❌ Validation failed. Fix issues before translating.[/red]")
        return False

    if fixed > 0 or warnings:
        subs.save(output_path, encoding="utf-8")
        console.print(f"[yellow]📁 Cleaned file saved: {output_path}[/yellow]")
    else:
        console.print("[green]✅ File already valid. No fixes needed.[/green]")

    return True

def main():
    parser = argparse.ArgumentParser(description="SRT structure validator and formatter")
    parser.add_argument("input", help="Input .srt file")
    parser.add_argument("-o", "--output", help="Output cleaned .srt (default: <input>_valid.srt)")
    parser.add_argument("--strict", action="store_true", help="Treat warnings as blocking errors")
    args = parser.parse_args()

    if not os.path.exists(args.input):
        console.print(f"[red]❌ File not found: {args.input}[/red]")
        sys.exit(1)

    if not args.output:
        args.output = os.path.splitext(args.input)[0] + "_valid.srt"

    success = validate_and_clean(args.input, args.output, args.strict)
    sys.exit(0 if success else 1)

if __name__ == "__main__":
    main()
