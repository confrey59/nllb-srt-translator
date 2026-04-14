#!/usr/bin/env python3
"""
Cleanup script for NLLB SRT Translator
Removes local project artifacts safely. Leaves user data and other HF models intact.
"""
import os
import sys
import shutil
import glob

def main():
    print("🧹 NLLB SRT Translator - Local Cleanup")
    print("Removing virtual environment, config, and temporary files...")
    print()

    project_dir = os.path.dirname(os.path.abspath(__file__))
    
    # Safe list of project artifacts to remove
    targets = [
        os.path.join(project_dir, ".venv"),
        os.path.join(project_dir, "nllb_config.json"),
        os.path.join(project_dir, "__pycache__"),
    ]
    targets += glob.glob(os.path.join(project_dir, "*.pyc"))

    removed = 0
    for path in targets:
        if os.path.exists(path):
            try:
                if os.path.isdir(path):
                    shutil.rmtree(path)
                else:
                    os.remove(path)
                print(f"  ✅ Removed: {os.path.basename(path)}")
                removed += 1
            except Exception as e:
                print(f"  ⚠️ Failed to remove {os.path.basename(path)}: {e}")

    if removed == 0:
        print("ℹ️ Nothing to clean. Project is already tidy.")
    else:
        print(f"\n✅ Cleaned {removed} item(s).")

    print("\n📌 To free up ~1.3 GB, manually delete the NLLB model cache:")
    print("   Linux/macOS: rm -rf ~/.cache/huggingface/hub/models--facebook--nllb-200-distilled-600M")
    print("   Windows CMD: rmdir /s /q %USERPROFILE%\\.cache\\huggingface\\hub\\models--facebook--nllb-200-distilled-600M")
    print("   Windows PS:  Remove-Item -Recurse -Force $env:USERPROFILE\\.cache\\huggingface\\hub\\models--facebook--nllb-200-distilled-600M")
    print("\n💡 Tip: To completely remove the tool, simply delete the 'nllb-srt-translator' folder.")

if __name__ == "__main__":
    main()
