# 🌍 NLLB SRT Translator
Offline subtitle translator powered by Meta's **NLLB-200** model. Direct any-to-any translation, GPU/CPU/MPS accelerated, zero cloud, zero API costs.

## 📦 Installation
Follow these steps carefully. Commands are split by operating system for clarity.

### 1️⃣ Clone & Enter Directory (All OS)
```bash
git clone https://github.com/YOUR-USERNAME/nllb-srt-translator.git
cd nllb-srt-translator
```

### 2️⃣ Create & Activate Virtual Environment
| OS / Terminal | Command |
|---------------|---------|
| **Linux / macOS** (bash/zsh) | `python -m venv .venv && source .venv/bin/activate` |
| **Windows (Command Prompt)** | `python -m venv .venv && .venv\Scripts\activate` |
| **Windows (PowerShell)** | `python -m venv .venv && .venv\Scripts\Activate.ps1` |

✅ *After activation, your prompt should start with `(.venv)`.*  
⚠️ *If PowerShell blocks execution, run: `Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned` once.*

### 3️⃣ Install Base Dependencies (All OS)
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 4️⃣ Install PyTorch (Choose EXACTLY ONE)
| Hardware / OS | Command |
|---------------|---------|
| **NVIDIA GPU** (Linux / Windows) | `pip install torch --index-url https://download.pytorch.org/whl/cu124` |
| **Apple Silicon** (macOS M1/M2/M3/M4) | `pip install torch` |
| **CPU Only** (Any OS) | `pip install torch --index-url https://download.pytorch.org/whl/cpu` |

### 5️⃣ Verify Installation
```bash
python -c "import pysrt, transformers, rich, torch; print('✅ All dependencies OK | CUDA:', torch.cuda.is_available())"
```
*(macOS users will see `CUDA: False`. This is normal: the script auto-detects Apple MPS instead.)*

---

## 🚀 Usage

### 🔍 Validate (Recommended)
Fixes broken timestamps, normalizes formatting, and removes empty lines.
```bash
python validate_srt.py input.srt
# Output: input_valid.srt
```

### 🌐 Translate
```bash
python translate_srt.py input_valid.srt
# Output: input_valid_it.srt (Default: English → Italian)
```

### 🔧 Advanced Options
```bash
python translate_srt.py --help

# Examples:
python translate_srt.py film.srt -s fra_Latn -t ita_Latn -d cuda -b 64
python translate_srt.py anime.srt -t jpn_Jpan -o anime_ita.srt --device cpu
```

| Flag | Description | Default |
|------|-------------|---------|
| `-s, --src` | Source language (NLLB code) | `eng_Latn` |
| `-t, --tgt` | Target language (NLLB code) | `ita_Latn` |
| `-d, --device` | `auto`, `cuda`, `mps`, or `cpu` | `auto` |
| `-b, --batch` | Batch size | `32` |
| `-o, --output` | Custom output filename | `<input>_it.srt` |

## 🌐 Language Codes
`eng_Latn` (English) | `ita_Latn` (Italian) | `fra_Latn` (French) | `deu_Latn` (German) | `spa_Latn` (Spanish) | `jpn_Jpan` (Japanese) | `kor_Hang` (Korean) | `zho_Hans` (Chinese) | `rus_Cyrl` (Russian)  
🔍 Full list: [Hugging Face NLLB](https://huggingface.co/facebook/nllb-200-distilled-600M)

## ⚠️ Notes
- **CLI Language**: English by default for maximum cross-platform compatibility and standard open-source practice. Localization PRs are welcome.
- **Windows**: Fully supported. No WSL required. Use CMD or PowerShell.
- **macOS**: Apple Silicon (MPS) is auto-detected. Intel Macs fall back to CPU.
- **First Run**: The NLLB model (~1.3 GB) downloads automatically to your OS cache. Subsequent runs are fully offline.

## ⚖️ License & Attribution
- **Source Code**: [MIT License](LICENSE) © 2026 [Your Name]
- **NLLB Model**: CC-BY-NC 4.0 (Meta Platforms). Non-commercial use only.
- **Developed with assistance from**: Qwen3.6 (Alibaba Cloud) for architectural optimization, pipeline debugging, and cross-platform standardization.

## 🐛 Troubleshooting
- `CUDA not available`: Verify drivers (`nvidia-smi`) or use `-d cpu`.
- `Out of memory`: Reduce batch size (`-b 16` or `8`).
- `Target language not recognized`: Use the `lang_Script` format (e.g., `ita_Latn`).
- `PowerShell execution policy error`: Run `Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned` in PowerShell once.

## 🧹 Cleanup / Uninstall
To remove local artifacts without deleting your translated files:
```bash
python cleanup.py
