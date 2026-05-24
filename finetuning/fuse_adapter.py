"""Mescla o adapter LoRA no modelo base via `mlx_lm.fuse`.

Saída: pasta `model-fused/` contendo o modelo pronto. Opcionalmente também
exporta para GGUF (se `--gguf` for passado) para reuso via Ollama Modelfile.

Como `train_lora.py`, este script é primariamente um *builder de comando* —
faz dry-run por padrão. Útil rodar no host GPU/MLX após o treino terminar.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys


def build_command(adapter: str, base: str, out: str, gguf: bool) -> list[str]:
    cmd = [
        sys.executable,
        "-m",
        "mlx_lm",
        "fuse",
        "--model",
        base,
        "--adapter-path",
        adapter,
        "--save-path",
        out,
    ]
    if gguf:
        cmd.append("--export-gguf")
    return cmd


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--adapter", default=os.environ.get("FT_ADAPTER_DIR", "./adapters"))
    p.add_argument("--base", default=os.environ.get("FT_BASE_MODEL", "mlx-community/gemma-3n-E2B-it-4bit"))
    p.add_argument("--out", default=os.environ.get("FT_FUSED_DIR", "./model-fused"))
    p.add_argument("--gguf", action="store_true", help="Também exporta GGUF (para usar via Ollama).")
    p.add_argument("--run", action="store_true", help="Executa de fato. Default: dry-run.")
    args = p.parse_args()

    cmd = build_command(args.adapter, args.base, args.out, args.gguf)
    print("Comando equivalente:")
    print("  " + " \\\n    ".join(cmd))

    if not args.run:
        print("\n[dry-run] sem execução. Após gerar GGUF, crie um Modelfile para o Ollama:")
        print(
            "\n  FROM ./model-fused/ggml-model-f16.gguf\n"
            "  TEMPLATE \"{{ if .System }}<start_of_turn>system\\n{{ .System }}<end_of_turn>\\n{{ end }}<start_of_turn>user\\n{{ .Prompt }}<end_of_turn>\\n<start_of_turn>model\\n\"\n"
            "  PARAMETER stop \"<end_of_turn>\""
        )
        print("\n  ollama create gemma4-medical -f Modelfile")
        return 0

    return subprocess.run(cmd, check=False).returncode


if __name__ == "__main__":
    sys.exit(main())
