"""Driver do treinamento LoRA via MLX-LM.

Esta máquina (M2 8GB) NÃO vai rodar o treino — o objetivo do script é montar e
imprimir/executar o comando equivalente. Em um host com Apple Silicon (16GB+)
ou após `pip install .[mlx]` + uma GPU compatível, basta passar `--run` para
disparar o `mlx_lm.lora` via subprocess.

Por que não chamar a API Python do mlx-lm direto?
  - A CLI já cobre 100% dos casos de uso e tem retomada de checkpoint.
  - Isso mantém o script *portável*: se o usuário rodar em outro framework
    (Unsloth, TRL), basta trocar o builder de comando — o resto da pipeline
    (dados, eval) continua igual.
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

try:
    import yaml  # type: ignore
except Exception:  # noqa: BLE001
    yaml = None  # carregaremos manualmente abaixo se faltar PyYAML


def _load_config(path: Path) -> dict:
    text = path.read_text(encoding="utf-8")
    if yaml is not None:
        return yaml.safe_load(text)
    # Fallback minimalista (não suporta YAML complexo): exigir PyYAML em prod.
    raise SystemExit("PyYAML não instalado. Rode `uv sync --extra dev` ou `pip install pyyaml`.")


def build_command(cfg: dict) -> list[str]:
    base_model = os.environ.get("FT_BASE_MODEL", cfg["base_model"])
    data_dir = os.environ.get("FT_DATA_DIR", cfg["data_dir"])
    adapter_dir = os.environ.get("FT_ADAPTER_DIR", cfg["adapter_dir"])
    tr = cfg["training"]
    lora = cfg["lora"]
    optim = cfg["optim"]
    return [
        sys.executable,
        "-m",
        "mlx_lm",
        "lora",
        "--model",
        base_model,
        "--train",
        "--data",
        data_dir,
        "--adapter-path",
        adapter_dir,
        "--iters",
        str(tr["iters"]),
        "--batch-size",
        str(tr["batch_size"]),
        "--learning-rate",
        str(optim["learning_rate"]),
        "--num-layers",
        str(lora["layers"]),
        "--max-seq-length",
        str(tr["max_seq_length"]),
        "--steps-per-report",
        str(tr["steps_per_report"]),
        "--steps-per-eval",
        str(tr["steps_per_eval"]),
        "--val-batches",
        str(tr["val_batches"]),
        "--save-every",
        str(tr["save_every"]),
        "--seed",
        str(tr["seed"]),
        "--grad-checkpoint",
    ]


def main() -> int:
    p = argparse.ArgumentParser(description="Roda (ou apenas imprime) o LoRA fine-tuning via mlx-lm.")
    p.add_argument(
        "--config",
        default="finetuning/lora_config.yaml",
        help="Caminho do YAML de hiperparâmetros.",
    )
    p.add_argument(
        "--run",
        action="store_true",
        help="Executa de fato. Default é dry-run (apenas imprime o comando).",
    )
    args = p.parse_args()

    cfg = _load_config(Path(args.config))
    cmd = build_command(cfg)

    print("Comando equivalente:")
    print("  " + " \\\n    ".join(cmd))

    if not args.run:
        print("\n[dry-run] sem execução. Use --run em um host com Apple Silicon + mlx-lm instalado.")
        return 0

    if shutil.which("python") is None:  # pragma: no cover
        print("python não encontrado no PATH.")
        return 1
    print("\nExecutando...")
    proc = subprocess.run(cmd, check=False)
    return proc.returncode


if __name__ == "__main__":
    sys.exit(main())
