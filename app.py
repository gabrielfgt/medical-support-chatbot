"""CLI principal do assistente médico.

Subcomandos:
  seed         Popula o SQLite com pacientes/exames/prescrições sintéticos.
  ingest-rag   Constrói o índice Chroma a partir do PubMedQA.
  chat         REPL/oneshot que invoca o grafo LangGraph.
  prepare-ft   Gera os JSONL de fine-tuning.
  show-patient Inspeção rápida de um paciente sem invocar a LLM.
"""
from __future__ import annotations

import json
import os
import sys
from typing import Optional

import typer
from dotenv import load_dotenv
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.table import Table

load_dotenv()  # carrega .env se existir

app = typer.Typer(add_completion=False, help="medical-support-chatbot — assistente médico com LangGraph")
console = Console()


@app.command("seed")
def seed_cmd() -> None:
    """Cria o schema e popula o SQLite com 20 pacientes sintéticos (idempotente)."""
    from db.seed import seed

    s = seed()
    console.print(Panel.fit(json.dumps(s, indent=2), title="seed OK", border_style="green"))


@app.command("ingest-rag")
def ingest_rag_cmd(
    persist_dir: Optional[str] = typer.Option(None, "--persist-dir"),
    collection: Optional[str] = typer.Option(None, "--collection"),
) -> None:
    """Indexa os contextos do PubMedQA no Chroma (precisa do Ollama rodando)."""
    from rag.ingest import ingest

    s = ingest(persist_dir, collection)
    console.print(Panel.fit(json.dumps(s, indent=2), title="ingest OK", border_style="green"))


@app.command("prepare-ft")
def prepare_ft_cmd(out: Optional[str] = typer.Option(None, "--out")) -> None:
    """Gera dataset/processed/{train,valid,test}.jsonl do PubMedQA."""
    from finetuning.prepare_data import main as prep

    summary = prep(out)
    console.print(Panel.fit(json.dumps(summary, indent=2), title="prepare-ft OK", border_style="green"))


@app.command("show-patient")
def show_patient_cmd(patient_id: str = typer.Argument(...)) -> None:
    """Imprime dados, exames pendentes e prescrições de um paciente."""
    from db import queries as q

    patient = q.get_patient(patient_id)
    if not patient:
        console.print(f"[red]Paciente {patient_id} não encontrado.[/red]")
        raise typer.Exit(code=1)

    console.print(Panel.fit(json.dumps(patient, indent=2, default=str, ensure_ascii=False), title=f"Paciente {patient_id}"))

    pending = q.list_pending_exams(patient_id)
    t = Table(title="Exames pendentes")
    t.add_column("id"); t.add_column("tipo"); t.add_column("solicitado"); t.add_column("crítico")
    for e in pending:
        t.add_row(str(e["id"]), e["exam_type"], e["requested_at"], "✓" if e["critical"] else "")
    console.print(t)

    pres = q.list_prescriptions(patient_id)
    t2 = Table(title="Prescrições")
    t2.add_column("drug"); t2.add_column("dose"); t2.add_column("por"); t2.add_column("em")
    for p in pres:
        t2.add_row(p["drug"], p["dose"], p["prescribed_by"], p["prescribed_at"])
    console.print(t2)


@app.command("chat")
def chat_cmd(
    query: str = typer.Argument(..., help="Pergunta clínica em linguagem natural."),
    patient_id: Optional[str] = typer.Option(None, "--patient-id", "-p"),
    json_output: bool = typer.Option(False, "--json", help="Imprime estado final em JSON."),
) -> None:
    """Dispara o grafo do agente para uma pergunta. Requer Ollama rodando."""
    from agent.graph import run_agent

    final = run_agent(query=query, patient_id=patient_id)

    if json_output:
        # Não imprime o draft (já estaria no log de traces)
        compact = {
            k: v
            for k, v in final.items()
            if k in {"run_id", "final_answer", "citations", "safety_flags", "alerts", "refusal_reason"}
        }
        typer.echo(json.dumps(compact, indent=2, ensure_ascii=False, default=str))
        return

    console.print(Panel(Markdown(final.get("final_answer") or ""), title=f"Resposta (run {final.get('run_id')})", border_style="cyan"))

    if final.get("citations"):
        console.print("[bold]Citações:[/bold] " + ", ".join(final["citations"]))
    if final.get("safety_flags"):
        console.print("[yellow]Flags de segurança:[/yellow] " + ", ".join(final["safety_flags"]))
    if final.get("alerts"):
        for a in final["alerts"]:
            console.print(f"[red]ALERTA[/red] [{a['severity']}] {a['message']} (id={a['id']})")
    console.print(f"[dim]Logs em {os.environ.get('LOG_DIR', './logs')}/audit-*.jsonl[/dim]")


if __name__ == "__main__":
    sys.exit(app() or 0)
