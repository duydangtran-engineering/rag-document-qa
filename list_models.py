"""Print the Gemini models your API key can actually use.

Google retires model names regularly. When ask.py fails with a 404, run this,
pick a name from the list, and put it in .env as GEMINI_MODEL.

    python list_models.py
"""

from rich.console import Console
from rich.table import Table

from src import config, generator

console = Console()


def main() -> None:
    client = generator.get_client()

    table = Table(title="Model khả dụng với API key của bạn")
    table.add_column("Tên dùng trong .env", style="cyan")
    table.add_column("Mô tả")

    found = 0
    for model in client.models.list():
        actions = getattr(model, "supported_actions", None) or []
        # Keep only models that can generate text; skip embedding-only models.
        if actions and "generateContent" not in actions:
            continue

        name = (model.name or "").removeprefix("models/")
        if not name:
            continue

        table.add_row(name, (model.display_name or "")[:60])
        found += 1

    console.print(table)
    console.print(f"\nĐang cấu hình dùng: [yellow]{config.GEMINI_MODEL}[/yellow]")
    if found == 0:
        console.print("[red]Không liệt kê được model nào — kiểm tra lại GEMINI_API_KEY.[/red]")
    else:
        console.print("Chọn một tên ở cột trái, dán vào [cyan]GEMINI_MODEL[/cyan] trong file .env.")


if __name__ == "__main__":
    main()