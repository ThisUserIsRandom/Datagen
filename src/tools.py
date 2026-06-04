import csv
import json
from pathlib import Path


def create_directory(path: str) -> str:
    Path(path).mkdir(parents=True, exist_ok=True)
    return f"Created directory: {path}"


def write_csv(filepath: str, data: list[dict]) -> str:
    if not data:
        return "No data to write"
    with open(filepath, 'w', newline='') as f:
        fieldnames = list(data[0].keys())
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(data)
    return f"CSV file written: {filepath} ({len(data)} rows)"


def write_json(filepath: str, data: list) -> str:
    with open(filepath, 'w') as f:
        json.dump(data, f, indent=2)
    return f"JSON file written: {filepath} ({len(data)} records)"


def write_markdown(filepath: str, content: str) -> str:
    with open(filepath, 'w') as f:
        f.write(content)
    return f"Markdown file written: {filepath}"


def write_text(filepath: str, content: str) -> str:
    with open(filepath, 'w') as f:
        f.write(content)
    return f"Text file written: {filepath}"
