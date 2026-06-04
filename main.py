import os
from dotenv import load_dotenv
from src.graph import build_graph

load_dotenv()

VALID_FORMATS = ["csv", "json", "md", "txt"]


def ask_yn(prompt: str) -> bool:
    return input(prompt + " (y/n): ").strip().lower() == "y"


def collect_files() -> str:
    parts = []

    folder = input("Output folder name [generated_data]: ").strip()
    if not folder:
        folder = "generated_data"
    parts.append(f"Create a folder called '{folder}' containing")

    num = input("How many files to generate? [1]: ").strip()
    try:
        num = int(num)
    except ValueError:
        num = 1

    file_entries = []
    for i in range(1, num + 1):
        print(f"\n  --- File {i} ---")

        fmt = input("  Format (csv/json/md/txt) [csv]: ").strip().lower()
        if fmt not in VALID_FORMATS:
            fmt = "csv"

        name = input(f"  Filename [data.{fmt}]: ").strip()
        if not name:
            name = f"data.{fmt}"

        entry = f"a {fmt.upper()} file named '{name}'"

        if fmt in ("csv", "json"):
            fields_str = input("  Field names (comma-separated, e.g. id,name,email): ").strip()
            if fields_str:
                fields = [f.strip() for f in fields_str.split(",") if f.strip()]
                entry += f" with fields ({', '.join(fields)})"

            rows = input("  Number of rows? [10]: ").strip()
            try:
                r = int(rows)
                entry += f" with {r} records"
            except ValueError:
                entry += " with 10 records"
        else:
            desc = input("  Description of content: ").strip()
            if desc:
                entry += f" containing {desc}"

        file_entries.append(entry)

    parts.append(" and ".join(file_entries))
    return " ".join(parts)


def main():
    print("=" * 60)
    print("  Agentic Data Generator")
    print("  Modular Autonomous Test-Data Generation Agent")
    print("=" * 60)

    if ask_yn("\nUse guided setup"):
        user_input = collect_files()
    else:
        user_input = input("\nDescribe the data you want to generate:\n> ").strip()

    if not user_input:
        print("No input provided. Exiting.")
        return

    print("\n" + "-" * 60)
    print(f"Instruction:\n  {user_input}")
    print("-" * 60)

    graph = build_graph()
    initial_state = {
        "user_input": user_input,
        "folder_name": "",
        "description": "",
        "file_specs": [],
        "output_dir": "",
        "execution_log": [],
        "status": "pending",
    }

    result = graph.invoke(initial_state)

    print("\n" + "=" * 60)
    print("  Execution Summary")
    print("=" * 60)
    for entry in result["execution_log"]:
        print(f"  - {entry}")

    print(f"\n  Output location: {result['output_dir']}")
    print(f"  Status: {result['status']}")
    print("=" * 60)


if __name__ == "__main__":
    main()
