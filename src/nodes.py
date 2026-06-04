import json
import os
import re
from openai import OpenAI

from src.tools import create_directory, write_csv, write_json, write_markdown, write_text


def _load_config() -> dict:
    config_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "config.json")
    if os.path.isfile(config_path):
        with open(config_path) as f:
            return json.load(f)
    return {}


def _get_llm_config() -> dict:
    config = _load_config()
    return {
        "api_key": config.get("api_key") or os.getenv("OPENAI_API_KEY") or "",
        "base_url": config.get("base_url") or os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"),
        "model": config.get("model") or os.getenv("LLM_MODEL", "gpt-4o-mini"),
    }


def _clean_json(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    return text.strip()


def _call_llm(prompt: str, temp: float = 0.1):
    llm = _get_llm_config()
    client = OpenAI(api_key=llm["api_key"], base_url=llm["base_url"])

    kwargs = {
        "model": llm["model"],
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temp,
    }

    try:
        kwargs["response_format"] = {"type": "json_object"}
        response = client.chat.completions.create(**kwargs)
    except Exception:
        kwargs.pop("response_format", None)
        response = client.chat.completions.create(**kwargs)

    return json.loads(_clean_json(response.choices[0].message.content))


def check_llm(state: dict) -> dict:
    llm = _get_llm_config()
    try:
        client = OpenAI(api_key=llm["api_key"], base_url=llm["base_url"])
        client.chat.completions.create(
            model=llm["model"],
            messages=[{"role": "user", "content": "respond with the word ok"}],
            max_tokens=5,
            temperature=0,
        )
        return {
            "status": "llm_ok",
            "execution_log": state.get("execution_log", []) + ["LLM health check passed"],
        }
    except Exception as e:
        return {
            "status": "llm_unavailable",
            "execution_log": state.get("execution_log", [])
            + [f"LLM health check failed: {e}"],
        }


def parse_instructions(state: dict) -> dict:
    log = []

    schema = {
        "folder_name": "directory name to create",
        "description": "brief description of the data",
        "file_specs": [
            {
                "filename": "filename.ext",
                "format": "csv|json|md|txt",
                "fields": ["col1", "col2"],
                "field_types": {"col1": "integer", "col2": "string"},
                "row_count": 10,
                "content_description": "what md/txt should contain (or null if not applicable)",
            }
        ],
    }

    prompt = f"""Parse this data-generation request into a structured specification.
Return ONLY valid JSON matching this schema:
{json.dumps(schema, indent=2)}

Rules:
- "field_types" must map every field to one of: string, integer, float, boolean, email, date
- Infer the type intelligently from the field name (e.g. "age" → integer, "email" → email, "salary" → float)
- For md/txt files set "fields" to [] and "field_types" to {{}}
- "content_description" should describe what the md/txt file should contain

Request: {state['user_input']}"""

    result = _call_llm(prompt, temp=0.1)
    log.append("Parsed instructions via LLM")

    return {
        "folder_name": result.get("folder_name", "generated_data"),
        "description": result.get("description", state["user_input"][:120]),
        "file_specs": result.get("file_specs", []),
        "execution_log": state.get("execution_log", []) + log,
    }


def generate_data(state: dict) -> dict:
    file_specs = state["file_specs"]
    log = []
    all_rows_ok = True

    for spec in file_specs:
        fmt = spec["format"]

        if fmt in ("csv", "json") and spec.get("row_count", 0) > 0:
            prompt = f"""Generate exactly {spec['row_count']} realistic mock data records for '{spec['filename']}'.
Fields and their expected types: {json.dumps(spec.get('field_types', {}))}
Context: {state.get('description', '')}

Return a JSON object with key "rows" containing an array of exactly {spec['row_count']} objects.
Every object must have exactly these keys: {', '.join(spec['fields'])}.
Every value must match its declared type.
Make data realistic, coherent, and highly varied — real names, real places, proper formats."""

            try:
                result = _call_llm(prompt, temp=0.8)
                rows = result.get("rows") or result.get("data") or result.get("records")
                if not isinstance(rows, list):
                    for v in result.values():
                        if isinstance(v, list):
                            rows = v
                            break

                if isinstance(rows, list) and len(rows) > 0:
                    validated = [{f: row.get(f, "") for f in spec["fields"]} for row in rows]
                    spec["rows"] = validated
                    log.append(f"LLM generated {len(validated)} rows for {spec['filename']}")
                else:
                    log.append(f"Failed to generate data for {spec['filename']}")
                    all_rows_ok = False
            except Exception as e:
                log.append(f"LLM call failed for {spec['filename']}: {e}")
                all_rows_ok = False

        elif fmt in ("md", "txt"):
            summary = "\n".join(
                f"- {s['filename']} ({s['format'].upper()})"
                + (f" — {s['row_count']} records, fields: {', '.join(s['fields'])}" if s.get("fields") else "")
                for s in file_specs
            )
            prompt = f"""Generate a {fmt.upper()} document for '{spec['filename']}'.
Dataset context: {state.get('description', '')}
Files being produced:
{summary}
Content description: {spec.get('content_description', '')}

Return a JSON object with key "content" containing the full {fmt.upper()} document as a string."""

            try:
                result = _call_llm(prompt, temp=0.7)
                content = result.get("content")
                if content:
                    spec["content"] = content
                    log.append(f"LLM generated {fmt.upper()} content for {spec['filename']}")
                else:
                    log.append(f"Failed to generate content for {spec['filename']}")
                    all_rows_ok = False
            except Exception as e:
                log.append(f"LLM call failed for {spec['filename']}: {e}")
                all_rows_ok = False

    if not all_rows_ok:
        return {
            "file_specs": file_specs,
            "status": "generation_failed",
            "execution_log": state.get("execution_log", []) + log,
        }

    return {
        "file_specs": file_specs,
        "execution_log": state.get("execution_log", []) + log,
    }


def verify_types(state: dict) -> dict:
    file_specs = state["file_specs"]
    log = []

    for spec in file_specs:
        if spec["format"] not in ("csv", "json") or not spec.get("rows") or not spec.get("field_types"):
            continue

        field_types = spec["field_types"]
        rows = spec["rows"]

        prompt = f"""Validate and fix data types for '{spec['filename']}'.
Expected types per field: {json.dumps(field_types)}
Rows: {json.dumps(rows, indent=2)}

For each row, ensure every value matches its expected type:
- "integer": must be a number without decimals or quotes — e.g. 25, not "25"
- "float": must be a decimal number — e.g. 75000.50, not "75000.50"
- "string": must be a quoted string
- "boolean": must be true or false, no quotes
- "email": must be a valid email string
- "date": must be in YYYY-MM-DD format

Return a JSON object with key "rows" containing the corrected array.
Only change values that violate their type — preserve everything else."""

        try:
            result = _call_llm(prompt, temp=0.1)
            fixed = result.get("rows")
            if isinstance(fixed, list) and len(fixed) == len(rows):
                validated = [{f: row.get(f, "") for f in spec["fields"]} for row in fixed]
                spec["rows"] = validated
                log.append(f"Type validation passed for {spec['filename']}")
            else:
                log.append(f"Type validation skipped for {spec['filename']}")
        except Exception:
            log.append(f"Type validation skipped for {spec['filename']}")

    return {
        "file_specs": file_specs,
        "execution_log": state.get("execution_log", []) + log,
    }


def create_structure(state: dict) -> dict:
    folder_name = state["folder_name"]
    output_dir = os.path.join(os.getcwd(), folder_name)
    log = []

    log.append(create_directory(output_dir))

    for spec in state["file_specs"]:
        filepath = os.path.join(output_dir, spec["filename"])
        fmt = spec["format"]

        if fmt == "csv" and spec.get("rows"):
            log.append(write_csv(filepath, spec["rows"]))
        elif fmt == "json" and spec.get("rows"):
            log.append(write_json(filepath, spec["rows"]))
        elif fmt == "md" and spec.get("content"):
            log.append(write_markdown(filepath, spec["content"]))
        elif fmt == "txt" and spec.get("content"):
            log.append(write_text(filepath, spec["content"]))

    return {
        "output_dir": output_dir,
        "execution_log": state.get("execution_log", []) + log,
    }


def validate_output(state: dict) -> dict:
    output_dir = state["output_dir"]
    log = []
    errors = []

    for spec in state["file_specs"]:
        filepath = os.path.join(output_dir, spec["filename"])
        if os.path.isfile(filepath):
            size = os.path.getsize(filepath)
            log.append(f"Verified: {spec['filename']} ({size} bytes)")
        else:
            errors.append(f"Missing file: {spec['filename']}")

    status = "completed" if not errors else "failed"
    if errors:
        log.extend(errors)

    return {
        "status": status,
        "execution_log": state.get("execution_log", []) + log,
    }
