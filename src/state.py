from typing import TypedDict, List, Optional


class FileSpec(TypedDict):
    filename: str
    format: str
    fields: List[str]
    field_types: dict
    row_count: int
    rows: List[dict]
    content: Optional[str]


class AgentState(TypedDict):
    user_input: str
    folder_name: str
    description: str
    file_specs: List[FileSpec]
    output_dir: str
    execution_log: List[str]
    status: str
