from langchain_core.messages import AIMessage

def get_aimessage_text(message: AIMessage, max_chars: int = 100_000) -> str:
    """Extract text from an AI message, rejecting content over max_chars."""
    if max_chars < 1:
        raise ValueError("max_chars must be greater than zero")

    content = message.content

    if isinstance(content, str):
        if len(content) > max_chars:
            raise ValueError(f"AI response exceeds the {max_chars}-character limit.")
        return content

    text_parts: list[str] = []
    total_chars = 0

    for block in content:
        if isinstance(block, str):
            part = block
        elif (
            isinstance(block, dict)
            and block.get("type") == "text"
            and isinstance(block.get("text"), str)
        ):
            part = block["text"]
        else:
            continue

        if not part:
            continue

        separator_chars = 1 if text_parts else 0
        total_chars += separator_chars + len(part)
        if total_chars > max_chars:
            raise ValueError(f"AI response exceeds the {max_chars}-character limit.")

        text_parts.append(part)

    if not text_parts:
        raise ValueError("The model response contained no text content.")

    return "\n".join(text_parts)

def remove_additional_properties(schema):
    """Recursively remove 'additionalProperties' from a JSON schema."""
    if isinstance(schema, dict):
        return {
            key: remove_additional_properties(value)
            for key, value in schema.items()
            if key != "additionalProperties"
        }

    if isinstance(schema, list):
        return [remove_additional_properties(item) for item in schema]

    return schema    