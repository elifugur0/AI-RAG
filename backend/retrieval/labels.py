# kaynak etiketleri



def pageLabel(p):
    start = p.get("page_start")
    end = p.get("page_end")
    if not start:
        return ""
    if not end or end == start:
        return f"p. {start}"
    return f"p. {start}-{end}"


def sourceLabel(p):
    parts = []
    name = p.get("source_name") or p.get("doc_id") or "Source"
    section = p.get("section") or ""
    page = pageLabel(p)
    for x in (name, section, page):
        if x:
            parts.append(x)
    return " | ".join(parts)
