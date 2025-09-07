def _extract_text_from_message(obj):
    """
    Robustly pull text from various realtime payload shapes, handling:
    - message.created / message.delta
    - conversation.item.created shapes
    - response.completed / response.done with response.output as dict OR list
    """
    texts = []

    def from_content_list(lst):
        for c in lst or []:
            if isinstance(c, dict):
                # common shapes: {"type": "output_text"|"input_text", "text": "..."}
                t = c.get("text")
                if t:
                    texts.append(t)

    if isinstance(obj, list):
        # Sometimes we get a list of output blocks
        for item in obj:
            t = _extract_text_from_message(item)
            if t:
                texts.append(t)
        return "".join(texts)

    if not isinstance(obj, dict):
        return ""

    # 1) Direct "content" on the object
    if isinstance(obj.get("content"), list):
        from_content_list(obj["content"])

    # 2) Nested message/item objects
    for k in ("message", "item"):
        v = obj.get(k)
        if isinstance(v, dict) and isinstance(v.get("content"), list):
            from_content_list(v["content"])

    # 3) response.output may be a dict OR a list of blocks, each with content[]
    resp = obj.get("response")
    if isinstance(resp, dict):
        out = resp.get("output")
        if isinstance(out, list):
            for block in out:
                if isinstance(block, dict) and isinstance(block.get("content"), list):
                    from_content_list(block["content"])
        elif isinstance(out, dict) and isinstance(out.get("content"), list):
            from_content_list(out["content"])

    return "".join(texts)
