"""Conservative deterministic CQSE rules with source spans and object bindings.

Only local, unambiguous templates are bound. Unknown text remains in `unparsed`.
Spans always index the original query, including after character normalization.
"""
import re
import unicodedata

RULE_VERSION = "cqse-v1"
NUM = r"[零〇一二两三四五六七八九十百千万\d]+"
COUNT = re.compile(rf"(?P<value>{NUM}(?:[至到\-~～]{NUM})?|许多|大量|若干|几个|多|少量)(?P<unit>[艘座栋辆架条个片幢])?")
NEG = re.compile(r"不|未|没有|无|并非|不是")


def normalize_with_spans(text):
    normalized, spans = [], []
    for index, char in enumerate(text):
        for value in unicodedata.normalize("NFKC", char):
            normalized.append(value)
            spans.append(index)
    return "".join(normalized), spans


def integer(value):
    if value.isdigit():
        return int(value)
    digits = dict(zip("零〇一二两三四五六七八九", [0, 0, 1, 2, 2, 3, 4, 5, 6, 7, 8, 9]))
    total, section, current = 0, 0, 0
    for char in value:
        if char in digits:
            current = digits[char]
        elif char == "万":
            total += (section + current) * 10000
            section, current = 0, 0
        else:
            section += (current or 1) * {"十": 10, "百": 100, "千": 1000}[char]
            current = 0
    return total + section + current


def parse_query(text, lexicon):
    normalized, mapping = normalize_with_spans(text)
    matches = lexicon.annotate(normalized)
    result = {"scene": [], "object": [], "attribute": [], "relation": [], "quantity": [], "unparsed": []}
    covered = set()

    def record(start, end, **fields):
        a, b = mapping[start], mapping[end - 1] + 1
        covered.update(range(a, b))
        return {**fields, "surface": text[a:b], "span": [a, b]}

    objects = []
    for item in matches:
        kind = item["type"]
        if kind in {"object", "scene"}:
            identity = f"o{len(objects) + 1}"
            verified = next(t["verified_aliases"] for t in lexicon.terms if t["canonical"] == item["canonical"])
            label = item["canonical"] if item["surface"] == item["canonical"] or item["surface"] in verified else item["surface"]
            entry = record(item["start"], item["end"], id=identity, label=label)
            result[kind].append(entry)
            objects.append({**item, "id": identity})

    # Attribute/quantity binding is restricted to an adjacent noun phrase.
    for obj in objects:
        boundary = max([0] + [m.end() for m in re.finditer(r"[，,。；;！？!?]", normalized[:obj["start"]])]
                       + [other["end"] for other in objects if other["end"] <= obj["start"]])
        prefix = normalized[boundary:obj["start"]]
        attrs = [m for m in matches if m["type"] == "attribute" and boundary <= m["start"] < obj["start"]]
        for attr in attrs:
            if re.fullmatch(r"的?", normalized[attr["end"]:obj["start"]]):
                before = normalized[boundary:attr["start"]]
                result["attribute"].append(record(attr["start"], attr["end"], object_id=obj["id"],
                    label=attr["canonical"], negated=bool(NEG.search(before))))
        for count in COUNT.finditer(prefix):
            head = prefix[:count.start()]
            # Bounds, approximations and decimals must not become exact counts.
            if re.search(r"(?:至少|至多|超过|不足|大约|约|(?<!靠)近|不少于|不多于|[.\d])$", head):
                continue
            tail = prefix[count.end():]
            # Permit only known attribute tokens and 的 between count and noun.
            for attr in attrs:
                tail = tail.replace(attr["surface"], "")
            if tail.strip("的 ") or (not count["unit"] and count["value"].isdigit() and len(tail) > 0):
                continue
            value = count["value"]
            parts = re.split(r"[至到\-~～]", value)
            kind = "interval" if len(parts) == 2 else "exact" if re.fullmatch(NUM, value) else "qualitative"
            parsed = [integer(p) for p in parts] if kind == "interval" else integer(value) if kind == "exact" else value
            if kind == "interval" and parsed[0] > parsed[1]:
                continue
            result["quantity"].append(record(boundary + count.start(), boundary + count.end(),
                object_id=obj["id"], kind=kind, value=parsed, unit=count["unit"],
                negated=bool(NEG.search(prefix[:count.start()]))))

    direction = r"左侧|右侧|上方|下方|北侧|南侧|东侧|西侧|左边|右边|旁边|内部|外部"
    # A 位于 B 左侧; A 不在 B 左侧; A 靠近 B. Do not bind across clauses.
    for left, right in zip(objects, objects[1:]):
        previous = [o for o in objects if o["end"] <= left["start"]]
        if previous and re.fullmatch(r"[和与及、]", normalized[previous[-1]["end"]:left["start"]]):
            continue
        between = normalized[left["end"]:right["start"]]
        suffix = normalized[right["end"]:]
        negated = bool(NEG.search(between))
        direction_match = re.match(rf"(?:的)?(?P<rel>{direction})", suffix)
        relation = None
        end = right["end"]
        if re.fullmatch(r"(?:并非|不是|不|未)?(?:位于|处于|在)", between) and direction_match:
            relation = direction_match["rel"]
            end += direction_match.end()
        elif re.fullmatch(r"(?:并非|不是|不|未)?(?:靠近|邻近|毗邻|相邻于)", between):
            relation = re.sub(r"^(?:并非|不是|不|未)", "", between)
        if relation:
            result["relation"].append(record(left["start"], end, subject=left["id"],
                predicate=relation, object=right["id"], negated=negated))

    # Store all remaining meaningful fragments, including unsupported negations.
    for fragment in re.finditer(r"[^\s，,。；;！？!?]+", text):
        start = None
        for i in range(fragment.start(), fragment.end() + 1):
            unknown = i < fragment.end() and i not in covered
            if unknown and start is None:
                start = i
            elif not unknown and start is not None:
                result["unparsed"].append({"surface": text[start:i], "span": [start, i]})
                start = None
    return result


def serialize_structure(structure):
    """Fixed fields and explicit empty values, compact enough for text tokenization."""
    chunks = []
    for key, label in (("scene", "场景"), ("object", "对象"), ("attribute", "属性"),
                       ("relation", "关系"), ("quantity", "数量"), ("unparsed", "未解析")):
        values = []
        for item in structure[key]:
            if key in {"scene", "object"}:
                value = f'{item["id"]}={item["label"]}'
            elif key == "relation":
                value = f'{item["subject"]}>{item["predicate"]}>{item["object"]}'
            elif key == "attribute":
                value = f'{item["object_id"]}={item["label"]}'
            elif key == "quantity":
                value = f'{item["object_id"]}={item["kind"]}:{item["value"]}'
            else:
                value = item["surface"]
            values.append(("否定:" if item.get("negated") else "") + value)
        chunks.append(label + ":" + (",".join(values) or "空"))
    return ";".join(chunks)
