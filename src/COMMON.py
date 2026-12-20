import json

def prepare_chat(payload):
    messages = json.loads(payload)

    parts = []

    for message in messages:
        if message["side"]:
            role = "Продавец"
        else:
            role = "Покупатель"

        parts.append(f"{role}: {message['text']}")

    return "\n".join(parts)

def find_answer_positions(text, answer):
    positions = []
    start = 0

    while True:
        start = text.find(answer, start)

        if start == -1:
            break

        positions.append((start, start + len(answer)))
        start += 1

    return positions

def find_buyer_ranges(payload):
    messages = json.loads(payload)

    ranges = []
    offset = 0

    for message in messages:
        role = "Продавец" if message["side"] else "Покупатель"
        prefix = f"{role}: "
        text = message["text"]

        start = offset + len(prefix)
        end = start + len(text)

        if not message["side"]:
            ranges.append((start, end))

        offset = end + 1

    return ranges