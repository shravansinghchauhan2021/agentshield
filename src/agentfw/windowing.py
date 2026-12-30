"""Split a long text into overlapping 512-token windows (no PyTorch needed, so the demo server can use it)."""
WINDOW, STRIDE = 512, 256


def windows(tok, text):
    ids = tok(text, add_special_tokens=False)["input_ids"]
    room = WINDOW - 2  # two places for the start and end markers
    starts = range(0, max(len(ids) - room, 0) + 1, STRIDE) if len(ids) > room else [0]
    out = [ids[s:s + room] for s in starts]
    if len(ids) > room and (len(ids) - room) % STRIDE:
        out.append(ids[-room:])  # make sure the end of the text is covered
    return out
