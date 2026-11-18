from bs4 import BeautifulSoup
import requests
import os
from urllib.parse import urljoin, urlparse
from pathlib import Path
import re
import json

BASE_DIR = Path(__file__).resolve().parent

HEADINGS = ["h1", "h2", "h3", "h4"]
CONTENT = ["p", "li", "td", "th", "figcaption", "table"]

MAX_CHARS = 1500        # target max size of one chunk body (~400 tokens)
MIN_CHARS = 50          # drop chunks with less body text than this (e.g. "Appendix 1 –")
SKIP_HEADINGS = re.compile(r"^referencer", re.IGNORECASE)   # not embedded


def scrape(url):
    session = requests.Session()
    session.headers["User-Agent"] = "Mozilla/5.0"

    r = session.get(url, timeout=30)
    r.raise_for_status()  # check if we came through

    soup = BeautifulSoup(r.content, "lxml")   # r.content lets bs4 detect the encoding (æøå)
    for tag in soup(["script", "style", "nav", "header", "footer", "aside"]):
        tag.decompose()

    return soup, session


def get_src(img):
    for attr in ("data-src", "data-lazy-src", "src"):
        if img.get(attr) and not img[attr].startswith("data:"):
            return img[attr]

    # Fall back to the largest entry in srcset
    srcset = img.get("srcset") or img.get("data-srcset")
    if srcset:
        return srcset.split(",")[-1].strip().split(" ")[0]
    return None


def img_filename(img, url):
    """The filename an <img> is saved under — used both when downloading and in metadata."""
    src = get_src(img)
    if not src:
        return None
    return os.path.basename(urlparse(urljoin(url, src)).path)


def find_get_images(imgs, url, path, session):
    img_dir = path / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    images = []

    for img in imgs:
        src = get_src(img)
        if not src:
            continue

        img_url = urljoin(url, src)
        fname = img_filename(img, url)
        resp = session.get(img_url, timeout=30)

        if resp.ok:
            with open(img_dir / fname, "wb") as f:
                f.write(resp.content)
            fig = img.find_parent("figure")
            caption = fig.find("figcaption").get_text(strip=True) if fig and fig.find("figcaption") else None
            images.append({"url": img_url, "file": fname,
                           "alt": img.get("alt", ""), "caption": caption})

    return images


def clean(text):
    text = text.replace("\xa0", " ")
    return re.sub(r"\s+", " ", text).strip()


def get_table(el):
    """Convert a <table> to Markdown (handles colspan/rowspan).
    One-column tables are layout boxes, so they are returned as plain text."""
    grid = {}                      # (row, col) -> cell text
    n_cols = 0
    rows = el.find_all("tr")

    for r, tr in enumerate(rows):
        c = 0
        for cell in tr.find_all(["td", "th"]):
            while (r, c) in grid:  # skip slots filled by a rowspan above
                c += 1
            # keep line breaks inside the cell so single-column boxes stay readable
            lines = [clean(l) for l in cell.get_text("\n", strip=True).split("\n")]
            text = "\n".join(l for l in lines if l)
            rs = int(cell.get("rowspan", 1) or 1)
            cs = int(cell.get("colspan", 1) or 1)
            for dr in range(rs):
                for dc in range(cs):
                    grid[(r + dr, c + dc)] = text
            c += cs
        n_cols = max(n_cols, c)

    if not grid:
        return ""

    n_rows = max(r for r, _ in grid) + 1
    table = [[grid.get((r, c), "") for c in range(n_cols)] for r in range(n_rows)]
    table = [row for row in table if any(row)]   # drop empty rows

    caption = el.find("caption")
    caption = f"**{clean(caption.get_text())}**\n" if caption else ""

    # Layout table with a single column -> just text
    if n_cols == 1:
        return caption + "\n".join(row[0] for row in table if row[0])

    def md_cell(t):
        return t.replace("|", "\\|").replace("\n", " ")

    header, body = table[0], table[1:]
    md = ["| " + " | ".join(md_cell(c) for c in header) + " |",
          "| " + " | ".join("---" for _ in header) + " |"]
    md += ["| " + " | ".join(md_cell(c) for c in row) + " |" for row in body]
    return caption + "\n".join(md)


def get_chunks(url, path, box_id):
    soup, session = scrape(url)
    box = soup.select_one(f'div[data-id="{box_id}"]')  # only gets the column with text
    if box is None:
        raise ValueError(f"Content box data-id={box_id} not found on {url}")

    sections = []

    def new_section(heading=None, level=None):
        # "blocks" keeps paragraphs and tables in page order
        return {"heading": heading, "level": level,
                "blocks": [], "images": []}

    def has_content(s):
        return s["blocks"] or s["images"]

    current = new_section()

    for el in box.find_all(HEADINGS + CONTENT + ["img"]):
        # anything inside a table is handled by get_table
        if el.name != "table" and el.find_parent("table") is not None:
            continue

        if el.name in HEADINGS:
            if has_content(current):
                sections.append(current)
            current = new_section(clean(el.get_text(" ", strip=True)), int(el.name[1]))

        elif el.name == "img":
            fname = img_filename(el, url)
            if fname:
                current["images"].append(str(path / "images" / fname))

        elif el.name == "table":
            md = get_table(el)
            if md:
                kind = "table" if "| --- |" in md else "text"   # 1-column layout boxes come back as text
                current["blocks"].append({"type": kind, "text": md})

        else:
            # skip <p> inside <li> etc., so text isn't counted twice
            if el.find_parent(CONTENT) is not None:
                continue
            t = clean(el.get_text(" ", strip=True))
            if t:
                current["blocks"].append({"type": "text", "text": t})

    if has_content(current):
        sections.append(current)

    find_get_images(box.find_all("img"), url, path, session)
    return sections


def split_blocks(blocks, max_chars=MAX_CHARS):
    """Pack blocks into pieces of at most max_chars. Tables are never split;
    a table longer than max_chars becomes its own piece."""
    pieces, buf, size = [], [], 0
    for b in blocks:
        t = b["text"]
        if buf and size + len(t) > max_chars:
            pieces.append(buf)
            buf, size = [], 0
        buf.append(b)
        size += len(t) + 2
    if buf:
        pieces.append(buf)
    return pieces


def build_records(sections, url, doc_id, doc_title):
    records = []
    stack = []                                   # [(level, heading), ...]
    pending_images = []                          # images from sections too small to keep
    n = 0

    for s in sections:
        if s["level"] is not None:
            # pop siblings and deeper headings, then push this one
            while stack and stack[-1][0] >= s["level"]:
                stack.pop()
            stack.append((s["level"], s["heading"]))
        heading_path = " > ".join([doc_title] + [h for _, h in stack])

        if s["heading"] and SKIP_HEADINGS.match(s["heading"]):
            continue

        pieces = split_blocks(s["blocks"]) or [[]]
        for part, blocks in enumerate(pieces):
            body = "\n\n".join(b["text"] for b in blocks).strip()
            images = s["images"] if part == 0 else []
            if len(body) < MIN_CHARS:
                # heading-only / tiny section: pass its images on to the next chunk
                pending_images += images
                continue
            images, pending_images = pending_images + images, []

            records.append({
                "id": f"{doc_id}-{n:03d}",
                "text": f"{heading_path}\n\n{body}",  # what gets embedded
                "metadata": {
                    "source": url,
                    "doc": doc_id,
                    "heading": s["heading"],
                    "heading_path": heading_path,
                    "level": s["level"],
                    "part": part,
                    "n_parts": len(pieces),
                    "images": images,
                    "has_table": any(b["type"] == "table" for b in blocks),
                },
            })
            n += 1
    return records


def save_jsonl(records, out_file):
    out_file = Path(out_file)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with out_file.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main(cfg):
    url = cfg["url"]
    path = BASE_DIR / cfg["path"].lstrip("/")
    path.mkdir(parents=True, exist_ok=True)

    sections = get_chunks(url, path, cfg["box_id"])
    records = build_records(sections, url, doc_id=cfg["doc_id"], doc_title=cfg["title"])
    save_jsonl(records, path / "chunks.jsonl")
    print(f"{cfg['doc_id']}: {len(records)} chunks -> {path / 'chunks.jsonl'}")
    return records


if __name__ == "__main__":
    settings = {
        "td1": {"url": "https://endocrinology.dk/nbv/diabetes-melitus/type-1-diabetes-mellitus/",
                "path": "db/td1", "doc_id": "dm1", "title": "Type 1-diabetes mellitus",
                "box_id": "37f66dd"},
        "td2": {"url": "https://endocrinology.dk/nbv/diabetes-melitus/behandling-og-kontrol-af-type-2-diabetes/",
                "path": "db/td2", "doc_id": "dm2", "title": "Type 2-diabetes",
                "box_id": "37f66dd"},
    }
    for cfg in settings.values():
        main(cfg)