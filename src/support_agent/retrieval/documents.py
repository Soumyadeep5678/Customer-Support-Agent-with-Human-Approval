"""Load policy markdown files and split them into one chunk per `##` section."""

import re
from dataclasses import dataclass
from pathlib import Path

TOKEN_RE = re.compile(r"[a-z0-9]+")
STOPWORDS = frozenset(
    "a an and are as at be by can do does for from how i if in is it my of on or "
    "the to was what when where which will with you your".split()
)


def tokenize(text: str) -> list[str]:
    return [t for t in TOKEN_RE.findall(text.lower()) if t not in STOPWORDS]


@dataclass(frozen=True)
class Chunk:
    id: str  # e.g. "returns#return-window" — used as the citation key
    source: str  # file stem, e.g. "returns"
    title: str  # section heading
    text: str

    @property
    def content(self) -> str:
        return f"{self.title}. {self.text}"


def _slug(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")


def load_chunks(policy_dir: Path) -> list[Chunk]:
    chunks: list[Chunk] = []
    for path in sorted(policy_dir.glob("*.md")):
        if path.name.startswith("._"):  # macOS metadata files on exFAT drives
            continue
        sections = re.split(r"^## +", path.read_text(encoding="utf-8"), flags=re.M)
        for section in sections[1:]:
            title, _, body = section.partition("\n")
            title = title.strip()
            chunks.append(
                Chunk(
                    id=f"{path.stem}#{_slug(title)}",
                    source=path.stem,
                    title=title,
                    text=" ".join(body.split()),
                )
            )
    return chunks
