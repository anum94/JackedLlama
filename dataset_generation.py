"""Builds an SFT dataset from a car manual PDF via the Together API."""

import json
import os.path
import sqlite3

from dotenv import load_dotenv
from together import Together

from utils.db import init_and_load_db
from utils.pdf_parser import PdfParser

load_dotenv()
TOGETHER_API_KEY = os.getenv("TOGETHER_API_KEY")

SYSTEM_PROMPT = """\
You write supervised fine-tuning data for an in-car assistant.

You are given one section of a car owner's manual. Write question/answer pairs
that a driver might realistically ask about this section, together with the
answer.

Rules:
- Ground every answer strictly in the excerpt. Never invent specifications,
  button names, warning text or values that are not present.
- Questions must stand on their own: no "according to the section" or "in this
  excerpt", since the model will not see the manual at training time.
- Vary the phrasing and difficulty; mix short factual look-ups with
  "how do I ..." and troubleshooting style questions.
- Answers should be complete but concise, in plain language a driver can act on.
- Preserve any safety-critical wording (warnings, cautions) faithfully.
- If the excerpt is only boilerplate (a cover page, an index, page furniture)
  and carries no usable information, return an empty list.
"""

# Structured Outputs schema for the generated pairs.
QA_RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "qa_pairs": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "question": {"type": "string"},
                    "answer": {"type": "string"},
                },
                "required": ["question", "answer"],
            },
        }
    },
    "required": ["qa_pairs"],
}


class SFTDatasetGeneration:
    """Turns one manual PDF into SFT training examples, section by section.

    The PDF is parsed into a SQLite database of pages, and the table of contents
    gives the page numbers belonging to each section. Each section's pages are
    read back out of the database and sent to the model, which returns
    question/answer pairs for that section.
    """

    def __init__(
        self,
        pdf_path: str,
        max_toc_pages_to_scan: int = 10,
        model: str = "Qwen/Qwen2.5-7B-Instruct-Turbo",
        pairs_per_section: int = 5,
        max_section_chars: int = 12_000,
    ):
        """
        :param pdf_path: Path to the manual to build a dataset from.
        :param max_toc_pages_to_scan: How many initial pages to check for a TOC.
        :param model: Together model used to write the question/answer pairs.
        :param pairs_per_section: How many pairs to request per TOC section.
        :param max_section_chars: Section text is truncated to this length before
            being sent to the model, to stay inside its context window.
        """
        self.client = Together(api_key=TOGETHER_API_KEY)
        self.model = model
        self.pdf_path = pdf_path
        self.pairs_per_section = pairs_per_section
        self.max_section_chars = max_section_chars

        self.parser = PdfParser(pdf_path, max_toc_pages_to_scan=max_toc_pages_to_scan)
        self.toc = self.parser.table_of_contents

        manual_name = os.path.basename(pdf_path).removesuffix(".pdf")
        self.dataset_dir = f"{os.path.dirname}".replace("car_manuals", "sft_dataset")
        self.db_path = f"{manual_name}.db"
        self.dataset_path = os.path.join(self.dataset_dir, f"{manual_name}_sft.jsonl")

        init_and_load_db(self.parser.pages, db_path=self.db_path)

    # --- Dataset generation ---------------------------------------------------

    def generate_dataset(self) -> list[dict]:
        """Generate SFT examples for every section of the table of contents.

        :return: One record per question/answer pair, in the conversational
            format `{"messages": [user, assistant]}` that
            :class:`trl.SFTTrainer` consumes. The same records are written to
            :attr:`dataset_path` as JSONL.
        """
        dataset = []

        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()

            for title, page_numbers in self.toc.items():
                if 20 in page_numbers:
                    break
                section_text = self._read_section_text(cursor, page_numbers)

                if not section_text:
                    print(f"Skipping {title!r}: no text on pages {page_numbers}")
                    continue

                print(f"Generating dataset for {title}...")
                qa_pairs = self._generate_qa_pairs(title, section_text)

                if not qa_pairs:
                    continue

                dataset.extend(
                    self._to_sft_record(pair, title, page_numbers) for pair in qa_pairs
                )
                self._mark_pages_processed(cursor, page_numbers)

        self._write_jsonl(dataset)
        print(f"Wrote {len(dataset)} SFT examples to {self.dataset_path}")

        return dataset

    def _read_section_text(
        self, cursor: sqlite3.Cursor, page_numbers: list[int]
    ) -> str:
        """Read the given pages out of the database as one block of text."""
        if not page_numbers:
            return ""

        placeholders = ", ".join("?" * len(page_numbers))
        rows = cursor.execute(
            f"""
            SELECT page_number, text_content, tables_json
            FROM pdf_pages
            WHERE page_number IN ({placeholders})
            ORDER BY page_number
            """,
            page_numbers,
        ).fetchall()

        pages = [self._format_page(*row) for row in rows]
        section_text = "\n\n".join(page for page in pages if page)

        return section_text[: self.max_section_chars]

    @staticmethod
    def _format_page(page_number: int, text_content: str, tables_json: str) -> str:
        """Render one database row as text, tables included."""
        text = (text_content or "").strip()
        tables = json.loads(tables_json or "[]")

        if not text and not tables:
            return ""

        parts = [f"--- Page {page_number} ---", text]

        for index, table in enumerate(tables, start=1):
            rows = [" | ".join((cell or "").strip() for cell in row) for row in table]
            parts.append(f"[Table {index}]\n" + "\n".join(rows))

        return "\n".join(part for part in parts if part)

    def _generate_qa_pairs(self, title: str, section_text: str) -> list[dict]:
        """Ask the model for question/answer pairs covering one section."""
        user_prompt = (
            f"Manual section: {title}\n\n"
            f"Write up to {self.pairs_per_section} question/answer pairs about "
            f"the following excerpt.\n\n"
            f"<excerpt>\n{section_text}\n</excerpt>"
        )

        try:
            completion = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                response_format={
                    "type": "json_schema",
                    "json_schema": {
                        "name": "qa_pairs",
                        "schema": QA_RESPONSE_SCHEMA,
                    },
                },
            )
            content = completion.choices[0].message.content
            qa_pairs = json.loads(content)["qa_pairs"]
        except Exception as error:
            # One bad section should not abandon a several-hundred-page manual.
            print(f"  Failed to generate pairs for {title!r}: {error}")
            return []

        return [
            pair
            for pair in qa_pairs
            if pair.get("question", "").strip() and pair.get("answer", "").strip()
        ]

    @staticmethod
    def _to_sft_record(pair: dict, title: str, page_numbers: list[int]) -> dict:
        """Wrap a question/answer pair in the conversational training format."""
        return {
            "messages": [
                {"role": "user", "content": pair["question"].strip()},
                {"role": "assistant", "content": pair["answer"].strip()},
            ],
            "section": title,
            "pages": page_numbers,
        }

    @staticmethod
    def _mark_pages_processed(cursor: sqlite3.Cursor, page_numbers: list[int]) -> None:
        """Flag pages that contributed to the dataset."""
        cursor.executemany(
            "UPDATE pdf_pages SET status = 'processed' WHERE page_number = ?",
            [(page_number,) for page_number in page_numbers],
        )

    def _write_jsonl(self, dataset: list[dict]) -> None:
        """Write the dataset to :attr:`dataset_path`, one JSON object per line."""
        with open(self.dataset_path, "w", encoding="utf-8") as file:
            file.writelines(json.dumps(record, ensure_ascii=False) + "\n" for record in dataset)


if __name__ == "__main__":
    MANUALS_DIR = (
        "/Users/anumafzal/PycharmProjects/AutomotiveLlama/car_manuals/toyota/corolla"
    )

    # (path, pages to scan for the table of contents)
    manuals = [
        (f"{MANUALS_DIR}/owner_manual/PZ49X-12L60-EN.pdf", 10),
        (f"{MANUALS_DIR}/navigation_manual/PZ49X-12L35-EN.pdf", 10),
    ]

    # Run the pipeline
    for manual_path, max_toc_pages_to_scan in manuals:
        dataset_object = SFTDatasetGeneration(manual_path, max_toc_pages_to_scan)
        dataset_object.generate_dataset()
