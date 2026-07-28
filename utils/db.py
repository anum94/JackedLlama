import json
import sqlite3


def init_and_load_db(parsed_data, db_path="pdf_dataset.db"):
    parsed_pages = list(parsed_data)

    with sqlite3.connect(db_path) as conn:
        cursor = conn.cursor()

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS pdf_pages (
                page_number INTEGER PRIMARY KEY,
                text_content TEXT,
                tables_json TEXT,
                status TEXT DEFAULT 'unprocessed'
            )
        """)

        for page in parsed_pages:
            page_number = page.get("page_number")

            if not isinstance(page_number, int) or page_number <= 0:
                raise ValueError(f"Invalid page_number: {page_number}")

            cursor.execute(
                """
                INSERT INTO pdf_pages (page_number, text_content, tables_json)
                VALUES (?, ?, ?)
                ON CONFLICT(page_number) DO UPDATE SET
                    text_content = excluded.text_content,
                    tables_json = excluded.tables_json
            """,
                (
                    page_number,
                    page.get("text_content", ""),
                    json.dumps(page.get("tables", [])),
                ),
            )

    print(f"Successfully loaded {len(parsed_pages)} pages into {db_path}")
