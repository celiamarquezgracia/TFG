import sqlite3

conn = sqlite3.connect("chroma_db2/chroma.sqlite3")

for tabla, sql in [
    ("collections", "ALTER TABLE collections ADD COLUMN topic TEXT NOT NULL DEFAULT ''"),
    ("segments",    "ALTER TABLE segments    ADD COLUMN topic TEXT DEFAULT ''"),
]:
    try:
        conn.execute(sql)
        print(f"Columna 'topic' añadida a '{tabla}'")
    except sqlite3.OperationalError as e:
        print(f"'{tabla}': {e}")

conn.commit()
conn.close()
print("Hecho.")
