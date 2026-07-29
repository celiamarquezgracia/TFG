import sys, os, sqlite3
sys.stdout.reconfigure(encoding="utf-8")

os.environ["CHROMA_SEGMENT_HNSW_SYNC_THRESHOLD"] = "1"
import chromadb
from chromadb.db.mixins.sysdb import SqlSysDB
from chromadb.db.base import get_sql, ParameterValue
from pypika import Table

CHROMA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "chroma_db2")

# Abrir cliente para inicializar el sistema
client = chromadb.PersistentClient(path=CHROMA_DIR)

# Acceder al sysdb interno
sysdb = client._system.instance(SqlSysDB)

# Simular la creacion de una coleccion para ver el SQL
import uuid
from chromadb.types import Collection

fake_coll = Collection(
    id=uuid.uuid4(),
    name="test_debug_collection",
    metadata=None,
    dimension=None,
    topic="",
    database="default_database",
    tenant="default_tenant",
)

collections = Table("collections")
insert_q = (
    sysdb.querybuilder()
    .into(collections)
    .columns(
        collections.id,
        collections.topic,
        collections.name,
        collections.dimension,
    )
    .insert(
        ParameterValue(sysdb.uuid_to_db(fake_coll["id"])),
        ParameterValue(fake_coll["topic"]),
        ParameterValue(fake_coll["name"]),
        ParameterValue(fake_coll["dimension"]),
    )
)

sql, params = get_sql(insert_q, sysdb.parameter_format())
print("SQL generado:")
print(sql)
print("Params:", params)
print()

# Ver que schema tiene la tabla collections en ESTE cliente
conn = sqlite3.connect(os.path.join(CHROMA_DIR, "chroma.sqlite3"))
schema = conn.execute("SELECT sql FROM sqlite_master WHERE name='collections'").fetchone()
print("Schema actual:")
print(schema[0])
conn.close()
