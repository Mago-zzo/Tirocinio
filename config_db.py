import psycopg2
from pgvector.psycopg2 import register_vector

# Parametri di connessione al database PostgreSQL     !DA MODIFICARE!
DB_CONFIG = {
    "dbname": "[DB_NAME]",
    "user": "[USER]",
    "password": "[PSW]",  
    "host": "[HOST]",
    "port": 5432
}

# Nome della tabella su cui operare             !DA MODIFICARE!
TABLE_NAME = "[TABLE_NAME]"

# Modello neurale locale per traduzione multilingua -> Inglese
TRANSLATION_MODEL = "Helsinki-NLP/opus-mt-mul-en"

# Dizionario {nome_colonna_db: nome_modello_huggingface}
EMBEDDING_MODELS = {
    "emb_minilm": "all-MiniLM-L6-v2",    # 384 dimensioni
    "emb_mpnet": "all-mpnet-base-v2"     # 768 dimensioni
}


def get_connection(register_vec: bool = True):
    """Apre una connessione a PostgreSQL e registra il supporto pgvector."""
    conn = psycopg2.connect(**DB_CONFIG)
    if register_vec:
        register_vector(conn)
    return conn