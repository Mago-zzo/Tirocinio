#istallazione dipendenze config + traduzione_embedding: python -m pip install -r requirements_python.txt

# Installazione dipendenze: python -m pip install -r requirements_python.txt

import importlib.metadata
import importlib.util
import sys

# Mappa: nome modulo in 'import' -> (pacchetto pip suggerito, nomi metadata accettati)
DIPENDENZE_PYTHON = {
    "psycopg2": ("psycopg2-binary", ("psycopg2-binary", "psycopg2")),
    "pgvector": ("pgvector", ("pgvector",)),
    "numpy": ("numpy", ("numpy",)),
    "torch": ("torch", ("torch",)),
    "transformers": ("transformers", ("transformers",)),
    "sentence_transformers": ("sentence-transformers", ("sentence-transformers",)),
    "sentencepiece": ("sentencepiece", ("sentencepiece",)),
}


def _trova_versione_installata(nomi_pacchetto):
    for nome in nomi_pacchetto:
        try:
            return importlib.metadata.version(nome)
        except importlib.metadata.PackageNotFoundError:
            continue
    return None


def verifica_pacchetti_python():
    print("=== 1. VERIFICA PACCHETTI PYTHON ===")
    print(f"[INFO] Interprete Python in uso: {sys.executable}\n")
    mancanti = []

    for modulo, (pacchetto_pip, nomi_meta) in DIPENDENZE_PYTHON.items():
        versione = _trova_versione_installata(nomi_meta)
        spec = importlib.util.find_spec(modulo)

        if versione is not None and spec is not None and spec.origin is not None:
            print(f"  [OK]      {pacchetto_pip} ({versione})")
        else:
            print(f"  [MANCA]   {pacchetto_pip}")
            if spec is not None and versione is None:
                posizione = spec.origin or list(spec.submodule_search_locations or [])
                print(f"            [NOTA] Trovato residuo o cartella omonima senza metadati pip: {posizione}")
            mancanti.append(pacchetto_pip)

    if mancanti:
        print("\n[ATTENZIONE] Installa i pacchetti mancanti con:")
        print(f"  python -m pip install {' '.join(mancanti)}")
        return False

    # 1° lato di pgvector: verifica import reale del modulo usato da config_db.py
    try:
        import pgvector
        from pgvector.psycopg2 import register_vector  # noqa: F401
        print(f"\n[OK] Modulo Python 'pgvector.psycopg2' pronto ({pgvector.__file__})")
    except Exception as e:
        print(f"\n[ERRORE] Pacchetto Python 'pgvector' presente ma non utilizzabile: {e}")
        return False

    # Info utile su CPU / GPU disponibile per PyTorch
    try:
        import torch
        device = f"GPU ({torch.cuda.get_device_name(0)})" if torch.cuda.is_available() else "CPU"
        print(f"[INFO] PyTorch pronto. Dispositivo rilevato: {device}")
    except Exception as e:
        print(f"[ERRORE] PyTorch presente ma non importabile: {e}")
        return False

    return True


def verifica_database_e_pgvector():
    print("\n=== 2. VERIFICA CONNESSIONE DB E PGVECTOR ===")
    try:
        from config_db import get_connection, TABLE_NAME, EMBEDDING_MODELS
        from pgvector.psycopg2 import register_vector
    except Exception as e:
        print(f"  [ERRORE] Impossibile importare config_db.py / pgvector: {e}")
        return False

    conn = None
    cur = None
    try:
        # Si connette prima con register_vec=False per poter diagnosticare eventuali mancanze
        conn = get_connection(register_vec=False)
        cur = conn.cursor()
        print("  [OK] Connessione a PostgreSQL riuscita.")

        # 2° lato di pgvector: estensione sul server e attivazione nel database
        cur.execute("SELECT extversion FROM pg_extension WHERE extname = 'vector';")
        row = cur.fetchone()
        pgvector_ok = bool(row)
        binding_ok = False

        if pgvector_ok:
            print(f"  [OK] Estensione PostgreSQL 'vector' abilitata (versione {row[0]}).")
            try:
                register_vector(conn)
                binding_ok = True
                print("  [OK] Collegamento attivo Python <-> PostgreSQL (register_vector) riuscito.")
            except Exception as e:
                conn.rollback()
                print(f"  [ERRORE] register_vector(conn) fallito: {e}")
        else:
            cur.execute("SELECT default_version FROM pg_available_extensions WHERE name = 'vector';")
            avail = cur.fetchone()
            if avail:
                print(f"  [MANCA] Estensione 'vector' installata sul server (v{avail[0]}), ma NON abilitata in questo DB.")
                print("          Esegui su PostgreSQL: CREATE EXTENSION IF NOT EXISTS vector;")
            else:
                print("  [MANCA] Estensione 'vector' NON installata sul server PostgreSQL.")
                print("          Va installata sul server/container DB prima di eseguire CREATE EXTENSION.")

        # Verifica esclusivamente content_eng e i due vettori configurati
        colonne_richieste = ["content_eng"] + list(EMBEDDING_MODELS.keys())
        cur.execute("""
            SELECT column_name
            FROM information_schema.columns
            WHERE table_schema = current_schema()
              AND table_name = %s;
        """, (TABLE_NAME,))
        colonne_presenti = {r[0] for r in cur.fetchall()}

        mancanti = []
        for col in colonne_richieste:
            if col in colonne_presenti:
                print(f"  [OK]    colonna '{col}'")
            else:
                print(f"  [MANCA] colonna '{col}'")
                mancanti.append(col)

        colonne_ok = (len(mancanti) == 0)
        return pgvector_ok and binding_ok and colonne_ok
    except Exception as e:
        print(f"  [ERRORE] Problema nella connessione al DB: {e}")
        return False
    finally:
        if cur is not None:
            cur.close()
        if conn is not None:
            conn.close()


if __name__ == "__main__":
    ok_py = verifica_pacchetti_python()
    if ok_py:
        ok_db = verifica_database_e_pgvector()
        if not ok_db:
            sys.exit(1)
    else:
        print("\n[INFO] Completa prima l'installazione dei pacchetti Python, poi riesegui questo script.")
        sys.exit(1)