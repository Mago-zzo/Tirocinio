import torch
from transformers import MarianMTModel, MarianTokenizer
from sentence_transformers import SentenceTransformer
from config_db import get_connection, TABLE_NAME, TRANSLATION_MODEL, EMBEDDING_MODELS

BATCH_SIZE = 32             #Aumentare se CPU o CUDA lo permette


def popola_db():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[INFO] Dispositivo di calcolo: {device.upper()}")

    # 1. Carica il traduttore neurale locale
    print(f"[INFO] Caricamento traduttore '{TRANSLATION_MODEL}'...")
    tokenizer = MarianTokenizer.from_pretrained(TRANSLATION_MODEL)          #spezza le parole in token per renderle comprensibili alla rete neurale , convertendole in numeri
    translator = MarianMTModel.from_pretrained(TRANSLATION_MODEL).to(device)# carica in RAM l'effettivo traduttore 

    # 2. Carica tutti i modelli di embedding configurati
    modelli_emb = {}
    for col_name, model_name in EMBEDDING_MODELS.items():
        print(f"[INFO] Caricamento modello '{model_name}' -> colonna '{col_name}'...")
        modelli_emb[col_name] = SentenceTransformer(model_name, device=device)

    conn = get_connection(register_vec=True)
    cur = conn.cursor()

    # Condizione dinamica per individuare righe con testo a cui manca traduzione o almeno un embedding
    condizione_null = " OR ".join(["content_eng IS NULL"] + [f"{col} IS NULL" for col in EMBEDDING_MODELS])

    cur.execute(f"""
        SELECT COUNT(*) FROM {TABLE_NAME}
        WHERE (title IS NOT NULL OR content IS NOT NULL)
          AND ({condizione_null});
    """)
    totale_da_fare = cur.fetchone()[0]
    print(f"[INFO] Recensioni da elaborare: {totale_da_fare}")

    processate = 0
    while True:
        cur.execute(f"""
            SELECT id, language, title, content, content_eng
            FROM {TABLE_NAME}
            WHERE (title IS NOT NULL OR content IS NOT NULL)
              AND ({condizione_null})
            ORDER BY id
            LIMIT %s;
        """, (BATCH_SIZE,))
        rows = cur.fetchall()
        conn.commit()

        if not rows:
            break

        ids = []
        testi_en = [None] * len(rows)
        indici_da_tradurre = []
        testi_da_tradurre = []

        for idx, (rec_id, lang, title, content, existing_en) in enumerate(rows):
            ids.append(rec_id)

            # Caso 1: già tradotto in precedenza nel DB
            if existing_en and existing_en.strip():
                testi_en[idx] = existing_en.strip()
            else:
                testo_unito = f"{title or ''} - {content or ''}".strip(" -")
                # Caso 2: recensione già nativa in inglese
                if lang and lang.strip().upper() == "EN":
                    testi_en[idx] = testo_unito
                # Caso 3: recensione in altra lingua da tradurre
                else:
                    indici_da_tradurre.append(idx)
                    testi_da_tradurre.append(testo_unito)

        # Traduzione batch solo delle frasi che ne hanno bisogno
        if testi_da_tradurre:
            encoded = tokenizer(
                testi_da_tradurre,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=512
            ).to(device)
            with torch.no_grad():
                generated = translator.generate(**encoded)
            tradotte = tokenizer.batch_decode(generated, skip_special_tokens=True)

            for pos, testo_tr in zip(indici_da_tradurre, tradotte):
                testi_en[pos] = testo_tr

        # Calcolo embeddings per ogni modello configurato
        vettori_batch = {}
        for col_name, model in modelli_emb.items():
            vettori_batch[col_name] = model.encode(
                testi_en,
                batch_size=BATCH_SIZE,
                convert_to_numpy=True,
                normalize_embeddings=True
            )

        # Aggiornamento su PostgreSQL
        colonne_set = ", ".join(["content_eng = %s"] + [f"{col} = %s" for col in EMBEDDING_MODELS])
        query_update = f"UPDATE {TABLE_NAME} SET {colonne_set} WHERE id = %s;"

        for idx, rec_id in enumerate(ids):
            valori = [testi_en[idx]] + [vettori_batch[col][idx] for col in EMBEDDING_MODELS] + [rec_id]
            cur.execute(query_update, valori)

        conn.commit()
        processate += len(rows)
        print(f"   -> Elaborate e salvate su DB: {processate}/{totale_da_fare}")

    print("[OK] Elaborazione completata: traduzioni ed embeddings salvati su PostgreSQL.")
    cur.close()
    conn.close()


if __name__ == "__main__":
    popola_db()