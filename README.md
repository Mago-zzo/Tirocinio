Prima di eseguire elabora_embeddings.py si dovrebbero seguire/verificare questi passaggi:

*1) Installare le dipendenze Python nell'ambiente attivo (es. Conda o venv, consigliato Python 3.10/3.11):
        
        python -m pip install -r requirements_python.txt
   
   (Se è presente una GPU NVIDIA, può convenire installare prima la build di PyTorch compatibile con CUDA.)

*2) Installare l'estensione pgvector sul server PostgreSQL (se non già presente).



*3) Abilitare pgvector sul database e aggiungere le 3 colonne di output (sostituendo nome_tabella con il nome reale della tabella):

       CREATE EXTENSION IF NOT EXISTS vector;

       ALTER TABLE nome_tabella
       ADD COLUMN IF NOT EXISTS content_eng TEXT,
       ADD COLUMN IF NOT EXISTS emb_minilm vector(384),
       ADD COLUMN IF NOT EXISTS emb_mpnet vector(768);



   Nota: lo script richiede che nella tabella siano presenti le colonne di input id, language, title e content (in caso di nomi diversi basta segnalarlo o aggiornarli nelle query di elabora_embeddings.py). Le altre colonne già presenti (es. topic, sentiment) non vengono lette né modificate.



*4) Configurare config_db.py inserendo i parametri di connessione al database (dbname, user, password, host, port) e il valore di TABLE_NAME.



*5) Verificare ambiente, connessione e colonne con:
     verifica_dipendenze.py

Note utili:
*Al primo avvio è necessaria connessione internet per scaricare i modelli pre-addestrati (Helsinki-NLP/opus-mt-mul-en, all-MiniLM-L6-v2 e all-mpnet-base-v2).
*L'elaborazione è incrementale (batch da 32 righe modificabile nel codice): in caso di interruzione, rilanciando lo script riparte dalle righe con campi ancora NULL.
*Eventuali indici HNSW (idx_hnsw_minilm, idx_hnsw_mpnet) convengono essere creati solo al termine dell'elaborazione.
