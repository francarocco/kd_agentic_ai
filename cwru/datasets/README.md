# Dataset aggiuntivi: HUST di Hanoi e Paderborn

Lettori per i due dataset che affiancano CWRU. Stato al 21 novembre 2026: HUST è scaricato e
verificato sul cluster; Paderborn è sul cluster dal 22 novembre 2026 in `~/iotj/data/Paderborn_zenodo15845309/` (archivi
e cartella `files/` con i `.mat`), preso dalla copia di terzi su Zenodo (record 15845309, van den
Hoogen 2025, hash MD5 verificati) perché il server ufficiale rispondeva ancora 503. La copia ha 31
cuscinetti su 32 (manca KA08) e dichiara CC BY 4.0, mentre l'originale è CC BY-NC 4.0: per il paper
vale la licenza dell'originale. `paderborn.py --check` passa sui file veri: 2480 misure, 80 per
cuscinetto, 4 regimi, nessun file illeggibile.

**Consolidamento del 22 novembre 2026.** La copia su Kaggle `dippatel03/paderborn-db` (versione 1) ha
tutte e 32 le cartelle. Confronto fatto sul cluster senza scaricarla intera, leggendo l'indice dello
zip con richieste parziali: i 2542 file comuni alle due copie (2480 `.mat` e 62 fra PDF e altro)
hanno stessa dimensione e stesso CRC32. Da Kaggle e' stata estratta solo `KA08` (82 file, CRC32
verificato). La radice da usare e' `~/iotj/data/Paderborn/`: 32 cartelle, hard link verso le due
copie, con `PROVENIENZA.txt`. `paderborn.py --check` sulla radice consolidata: 2560 misure, 32
cuscinetti (6 sani, 12 artificiali, 14 reali), 20 misure per cuscinetto e regime; un solo file
illeggibile, `N15_M01_F10_KA08_2`, quello gia' segnalato dalla scheda dpmhm. Le misure vanno da
249 940 a 299 038 campioni: a 12,8 kHz la piu' corta da' 48 finestre da 1024. Kaggle dichiara CC0,
che non e' la licenza degli autori: vale sempre CC BY-NC 4.0.

## File

| File | Cosa fa |
|---|---|
| `download.py` | Scarica HUST da Mendeley Data con verifica sha256; per Paderborn scarica i 32 archivi `.rar` (ramo mai eseguito con successo) |
| `hust.py` | `manifest(root)`, `signal(row)`, `resample(x, fs_in, fs_out)`, `--check` |
| `paderborn.py` | Le stesse funzioni per Paderborn. Non provato sui dati veri |

I lettori usano solo numpy e scipy. Nessuno dei due divide i dati: il manifest ha una riga per
registrazione con `recording_id`, `bearing_id` (cuscinetto fisico), `label`, `condition`, `path`,
`fs`, `n_samples` e i campi propri del dataset, e gli split per cuscinetto o per regime si fanno a
valle. `signal(row)` restituisce la vibrazione in float32 alla frequenza originale.

## HUST di Hanoi

- Fonte: Mendeley Data, DOI 10.17632/cbv7jyx4p9.3 (versione 3 del 13 agosto 2023), cartella
  "HUST bearing dataset". Articolo: Thuan e Hong, BMC Research Notes 16:138, 2023.
- Licenza: CC BY 4.0, letta dai metadati dell'API di Mendeley.
- Scaricato il 21 novembre 2026 in `~/iotj/data/HUST` sul cluster, con `SHA256SUMS`. Gli hash
  coincidono con quelli dichiarati da Mendeley per tutti i 99 file.
- Dimensione: 671 376 042 byte (641 MiB su disco).

Fatti verificati sui file:

| Voce | Valore |
|---|---|
| File | 99 `.mat`, tutti leggibili con `scipy.io.loadmat` |
| Classi | N, I, O, IO, OB con 15 file; B e IB con 12 (mancano per il 6204) |
| Modelli | 6204 (15 file), 6205–6208 (21 ciascuno) |
| Carichi | 0, 200, 400 W: 33 file ciascuno |
| Cuscinetti fisici | 33 coppie modello-difetto, 3 registrazioni ciascuna (una per carico) |
| Variabile del segnale | `data`, double, forma (n, 1) |
| Altre variabili | `fs` in tutti i file; `rpm` e `ru` in 46 file; `ru_raw` in 52; `OB400` ha solo `data` e `fs` |
| Campioni per file | 512 000 in 81 file, 512 001 in 8, diverso negli altri 10 |
| Variabile `fs` | frequenza dell'albero: 24,73–24,96 Hz a 0 W, 22,89–24,42 Hz a 200 W, 22,53–23,24 Hz a 400 W |

I dieci file di lunghezza diversa: `B602` 319 211, `B604` 382 456, `B800` 338 322, `B802` 389 691,
`B804` 209 000, `IB600` 562 001, `OB400` 465 242, `OB402` 121 082, `OB404` 283 728, `OB804` 256 000
campioni. A 51,2 kHz il più corto dura 2,36 secondi, cioè 29 finestre da 1024 campioni a 12,8 kHz.
Cinque dei dieci sono della classe B, che ha già solo 12 file.

Non verificato: la frequenza di campionamento di 51 200 Hz viene dall'articolo, nei file non c'è.
Il significato di `rpm`, `ru` e `ru_raw` non è documentato e il lettore non li usa. La velocità
dell'albero scende di circa l'8% fra 0 e 400 W, quindi lo shift di carico porta con sé uno shift di
velocità.

## Paderborn

- Fonte ufficiale: `https://groups.uni-paderborn.de/kat/BearingDataCenter/`, un archivio `.rar`
  per cuscinetto. Articolo: Lessmeier et al., PHME 2016. Licenza degli autori: CC BY-NC 4.0.
- Il 21 novembre 2026 il server ha risposto 503 a tutte le richieste, dal Mac e dal cluster, sia
  sull'indice sia su `K001.rar`. La pagina "Data Sets and Download" rimanda solo a quell'indirizzo.
- Il mirror su Zenodo (record 15845309) è di terzi, dichiara una licenza diversa e nell'elenco
  letto manca KA08: non è stato usato.
- Sul cluster non c'è modo di estrarre i RAR: `unrar`, `7z`, `7za`, `7zz`, `bsdtar` e `unar`
  mancano sia sul frontend sia nell'immagine `iotj-0.1.sif`, e Python non ha `rarfile` né
  `libarchive`. Serve un binario statico di 7-Zip o `unrar` in `~/iotj`, oppure un'immagine nuova.

`paderborn.py` assume una cartella per cuscinetto con i file `N15_M07_F10_K001_1.mat`, e dentro
ogni file uno struct col nome del file il cui campo `Y` elenca i canali; la vibrazione è il canale
di nome `vibration_1`. Questa struttura viene da fonti secondarie. Il percorso di codice è stato
provato solo su un `.mat` sintetico costruito con la stessa struttura, il che non dice nulla sui
file veri. `n_samples` nel manifest è `None`: la lunghezza vera si conosce aprendo il file. I tre
cuscinetti KB hanno etichetta `OR+IR`. Il controllo si aspetta 2560 misure, 32 cuscinetti, 20
misure per cuscinetto e regime, e tollera un solo file illeggibile, `N15_M01_F10_KA08_2`.

## Frequenza di lavoro

`resample` accetta qualsiasi coppia di frequenze; la scelta resta aperta.

| | 12 800 Hz | 12 000 Hz |
|---|---|---|
| HUST (51 200 Hz) | decimazione intera per 4 | rapporto 15/64 |
| Paderborn (64 000 Hz) | decimazione intera per 5 | rapporto 3/16 |
| Finestra da 1024 campioni | 80 ms | 85,33 ms, come CWRU |
| Finestre in un file HUST da 10 s | 125 | 117 |

A 12,8 kHz il filtro è una semplice decimazione, riproducibile su un nodo, ma la finestra copre 80
ms e la sezione `[energy]` del pilota assume 85,33 ms. A 12 kHz la base dei tempi coincide con
CWRU e un modello addestrato lì vede la stessa banda (0–6 kHz); in cambio serve un ricampionamento
razionale, con interpolazione per 15 o per 3 prima del filtro.

## Controlli

Sul cluster, da `~/iotj`, su un nodo di calcolo:

```
srun -p ingnormal --gres=gpu:0 --mem=16G --cpus-per-task=4 --time=02:00:00 bash -c '
  A=$(command -v apptainer || echo $HOME/rvfl/apptainer/bin/apptainer)
  $A exec --bind $HOME/iotj:$HOME/iotj --pwd $HOME/iotj/kd_agentic_ai images/iotj-0.1.sif \
    python3 -I cwru/datasets/hust.py --check $HOME/iotj/data/HUST'
```

Per Paderborn lo stesso comando con `paderborn.py` e `$HOME/iotj/data/Paderborn`, dopo lo
scaricamento (`python3 -I cwru/datasets/download.py paderborn data/Paderborn/rar`) e l'estrazione.

Uscita del controllo HUST del 21 novembre 2026:

```
label {'B': 12, 'I': 15, 'IB': 12, 'IO': 15, 'N': 15, 'O': 15, 'OB': 15}
bearing_model {6204: 15, 6205: 21, 6206: 21, 6207: 21, 6208: 21}
condition {'0W': 33, '200W': 33, '400W': 33}
n_samples {121082: 1, 209000: 1, 256000: 1, 283728: 1, 319211: 1, 338322: 1, 382456: 1, 389691: 1, 465242: 1, 512000: 81, 512001: 8, 562001: 1}
cuscinetti 33 registrazioni per cuscinetto {3}
file non da 10 s {'B602': 319211, 'B604': 382456, 'B800': 338322, 'B802': 389691, 'B804': 209000, 'IB600': 562001, 'OB400': 465242, 'OB402': 121082, 'OB404': 283728, 'OB804': 256000}
variabili per file -> file {'data fs rpm ru': 46, 'data fs ru_raw': 52, 'data fs': 1}
variabile fs (Hz dell'albero) per carico: min, media, max {'0W': (24.73, 24.85, 24.96), '200W': (22.89, 24.11, 24.42), '400W': (22.53, 22.9, 23.24)}
file illeggibili []
ricampionamento B500 512000 -> 128000 a 12800, 120000 a 12000
OK: 99 registrazioni, 33 cuscinetti, 3 carichi
```
