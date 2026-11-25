# CWRU: distillazione entropy4 sotto shift

Branch `cwru-drift-ladder`. Applica le regole entropy4 di `kd_agentic_ai/rules.py`, invariate, alla
diagnosi dei guasti dei cuscinetti su CWRU con una CNN 1D scalata in larghezza, e misura quanto
recupera ogni gradino di adattamento dopo uno shift. Il resto del repository (CIFAR-10,
EfficientNet) non è toccato.

## Da dove cominciare a leggere

| File | Cosa contiene |
|---|---|
| `pilot-config.toml` | Tutte le scelte sperimentali: dati, coppie di shift, varianti, criteri, costi misurati |
| `pilot.py` | Dati, reti, distillazione entropy4, gradini di adattamento, campagna. Le regole si chiamano in `entropy4_select`; la distillazione sul target è `adapt_teacher` più `distill_on_target` |
| `analyze.py` | Tabelle e test della campagna, con i criteri fissati prima dei risultati |
| `extra.py`, `datasets/` | Paderborn e HUST al posto di CWRU (`PILOT_DATASET=paderborn` o `hust`), con `pilot.py` invariato |
| `rung4.py`, `rung4x.py`, `rung4_prompt.md` | Spazio delle ricette del gateway, baseline a pari tentativi, pianificatore LLM |
| `udtl.py` | Metodi del benchmark UDTL (MK-MMD, JMMD, CORAL, DANN) sul gateway, come concorrenti |
| `multi.py` | Sequenza di condizioni operative: il nodo insegue la corrente, il gateway le ricorda tutte |
| `skew.py` | Finestre target non bilanciate fra le classi |
| `labelshift.py`, `labelshift_stats.py` | Classi sbilanciate (Wu et al., NeurIPS 2021) sopra i cambi di modalità operativa, e relativi test |
| `policy_knn.py` | Prova di policy per somiglianza: esito negativo, resta come script di analisi |
| `cluster/` | Immagine Apptainer e job Slurm: un task in un container |

Ogni script ha in testa una descrizione di cosa misura e come si lancia.

## Gli interventi dopo uno shift

Il sorgente è il regime di addestramento con le sue etichette; il target è il regime nuovo, di cui il
nodo raccoglie 64 finestre.

| Intervento | Dove | Pesi addestrati | Etichette target | Dati sorgente | Nel codice |
|---|---|---|---|---|---|
| Riallineamento (gradino 1) | Nodo | Nessuno: solo media e scala di ogni canale dopo ogni convoluzione | No | No | `Folded.recal_every_conv` |
| Ritocco (gradino 2) | Nodo | Ultimo layer, dopo il riallineamento | K per classe | No | `Folded.retrain_head` |
| Gateway con entropy4 (gradino 3) | Gateway | Tutti: teacher riallineato e rifinito sulle etichette, student distillato con le regole | K per classe | No | `adapt_teacher`, `entropy4_select`, `distill_on_target` |
| Gateway con entropy4 e sorgente | Gateway | Tutti, con finestre sorgente etichettate in ogni batch | K per classe | Sì | `labelshift.distill_src` |
| Riaddestramento col sorgente | Gateway | Tutti, cross-entropy su sorgente ed etichette target, senza teacher | K per classe | Sì | `udtl.adapt(..., "none", ...)` |

## Classi sbilanciate sopra i cambi di modalità (`labelshift.py`)

Macro-F1 in percentuale su un test con tutte le classi; student α = 0,5 distillato, FP32, K = 5,
10 seed, media dei tre andamenti (costante, graduale, periodico). Una classe è dominante nelle 64
finestre, le altre si dividono il resto.

| Dataset | Evento | Dominante | Nessun intervento | Riallineamento | Ritocco | Entropy4 | Entropy4 e sorgente | Riaddestramento col sorgente |
|---|---|---|---|---|---|---|---|---|
| CWRU | nessuno | 55% | 99,4 | 97,4 | 98,5 | 98,1 | 98,8 | 99,9 |
| CWRU | nessuno | 85% | 99,4 | 87,9 | 97,1 | 96,2 | 97,5 | 99,9 |
| CWRU | cambio di carico | 55% | 93,3 | 92,6 | 96,7 | 95,3 | 94,7 | 97,6 |
| CWRU | cambio di carico | 85% | 93,3 | 76,8 | 94,2 | 93,1 | 94,3 | 96,8 |
| HUST | nessuno | 55% | 95,0 | 87,1 | 92,4 | 91,2 | 94,7 | 96,4 |
| HUST | nessuno | 85% | 95,0 | 68,3 | 86,5 | 87,2 | 94,6 | 96,0 |
| HUST | cambio di carico | 55% | 84,6 | 79,8 | 87,1 | 85,6 | 87,9 | 88,7 |
| HUST | cambio di carico | 85% | 84,6 | 62,0 | 81,6 | 81,6 | 88,0 | 87,8 |
| Paderborn | nessuno | 55% | 95,1 | 91,6 | 91,0 | 91,1 | 93,8 | 94,5 |
| Paderborn | nessuno | 85% | 95,1 | 79,0 | 90,0 | 88,8 | 93,7 | 94,6 |
| Paderborn | cambio di modalità | 55% | 66,4 | 80,1 | 79,1 | 80,3 | 75,0 | 74,6 |
| Paderborn | cambio di modalità | 85% | 66,4 | 70,9 | 78,6 | 79,0 | 75,2 | 75,0 |

Limiti: i cambi di carico di CWRU e HUST sono shift deboli; l'85% è una scelta nostra (il lavoro di
riferimento usa il 55% su dieci classi); entropy4 con sorgente fa 60 passi e il riaddestramento 200.
I test (Wilcoxon appaiato, Holm su 96 confronti) escono da `labelshift_stats.py`.

## Uso

Dalla radice del repository, con `torch`, `numpy` e `scipy` installati (non serve `torchvision`):

```bash
python3 cwru/cwru_download.py data/CWRU_full   # 161 file dal sito della Case Western, 688 MB
python3 cwru/pilot.py smoke                    # giro minimo, circa 2 minuti
python3 cwru/pilot.py search                   # ricerca JSA di confronto e griglia di controllo
python3 cwru/pilot.py run                      # tutte le varianti, coppie e seed
python3 cwru/pilot.py check                    # completezza, senza leggere gli effetti
python3 cwru/analyze.py runs/cwru/pilot-<hash> # tabelle con i criteri fissati in anticipo
```

I dati si possono tenere altrove con `CWRU_ROOT=/percorso`. Le uscite vanno in
`runs/cwru/pilot-<hash>/`; l'hash copre `pilot-config.toml`, `pilot.py` e `rules.py`.

## Cosa cambia rispetto al caso CIFAR-10

- **Classi:** 4 (sano, inner race, sfera, outer race), passate alle regole come parametro.
- **Teacher e student:** stessa CNN 1D a quattro convoluzioni; il teacher ha larghezza α = 1, gli
  student α = 0.5 e 0.25. Il rapporto di capacità è il rapporto fra i parametri, come nelle regole.
- **Selezione:** β e temperatura si calcolano una volta dai logit del teacher sulla validazione del
  regime sorgente, per ogni seed.
- **Confronto:** con `compare_with_search = true` lo stesso student si addestra anche con gli
  iperparametri trovati dalla ricerca del flusso JSA 2026 (sonda a tre entropie e raffinamento
  3 × 3), e su un caso si esegue la griglia completa.

Tutte le scelte sperimentali (regimi, coppie di shift, varianti, criteri) stanno in
`pilot-config.toml`: per cambiarne una si modifica quel file.
