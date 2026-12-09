# Registro delle decisioni

Cosa abbiamo deciso, perché e con quali dati. Una voce per decisione, in ordine cronologico, con il task
di `PLAN.md`, chi ha deciso e i commit. I numeri completi restano in `PLAN.md`; qui c'è il ragionamento,
comprese le alternative scartate e i punti in cui un agente si è discostato da quanto concordato.

Il registro parte da `T4.5`: il lavoro precedente è raccontato in `docs/stato_agente_rl.md`.

Per aggiungere una voce: titolo `D<n>. <decisione>`, poi una riga con data, task, chi ha deciso e
commit, poi **Contesto**, **Decisione e motivo**, **Esito** (o **Stato**, se è ancora aperta).

---

## D1. Confermare su seed nuovi la ricerca solo per Eyrie e Vagabond

08/12/2026 · `T4.5` · deciso da Pietro ("fai il passo 0") · `c79197c`

**Contesto.** La ricerca 1-ply (rollout giocati da TuberAi) era stata attivata solo per Eyrie e
Vagabond perché sul seed 10000 era la combinazione migliore: 73,4% `did_win`.

**Decisione e motivo.** Rimisurarla su seed che non avevano guidato la scelta (20000). Una
combinazione scelta sugli stessi dati su cui la si misura sembra migliore di quanto è; prima di
costruirci sopra va confermata altrove.

**Esito.** 71,4% (274/384), −2,1 punti, z −0,65: rientra nel rumore e nell'effetto della selezione.
Il risultato regge.

## D2. Ricerca B: la rete nel nostro seggio e la testa di valore nella foglia

08/12/2026 · `T4.5` · ordine B → A → C deciso da Pietro, forma di B proposta da Claude ·
`919dcf5`, `5b8de23`, `68a62b1`

**Contesto.** Nella ricerca 1-ply, dopo ogni mossa candidata il resto della partita lo giocava
TuberAi anche al posto nostro: la ricerca valutava le mosse come se poi giocasse TuberAi, non la
nostra rete.

**Decisione e motivo.** Nei rollout il nostro seggio lo gioca la rete, e il rollout si ferma alla
nostra prima decisione del turno successivo, dove la testa di valore stima la quota di vittoria
(`win_share(V + Φ)`). Fermarsi presto toglie il rumore di giocare fino in fondo. Prima di fidarmi
della testa di valore ne ho misurato la calibrazione: informativa ma pessimista (stima media 0,63
contro esito 0,74). Pesa poco perché la ricerca confronta le candidate sugli stessi mondi, quindi
conta la differenza fra le stime, non il loro livello. Le foglie di B sono molto meno rumorose di
quelle della 1-ply (scarto p90 fra candidate 0,024 contro 0,116), quindi il margine per cambiare la
mossa della rete è sceso da 0,10 a 0,05.

**Esito.** Contro 3 TuberAi Hard (256 partite appaiate): rete 64,5%, 1-ply 72,7%, B 80,5%. Dal vivo
nel gioco ufficiale: 80,7% `did_win` contro 66,4% della rete sola, 1 stallo, 0 differenze.

## D3. Misurare il criterio con una scala Elo a tavoli misti

08/12/2026 · `T4.5` · deciso da Claude · `9c0fcd7`

**Contesto.** Il criterio di `T4.5` chiede l'Elo di più livelli (3 livelli a ≥ 200 punti, Esperto ≥
rete + 150). "Un agente contro 3 copie dello stesso avversario" dà un confronto a coppie, non una
scala comune.

**Decisione e motivo.** `rl/levels.py`: tavoli da 4 con giocatori diversi presi da un gruppo,
fazioni, ordine di turno e personaggio del Vagabondo bilanciati, Elo stimato con Bradley–Terry sulle
coppie vincitore–sconfitto, TuberAi Hard a 0, intervalli bootstrap sulle partite.

**Esito.** Con B come Esperto, Esperto − rete +67 [+31, +105], molto meno dei +16 punti contro
TuberAi. Diagnosi: nei rollout di B gli avversari li gioca TuberAi, mentre ai tavoli misti molti
avversari sono reti. La ricerca simula avversari sbagliati.

## D4. Scartare l'opzione A (la rete gioca fino alla fine)

08/12/2026 · `T4.5` · provata su indicazione di Pietro, scartata da Claude sui dati

**Esito.** A tavoli misti (252 partite): A − rete +12 [−45, +69], A − B −65 [−119, −12]. Giocare
fino in fondo aggiunge rumore senza informazione utile.

## D5. C1, la rete come modello degli avversari, prima di C

08/12/2026 · `T4.5` · deciso da Claude, fuori dal piano concordato · `07adb45`

**Contesto.** D3 indicava il modello degli avversari come limite di B.

**Decisione e motivo.** Prima di C ho provato la variante più economica che affronta quel limite:
B con la rete anche al posto degli avversari nei rollout (`--search-opponent-policy net`). Costava
un'opzione in più su B, mentre C (IS-MCTS) è molto più lavoro e non cambia il modello degli
avversari.

**Esito.** Contro 3 copie della rete (256 partite appaiate): rete 28,9%, B 33,6% (non
significativo), C1 45,3% (+16,4 punti, z 4,4). Costo circa 4 volte B.

## D6. C (IS-MCTS) implementato ma non portato ai tavoli

08/12/2026 · `T4.5` · C chiesto da Pietro, stop deciso da Claude sui dati · `221d8ef`, `3efd7e8`,
`ce4fcea`

**Esito.** Su 47 stati reali non ha mai cambiato la mossa della rete (B la cambia nel 9% dei casi),
con `c_puct` da 0,25 a 4 e anche dopo due correzioni (rollout su ogni foglia, quota minima di prior
alle alternative). Cause: la politica è quasi deterministica (prior mediano della sua mossa 1,00),
le alternative ricevono 1–2 visite per lotto e, senza numeri casuali comuni, il valore di
un'alternativa oscilla di ±0,04, più degli scarti da trovare (0,02–0,05). B quegli scarti li trova
perché confronta le candidate sugli stessi mondi. Il codice resta in `rl/ismcts.py` con i suoi test;
il supporto in `rl/levels.py` l'ho tolto perché senza uso era codice morto.

## D7. Intermedio a temperatura 4 invece di 2

08/12/2026 · `T4.5` · deciso da Claude · registrato in `4d637ff`

**Contesto.** Nella scala con B, l'Intermedio (`it00250` a T=2) stava a 185 punti dall'Esperto,
sotto i 200 del criterio.

**Decisione e motivo.** I livelli Base e Intermedio sono per definizione checkpoint più temperatura
(`PLAN.md`, `T4.5`): la temperatura è il parametro con cui distanziarli. T=4 mette l'Intermedio a
metà strada fra Base ed Esperto.

**Esito.** Nella scala con C1: Intermedio − Base +323 [+239, +442], Esperto − Intermedio +248
[+205, +304]. I 3 livelli a ≥ 200 ci sono.

## D8. Non cambiare protocollo per far passare il criterio

09/12/2026 · `T4.5` · proposta di Claude · `4d637ff`

**Contesto.** Nella scala con C1, Esperto − rete +111 [+74, +149]: sotto 150. Altri protocolli danno
valori più alti (C1 contro 3 copie della rete circa +124, B contro 3 TuberAi circa +143–160).

**Decisione e motivo.** Tenere il protocollo dei tavoli misti. Scegliere il protocollo dopo aver
visto i risultati svuota il criterio.

**Stato.** Aperta: Pietro decide se chiudere `T4.5` accettando il valore misurato o cambiando
protocollo.

## D9. Screening notturno di C1 rafforzato

09/12/2026 · `T4.5` · deciso da Claude · risultati in `cb6eccc`

**Contesto.** Per chiudere restavano tre strade: accettare, cambiare protocollo, rafforzare C1. Le
prime due sono decisioni sul criterio; la terza è lavoro tecnico, e la macchina era ferma.

**Decisione e motivo.** 64 mondi invece di 32 (stime meno rumorose), quindi margine 0,01, e cambio
di mossa solo se lo scarto appaiato ha z ≥ 2, per non inseguire il rumore. Stessi seed degli altri
run contro 3 copie della rete, per un confronto partita per partita.

**Esito.** 51,6% contro 45,3% di C1: +6,2 punti, p 0,08. Tendenza, non risultato netto.

## D10. Scala a tavoli misti con C1 rafforzato nonostante p 0,08

09/12/2026 · `T4.5` · deciso da Claude, discostandosi da quanto annunciato · `cb6eccc`

**Contesto.** Avevo annunciato la scala solo se C1 rafforzato batteva C1 in modo netto, e p 0,08
non lo è.

**Decisione e motivo.** L'ho lanciata comunque: è la misura su cui si giudica il criterio, la
macchina era ferma e i file finiscono solo in `checkpoints/`. Stessi seed della scala con C1: le 108
partite senza Esperto escono identiche, quindi le 432 con l'Esperto si confrontano una per una.

**Esito.** Nessun guadagno: 59,0% contro 60,2% sulle stesse partite (−1,2 punti, p 0,70),
Esperto − rete +78 [+41, +114]. Le due scale insieme (972 partite): +96 [+62, +138] con C1, +93
[+59, +131] con C1 rafforzato. Più mondi non spostano il criterio: il limite è il modello, non il
rumore.

## D11. Rendere C1 più economico

09/12/2026 · `T4.5` · richiesta di Pietro, analisi e proposta di Claude

**Contesto.** C1 costa 1,3 s per decisione con un processo solo (B 0,3 s, la rete da sola circa
1 ms). Il profilo su 44 stati reali dice dove va il tempo: il 92% è la rete, che dentro le
simulazioni prende circa 5.100 decisioni per ricerca (circa 40 per simulazione, contro 7 in B,
perché gioca anche i turni completi dei 3 avversari) a 0,23 ms l'una; il motore Rust pesa meno del
2%. Con 7 processi in parallelo ogni ricerca rallenta di 2,1–2,3 volte, quindi la macchina rende
circa 3 volte un processo solo. In tutto C1 è costato circa 78 ore-processo (12 h 40 di macchina).

**Analisi.** 12 partite come nel confronto contro 3 copie della rete, 920 ricerche; C1 cambia la
mossa della rete nel 9,0%. Per ogni ricerca ho salvato la matrice di C1 con 64 mondi: i primi 32
danno la scelta di C1, i mondi 33–64 stimano in modo indipendente il guadagno di ogni scelta, così
le varianti si confrontano senza il vantaggio di aver scelto sugli stessi dati.

**Cosa funziona.**
- Mosse forzate: il 28,0% delle decisioni della rete dentro le simulazioni ha una sola azione
  legale. Applicarle nel motore senza chiedere alla rete dà risultati identici e circa il 28% di
  tempo in meno.
- Mondi a stadi: tutte le candidate partono con 8 mondi; un'alternativa esce quando la media del
  suo scarto appaiato con la mossa della rete, più 2 errori standard, non supera il margine; le
  altre passano a 16 e poi a 32 mondi. Costo 43% di C1, stessa scelta in 917 ricerche su 920, 99%
  del guadagno.
- Insieme: circa 0,3 del costo attuale, cioè C1 a circa 0,4 s per decisione. È una stima sui dati
  raccolti, da confermare con i tempi reali.

**Cosa non funziona.**
- Cercare solo quando la rete è incerta: la rete è sicura al 99% o più nel 63% delle ricerche, ma
  da quegli stati viene il 56% del guadagno di C1. È troppo sicura proprio dove la ricerca la
  corregge.
- 3 candidate invece di 4: costo −14%, guadagno −26% (la quarta candidata è scelta in 17 cambi su
  83).

**Decisione proposta.** Prima le mosse forzate (motore Rust, con un test che le valutazioni restino
identiche), poi i mondi a stadi (opzione nuova della ricerca, spenta di default), poi verifica della
forza contro 3 copie della rete sugli stessi seed.

**Stato.** In attesa dell'OK di Pietro, perché tocca il motore e le opzioni della ricerca. Il
confronto CPU/GPU per la rete è da fare a macchina libera.
