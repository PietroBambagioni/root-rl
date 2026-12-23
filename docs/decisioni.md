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
avversari sono reti. La ricerca simula avversari sbagliati. Il calendario dei tavoli aveva un
difetto che falsa le differenze fra giocatori di questa e delle scale successive: vedi D12.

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
perché confronta le candidate sugli stessi mondi. Il codice è stato poi rimosso: vedi D13.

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

09/12/2026 · `T4.5` · proposta di Claude; misura e chiusura decise da Pietro · `4d637ff`

**Contesto.** Nella scala con C1, Esperto − rete +111 [+74, +149]: sotto 150. Altri protocolli danno
valori più alti (C1 contro 3 copie della rete circa +124, B contro 3 TuberAi circa +143–160).

**Decisione e motivo.** Tenere il protocollo dei tavoli misti. Scegliere il protocollo dopo aver
visto i risultati svuota il criterio.

**Esito.** Scala nuova (`ladder_c1_stadi`, 720 partite, seed 370000): Esperto − rete +84 [+49,
+119] nell'Elo con effetto fazione (BT +75 [+39, +108]), sotto 150 anche al limite superiore
dell'intervallo. La prima metà del criterio regge: Intermedio − Base +308 [+230, +437], Esperto −
Intermedio +303 [+261, +353]. Nei 432 tavoli in cui siedono entrambi vince 242 volte Esperto e 145
la rete.

**Stato.** Chiusa. Misura decisa da Pietro il 09/12 ("1, Elo con effetto fazione sulla scala
nuova"), a scala nuova in corso (462 partite su 720, log senza Elo): il criterio si giudica su
Esperto − rete nell'Elo con effetto fazione (D16) della scala a tavoli misti con il calendario
corretto (`ladder_c1_stadi`, Esperto = C1 con `prune_z=2`), non sul valore 1 contro 3. Visti i
risultati, Pietro ha chiuso `T4.5` annotando lo scarto ("1, chiudi annotando lo scarto"): il
criterio resta com'è, e lo scarto con la sua causa probabile è scritto nella riga di `T4.5` in
`PLAN.md`. Alternativa scartata: tenere aperto il task per dare alla ricerca un altro modello degli
avversari. È lavoro nuovo, rischierebbe di tarare la ricerca su questa scala di bot, e il suo
bersaglio vero sono gli avversari della partita reale (M6). Per ora non c'è un task.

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
- La rete su GPU (MPS) invece che su CPU: con lotti da 128 decisioni o più è 2–4 volte più veloce,
  ma dentro una ricerca i lotti sono da 20–90 decisioni (meno ancora con i mondi a stadi), dove il
  vantaggio è al massimo 1,5 volte e con 8 decisioni la GPU è più lenta. Converrebbe solo valutando
  insieme le ricerche di più partite nello stesso processo, che è un cambio più grande.

**Decisione.** Prima le mosse forzate (motore Rust, con un test che le valutazioni restino
identiche), poi i mondi a stadi (opzione nuova della ricerca, spenta di default). Fatto dopo la
seconda revisione esterna, che consiglia l'ordine D11 → D16 → scala nuova.

**Esito.**

- Mosse forzate (`b6819e9`): il lotto applica da sé le decisioni con una sola azione legale, anche
  degli avversari, ma solo dopo il controllo della foglia. Sulle 24 matrici di C1 di prova i valori
  sono identici bit per bit e la ricerca passa da 0,85 a 0,67 s.
- Mondi a stadi (`prune_z=2`, `e97369f`): i mondi di ogni stadio sono gli stessi della matrice
  intera (`first_world` nel lotto). Su 43 stati nuovi la ricerca passa da 0,62 a 0,32 s (51%; la
  stima dalle sole decisioni della rete era 43%, la differenza è probabilmente il costo fisso di
  tre lotti invece di uno). La scelta è quella di C1 pieno in 43 casi su 43, e in tutti è quella
  della regola analizzata applicata alla matrice intera.
- Insieme (prodotto dei due rapporti): circa 0,4 del costo di prima, quindi C1 a circa 0,5 s per
  decisione con un processo solo invece di 1,3 s.

**Stato.** Fatto. La forza al tavolo non l'ho rimisurata: con la stessa scelta in 917 ricerche su
920 (stima) e 43 su 43 (dal vivo) è in pratica lo stesso giocatore. La scala nuova userà come
Esperto C1 con `prune_z=2`.

## D12. Correggere il calendario dei tavoli misti

09/12/2026 · `T4.5` · segnalato da una revisione esterna incollata da Pietro, verificato e
corretto da Claude · `5b2696b`

**Contesto.** In `schedule()` la fazione `f` andava al giocatore `(f + i) mod 4` della quaterna:
solo le 4 rotazioni cicliche delle 24 assegnazioni possibili. Ognuno faceva ogni fazione lo stesso
numero di volte, ma due giocatori della stessa quaterna avevano sempre la stessa distanza di
fazione. Nei dati: in E2 tre copie identiche della rete chiudono al 21,9%, 23,8% e 15,2%
(rete_c − rete_b −77 Elo [−147, −15]) perché rete_c fa sempre la fazione che precede quella
dell'agente; nelle scale rete ed Esperto si incontrano in 4 coppie di fazioni su 12 (con la rete
Alliance l'Esperto è sempre Vagabond). L'Elo dipendeva dall'ordine dei giocatori nel file.

**Decisione e motivo.** A ogni giro su tutte le quaterne le rotazioni partono da un'altra
permutazione (una per laterale di S4 rispetto alle rotazioni): in 4 partite ognuno fa ogni fazione
una volta, in 6 giri ogni quaterna fa tutte le 24 assegnazioni. Un test controlla che ogni coppia
di giocatori si incontri con tutte le 12 coppie di fazioni lo stesso numero di volte.

**Esito.** I numeri dell'agente contro 3 avversari identici (E1, E2) restano validi: per l'agente
non conta quale copia siede dove. Le differenze fra giocatori delle scale a tavoli misti (D3, D4,
D7, D10) vanno rimisurate. Il test che simula partite Plackett–Luce sopra il calendario controlla
ora il valore vero contro l'intervallo al 99% invece che al 95%: con tre intervalli al 95% falliva
per caso in circa un seme su sette, e il nuovo calendario ha cambiato le estrazioni. Nella scala
nuova (D8) Esperto − rete vale +75 nel BT (+84 con l'effetto fazione), contro +111 (+122) della
scala con C1 sul vecchio calendario; con intervalli di circa ±35 la differenza è in parte rumore.

## D13. Rimuovere IS-MCTS

09/12/2026 · `T4.5` · raccomandato dalla revisione esterna, eseguito da Claude · `876207d`

**Contesto.** `rl/ismcts.py` non cambiava mai la mossa della rete (D6) e non lo usava niente. La
revisione mostra anche perché, coi numeri: prior 25 a 1 per la mossa della rete, 8 lotti da 32
simulazioni, perdita virtuale che dimezza il valore di un'alternativa appena visitata, nessun mondo
in comune fra le alternative.

**Decisione e motivo.** Tolti il modulo, i suoi test e gli strumenti aggiunti solo per lui
(`RolloutBatch::from_states`, nei binding `Game.determinize`, `Game.current_player`,
`RolloutBatch.from_games`). Non sono mai arrivati su main. Lasciarli avrebbe suggerito che la
ricerca ad albero è stata provata e non funziona, mentre questa forma non poteva funzionare. Una
ripresa dovrebbe confrontare le alternative sugli stessi mondi (per esempio Sequential Halving);
il codice si recupera da `221d8ef`, `3efd7e8` e `ce4fcea`.

## D14. Mettere l'adiacenza nella chiave della cache di ricerca

09/12/2026 · `T4.5` · segnalato dalla revisione esterna, verificato e corretto da Claude · `197a9a4`

**Contesto.** `state_key` faceva l'impronta di osservazione e maschera. L'osservazione conta i
sentieri chiusi per radura ma non dice quali, quindi due stati con sentieri diversi (Montagna, o
mappe diverse nella stessa cache) potevano avere la stessa chiave e ricevere la mossa dell'altro.

**Decisione e motivo.** Anche l'adiacenza entra nell'impronta. Il seed dei rollout viene dalla
chiave, quindi da qui in poi la ricerca non rifà bit per bit le mosse dei run passati: le
statistiche sono le stesse.

## D15. Non unificare le forward in `drive`

09/12/2026 · `T4.5` · proposta della revisione esterna, respinta da Claude sui dati

**Contesto.** La revisione indica come collo di bottiglia di C1 la copia degli stati e una forward
della rete per seggio a ogni passo, invece di una sola.

**Decisione e motivo.** Il profilo di D11 dice altro: copia degli stati 0,7% del tempo,
osservazioni e codifica 3,8%, la rete 92%, con un tempo proporzionale alle decisioni valutate e un
costo fisso per chiamata indistinguibile da zero (confrontando C1 a 32 e 64 mondi). Unire le forward
cambia il numero di chiamate, non quello delle decisioni. I risparmi veri sono quelli di D11.

## D16. Contare l'effetto delle fazioni nell'Elo

09/12/2026 · `T4.5` · proposta di Claude dopo la revisione esterna, decisa da Pietro · `7765fb2`

**Contesto.** Fra le fazioni ci sono fino a ~350 Elo (Alliance circa +130, Vagabond circa −200). In
un modello logistico, ignorare un effetto così grande comprime le differenze fra giocatori anche
quando il calendario lo bilancia. Rifacendo il fit Plackett–Luce sui dati salvati, con un effetto
per fazione: Esperto − rete +122 invece di +107 nella scala con C1, +87 invece di +77 con C1
rafforzato; contro 3 copie della rete +154 invece di +142 con C1.

**Decisione proposta.** Nella prossima scala riportare accanto al Bradley–Terry attuale l'Elo con
l'effetto fazione, e giudicare il criterio su quello. È una correzione del modello di misura, da
adottare prima di vedere i nuovi numeri e non perché li alza.

**Esito.** La prima parte è fatta dopo la seconda revisione esterna (ordine D11 → D16 → scala
nuova): `faction_elo_report` in `rl/levels.py`, Plackett–Luce sul primo posto con un effetto per
fazione a somma zero. In Coalizione ogni vincitore pesa 1/2 (Law 9.2.8). Il fit è un Newton in
numpy con un prior gaussiano largo (σ = 1000 Elo) che, come il pareggio fittizio del BT, tiene
finito l'Elo di chi non vince mai; gli intervalli sono bootstrap sulle partite. La CLI lo salva in
`faction_model` e lo stampa sotto il BT. Sui dati salvati rifà i numeri del fit precedente entro
0,3 Elo (+122,2 nella scala con C1, +153,8 contro 3 copie della rete). Nella scala nuova porta
Esperto − rete da +75 (BT) a +84, con effetti delle fazioni Marquise +25, Eyrie +10, Alliance +119
e Vagabond −155.

**Stato.** Deciso da Pietro con D8, prima dei risultati della scala nuova: il criterio si giudica
sull'Elo con l'effetto fazione; il BT resta riportato accanto.

## D17. Verificare la causa dello scarto contro 3 TuberAi Hard

09/12/2026 · `T4.5`, dopo la chiusura · chiesta da Pietro ("valutiamo c1 contro tuber"), protocollo
di Claude

**Contesto.** Alla chiusura di `T4.5` la causa dello scarto Esperto − rete era solo probabile (D8):
C1 simula gli avversari con la rete, mentre ai tavoli misti gli avversari sono in gran parte
diversi. L'unico dato a favore era che contro 3 copie della rete C1 batte B di 11,7 punti (D5).

**Decisione e motivo.** Misurare nel motore rete, C1 e B contro 3 `TuberAi Hard` sulle stesse 288
partite (Autunno, seed `380000`, calendario corretto di D12, 72 partite per fazione). C1 è
l'Esperto della scala (`prune_z=2`); B usa lo stesso margine `0,02`, quindi le due ricerche
differiscono per chi gioca gli avversari nei rollout, oltre ai mondi a stadi che in D11 non
cambiavano la scelta. Previsione detta prima dei risultati: se la causa è il modello degli
avversari, qui C1 non batte B, perché nei rollout di B gli avversari li gioca proprio `TuberAi
Hard`. È un incrocio con D5, non una misura dello scarto ai tavoli misti.

**Esito.** Tavoli identici nei tre run e nessuna partita troncata (`e3_rete`, `e3_C1_stadi`,
`e3_B_d1_m002` in `checkpoints/levels_t45/runs/`): rete 61,8% [56,1, 67,2], C1 70,5% [65,0, 75,5],
B 86,5% [82,0, 89,9]. Appaiati: C1 − rete +8,7 punti (z 2,5), B − rete +24,7 (z 7,7), C1 − B −16,0
(z −5,3; vince solo C1 in 18 partite, solo B in 64). B fa meglio di C1 con tutte le fazioni, di più
con Eyrie (−25,0 punti per C1, z −3,9) e Alliance (−22,2, z −3,5); con l'Alliance C1 sta anche
sotto la rete (−11,1, z −1,7). La previsione regge: contro TuberAi vince B, contro copie della rete
vince C1 (D5). Ogni ricerca rende di più quando nei rollout simula gli avversari che ha al tavolo:
qui il guadagno di C1 sulla rete è circa un terzo di quello di B. Il meccanismo indicato in D8 è
quindi verificato, ma quanto pesi ai tavoli misti non è misurato. Nell'Elo con effetto fazione,
con un fit per run e la media delle tre TuberAi come ancora (quindi solo indicativo), C1 − rete
vale circa +49 contro TuberAi: lo scarto dei tavoli misti (+84) cade fra questo valore e quello
contro copie della rete (+154), come ci si aspetta se conta il modello degli avversari. Costo per
partita con un processo: C1 ~160 s, B ~35 s.

## D18. Prima tutte le fazioni, poi l'assistenza al tavolo

22/12/2026 · `T3.9`–`T3.11` · deciso da Pietro

**Contesto.** Finita la Fase 4 si poteva partire dall'assistente al tavolo con le 4 fazioni base, o
completare prima il motore.

**Decisione e motivo.** Prima le sei fazioni mancanti (Lucertole, Compagnia del Fiume, Ducato, Corvi,
Centurie, Custodi), poi l'assistenza manuale, poi il riconoscimento del tavolo: così l'assistente
nasce già per tutte le fazioni. Esuli e Partigiani, Landmarks, Hirelings e Advanced Setup (`T3.12`)
restano fuori da questo giro.

Dove una regola è ambigua si legge la Law alla lettera; dove la Law tace vale il gioco ufficiale. Ogni
scelta è registrata qui come proposta aperta, da confermare o cambiare.

## D19. Lasciare il repo pubblico

22/12/2026 · deciso da Pietro ("push, resta pubblico")

**Contesto.** `PLAN.md` §5 dice che il progetto non è pubblico, ma il repo su GitHub lo è. Se n'è
accorto Claude prima di un push.

**Decisione.** Il repo resta pubblico. Restano fuori, come prima, il gioco (`game/`), ciò che se ne
estrae (`extracted/`) e i PDF.

## D20. Adattare le reti per nome quando la codifica cresce

22/12/2026 · `T3.9` · proposta di Claude, decisa da Pietro

**Contesto.** Ogni fazione aggiunge pezzi, bottoni e stato, quindi cambia le dimensioni di
osservazione e azioni. Le reti salvate hanno gli strati di ingresso e di uscita su misura e non si
caricherebbero più; prima si buttavano (`t46_*`, `ppo_rs_*` e altre).

**Alternative.** Riaddestrare tutto dopo le fazioni (giorni di calcolo, e senza riferimento per
confrontare); tenere due codifiche nel motore (doppio codice per sempre).

**Decisione e motivo.** Ogni voce della codifica ha un nome (`global_feature_names`,
`clearing_feature_names`, `action_names`) che non cambia significato. Al caricamento `rl/layout.py`
mette ogni peso sulla voce con lo stesso nome; le voci nuove partono da zero. I checkpoint nuovi
salvano la propria disposizione, per quelli vecchi c'è `rl/base_layout.json`, congelata dal motore di
`5c1a568`. Le azioni nuove vanno in coda, dopo le carte: le partite registrate e gli shard di
imitazione salvano indici, che così restano validi. I tipi di passo si numerano solo in coda.

Il grafo resta di 22 nodi: `Policy` v1 fa la media anche sui nodi vuoti, quindi un nodo in più
cambierebbe le mosse delle reti attuali. La Tana del Ducato avrà un'azione e delle voci globali sue.

## D21. Alleggerire la cartella: cosa è stato tolto e come si ripristina

22/12/2026 · deciso da Pietro ("cancella e comprimi"), eseguito da Claude

**Contesto.** La cartella pesava 50 GB, quasi tutti log grezzi delle partite dell'oracolo.

**Decisione.** Tolti: le build di `engine/target`, il worktree di `T4.10` già unito, gli shard delle due
distillazioni (`distill_*/shards`, si rigenerano con `rl/distill.py`), i pesi che il motore non carica
più (`fix_rs_*`, `heads_seed*`, `league_rs_*`, `long_rs_*`, `main_seed*`, `nets_seed*`, `order_rs_*`,
`pfsp_rs_*`, `ppo_rs_*`, `ppo_seed0`, `t46_*`: provati uno per uno) e i checkpoint `it*.pt` di
`4f_*`, `gate_*`, `ppo_bc10k_seed0` e `ppo_bc20k_*`. Restano `best`, `latest`, metriche e partite
registrate; `t44_*`, `t410_*`, `gemini_*` e `levels_t45` sono interi.

I log grezzi non sono persi: ogni cartella `raw_logs` e otto cartelle di `extracted/` sono in archivi
`.tar.zst`, confrontati byte per byte con gli originali prima di toglierli. Si riaprono con
`zstd -dc --long=27 X.tar.zst | tar -xf -`.

**Esito.** Da 50 a 7,9 GB.

## D22. Lucertole: letture della Law da confermare

22/12/2026 · `T3.9` · proposta di Claude

**Contesto.** Punti del Culto (Law 10) in cui la Law tace o si presta a più letture.

**Decisione e motivo.**
- *Bonus di pesca dei giardini (10.6.3).* La Law rimanda alla plancia. Nel gioco digitale il bonus è
  sul secondo spazio di tutti e tre i semi; nella plancia stampabile della prima edizione è sul
  secondo per volpe, sul terzo per coniglio, sul quarto per topo. Vale il digitale (`GARDEN_DRAW`).
- *Anime Perdute vuote o senza carte di un seme (10.4.1).* «If no one suit had the most cards»
  comprende la pila vuota: l'Emarginato resta e diventa Odiato.
- *Sostituire (10.4.3.II–III, G.23).* È una rimozione seguita da un piazzamento: contro la Marquise
  fa scattare gli Ospedali da Campo (6.2.3), togliere un edificio vale un punto (3.2.1), e non si può
  fare dove non si potrebbe piazzare (Mastio).
- *Carte mostrate (10.5).* Stanno fuori dalla mano fino alla Sera e tutti le vedono; tornate in mano,
  gli altri sanno quali sono.
- *Mazzo vuoto.* Le Anime Perdute non sono scarti (10.2.6): se mazzo e scarti sono vuoti si pesca
  meno del dovuto.

**Stato.** Aperta, da confermare. Nessuna partita dell'oracolo copre ancora questa fazione.

## D23. Compagnia del Fiume: letture della Law da confermare

22/12/2026 · `T3.9` · proposta di Claude

**Contesto.** Punti della Compagnia (Law 11) in cui la Law tace o si presta a più letture.

**Decisione e motivo.**
- *Quando si comprano i servizi (11.2.6).* All'inizio dell'Alba, dopo il controllo del Dominio e la
  Banca della tana. La 1.1.3 lascia scegliere l'ordine a chi è di turno: qui è fisso.
- *Di chi è il fondo impegnato, speso o tolto (11.5, 11.2.5.I).* Lo sceglie la Compagnia, con una
  domanda se nei Fondi ci sono guerrieri di più fazioni.
- *Esportazione (11.5.3.I).* È comunque un crafting: se l'oggetto non è nella riserva (4.1.2) o
  l'effetto permanente è già in gioco (4.1.4), la carta non si può nemmeno esportare.
- *Fiumi come sentieri (11.2.7.II).* Anche per l'adiacenza, non solo per muovere: la Simpatia si
  diffonde e il legno viaggia lungo i fiumi. Solo la Compagnia ci muove senza governare (11.2.2).
- *Mercenari (11.2.7.III).* Nel Giorno e nella Sera del compratore contano per lui e non per la
  Compagnia, anche dove lui non ha pezzi: lì può governare e combattere (mai contro la Compagnia).
- *Lago (M.3.5).* Chi può nuotare e parte dalla radura del Traghetto sceglie se prenderlo.
- *Riserva vuota.* La stazione si può piazzare anche senza guerriero di presidio (1.5.4).

Limiti noti: la carta che la Compagnia dà ai Sostenitori con l'Oltraggio era scoperta, ma gli altri
non la ricordano; le IA ufficiali portate in `root-ai` non comprano servizi.

**Stato.** Aperta, da confermare. Nessuna partita dell'oracolo copre ancora questa fazione.

## D24. Ducato Sotterraneo: letture della Law da confermare

22/12/2026 · `T3.10` · proposta di Claude

**Contesto.** Punti del Ducato (Law 12) in cui la Law tace o si presta a più letture.

**Decisione e motivo.**
- *La Tana (12.2.2).* È una radura, ma fuori dalla mappa («off the map» nel *Learning to Play*): conta
  per la Pretesa reale, che dà un punto per radura governata, e non per l'Esattore, che toglie un
  guerriero «dalla mappa».
- *Prezzo del Fallimento (12.2.3).* Una volta per rimozione, anche se cadono più edifici insieme. Un
  Favore è una rimozione sola: il motore svuota una radura alla volta (`T4.7`), ma il prezzo si paga
  alla fine, come vuole la 1.5.4. Lo stesso per la folla delle Centurie (14.4.1), che in un passo solo
  può colpire più radure. Senza ministri convinti si scarta comunque la carta a caso.
- *Scavare (12.5.1.V, 12.2.4).* Si può anche con la Tana vuota, come nel gioco digitale, e si può
  scavare nella radura da cui si è appena tolto un tunnel.
- *Ordine del Giorno (12.5).* Far agire un ministro chiude l'Assemblea, convincerne uno chiude il
  Parlamento: non serve un bottone per passare di fase.
- *Sindaco (12.5.2.VI).* Può copiare anche uno scudiero o un nobile che ha già agito.
- *Icone delle cittadelle (12.4).* Uno, due e due guerrieri, che si sommano: sono i valori del gioco
  digitale.

**Stato.** Aperta, da confermare. Nessuna partita dell'oracolo copre ancora questa fazione.

## D25. Congiura dei Corvi: letture della Law da confermare

22/12/2026 · `T3.10` · proposta di Claude

**Contesto.** Punti dei Corvi (Law 13) in cui la Law tace o si presta a più letture, e come tenere
nascosto il tipo dei complotti coperti.

**Decisione e motivo.**
- *Quando si può esporre (13.2.4, 1.4.2–1.4.3).* Nel proprio turno, fra un'azione e l'altra: nei menu
  dell'Alba e del Giorno, fra le carte del Decreto, fra le Cospirazioni e le Operazioni Militari, e
  un'ultima volta prima dell'ultimo passo del turno. Per quasi tutti è la pesca; per il Vagabondo è il
  limite degli oggetti, quindi può esporre anche dopo aver pescato; per la Compagnia sono i prezzi.
- *Ipotesi (13.2.4).* Si può dire uno qualsiasi dei quattro tipi, anche uno già escluso.
- *Complotti tolti.* Tornano nella riserva coperti (13.2.2.I): il tipo non si rivela, salvo
  l'Incursione che piazza guerrieri.
- *Trappola (13.7.2).* Blocca anche la pedina del Vagabondo: niente movimento, Slip o Planata.
- *Sforzo (13.6.1).* Un complotto piazzato nella Sera conta fra quelli del turno per il costo. Dopo uno
  Sforzo si scarta comunque fino a cinque.
- *Riserva corta (13.4.3, 13.7.4).* Si sceglie in quali radure mettere i guerrieri (1.5.4).

Il tipo coperto non sta sulla mappa ma nello stato dei Corvi: gli altri osservano solo il segnalino e
le ipotesi sbagliate, che seguono il segnalino negli scambi. I mondi ipotetici della ricerca
(`determinize`) rimescolano i tipi rispettando segnalini scoperti e ipotesi; altre deduzioni, per
esempio da come giocano i Corvi, non ci sono.

**Stato.** Aperta, da confermare. Nessuna partita dell'oracolo copre ancora questa fazione.

## D26. Signore delle Centurie: letture della Law da confermare

22/12/2026 · `T3.11` · proposta di Claude

**Contesto.** Punti delle Centurie (Law 14) in cui la Law tace o si presta a più letture.

**Decisione e motivo.**
- *Il Signore della Guerra (14.2.2)* è un guerriero contato nella sua radura. In battaglia, se i colpi
  non tolgono tutti i guerrieri, chi li subisce decide se lui è fra i caduti (4.3.6): può convenire,
  perché l'Unzione lo rimette dove si vuole. Fuori battaglia non lo toglie niente: Favori, Rivolta,
  Bomba, Terra bruciata, Conversione, Esattore. Con lui da solo nella radura il Vagabondo non può
  usare il Colpo neanche sui pezzi, che la Law (9.5.6) concede solo contro chi non ha guerrieri lì.
- *Tesoro (14.2.4).* Non è il riquadro degli oggetti fabbricati, quindi l'Aiuto del Vagabondo non può
  prenderne.
- *Saccheggio (14.2.5).* Si dichiara prima dell'imboscata. Se alla fine le Centurie governano, un
  oggetto lo prendono per forza, e scelgono quale.
- *Raze (14.4.1).* Le radure si risolvono in ordine fisso, come nel gioco digitale: l'esito non cambia.
  Il dado si tira solo se almeno un seme avrebbe una radura; le tre facce sono equiprobabili.
- *Avanzata (14.5.3).* Non si può spendere senza muovere né combattere.
- *Opprimere e Rowdy (14.6.2, 14.7.6).* La pedina del Vagabondo è un pezzo nemico, i mercenari no
  (glossario, "Enemy Piece"); il gioco digitale fa lo stesso per Opprimere.
- *Bitter (14.7.1)* vale anche in difesa, e si offre solo se c'è un guerriero da piazzare.
- *Stubborn (14.7.7).* Il primo colpo ignorato può essere quello di un'imboscata; poi nella stessa
  battaglia si contano tutti.
- *Esposizione dei Corvi (13.2.4).* L'ultima occasione è prima di Opprimere, perché togliere un
  complotto può liberare una radura; dopo si può ancora incitare.

**Stato.** Aperta, da confermare. Nessuna partita dell'oracolo copre ancora questa fazione.

## D27. Custodi di Ferro: letture della Law da confermare

22/12/2026 · `T3.11` · proposta di Claude

**Contesto.** Punti dei Custodi (Law 15) in cui la Law tace o si presta a più letture, e due dati che
nella Law non ci sono.

**Decisione e motivo.**
- *Bordo della mappa (15.3.3, 15.4.1, glossario).* Si ricava dal grafo: una radura è sul bordo se è su
  un sentiero, anche chiuso, con una sola foresta accanto. Controllato a mano sulle quattro mappe.
- *Stazioni (15.2.2).* Le tre tessere sono Statuetta/Gioiello, Gioiello/Tavoletta e
  Tavoletta/Statuetta, lette dal gioco digitale.
- *Reliquie coperte (15.2.1).* Il tipo è pubblico, il valore non lo sa nessuno: non è nello stato, si
  estrae fra quelli non ancora visti quando la reliquia si scopre. Così non c'è niente da nascondere.
- *Accamparsi senza pezzi sulla mappa (15.4.1).* Facoltativo, come nel regolamento per imparare, e
  chiude il passo. Se i guerrieri sono tutti in pagamento alla Compagnia arriva solo la stazione.
- *Carta usata (15.5.2).* Si scelgono la radura e il seme; fra carte dello stesso seme si usa la prima
  della colonna, quindi il Servitore fedele prima di un altro uccello, come nel gioco digitale.
- *Combattere e scavare (15.5.2.II).* Se nella radura si può combattere si deve. Senza battaglia lo
  scavo è obbligatorio, altrimenti la carta non farebbe niente.
- *Cavalieri devoti (15.2.4).* Un solo colpo ignorato per battaglia, imboscata compresa. Le reliquie
  seguono i guerrieri in ogni movimento dei Custodi, non quando li muove un Vagabondo Alleato.
- *Raccolta (15.6.2).* Aggiungere carte o spostarne una, non tutte e due.

**Stato.** Aperta, da confermare. Nessuna partita dell'oracolo copre ancora questa fazione.

## D28. Seguire la partita vera con mondi plausibili

22/12/2026 · `T6.2` · assistente a inserimento mossa per mossa approvato da Pietro ("si"), metodo scelto
da Claude

**Contesto.** Al tavolo chi viene assistito non vede le mani altrui, il mazzo, i Sostenitori e i complotti
coperti. Il motore invece vuole uno stato completo, e dopo ogni mossa va avanti da solo finché serve una
decisione: la strada che prende può dipendere da carte che nessuno gli può dire (il difensore ha
un'imboscata? chi subisce l'Oltraggio ha una carta adatta?).

**Decisione e motivo.** `table.rs` tiene una partita plausibile e ripete ogni evento in tanti mondi che il
giocatore non distingue: i modi diversi in cui il tavolo può apparire dopo l'evento sono le cose che
possono essere successe, e la pagina chiede quale. Quando una carta si scopre la si nomina, e la partita
plausibile si corregge. Le regole restano una sola volta, nel motore.
- *Scartato: una carta "sconosciuta" nel motore.* Toccherebbe ogni condizione sulle carte delle dieci
  fazioni, nello stesso codice che serve al training.
- *Scartato: reinserire la posizione a ogni turno.* È molto più lungo da scrivere al tavolo, e si perde
  quello che la storia dice (chi ha visto quali carte, che cosa era legale).
- *Quanti mondi.* Una condizione delle regole guarda quasi sempre una mano o una pila sola, quindi si
  varia una pila per volta con tutti i tipi di carta e, per ogni seme, tutti i numeri di carte adatte. In
  più 32 mondi a caso per i casi in cui contano due pile insieme, e 20.000 (circa 0,1 s) solo quando il
  tavolo dice una cosa che non si trova.
- *Le rinunce.* Un avversario che non gioca un'imboscata o non usa un'abilità al tavolo non lo dice: il
  punto dopo la rinuncia è sempre fra quelli proposti.
- *Strade che sembrano uguali.* Una carta usata in momenti diversi dell'Alba al tavolo si vede allo stesso
  modo. La pagina le unisce e prende la prima, che non esclude niente di quello che viene dopo.

**Esito.** Prova alla cieca: una partita vera a caso e un tavolo che parte da un altro mazzo e riceve solo
quello che il giocatore vede. A ogni evento devono coincidere quello che si vede e i tipi delle carte
nascoste, e quando tocca a chi è assistito anche osservazione, passi in corso e mosse legali, esattamente.
Tre campioni di partite mai usate prima hanno trovato 4 errori su 420, 2 su 544 e 5 su 650, tutti
corretti; il quarto, 800 partite intere fra le dieci fazioni, da 2 a 5 giocatori sulle quattro mappe,
nessuno, e una volta sola è servita la ricerca lunga. Costa circa 1 ms per evento. Si rifà con
`cargo test --release -- --ignored whole_games`.

Le partite con le correzioni a mano (D30), più strane di quelle normali, hanno poi trovato altri casi rari, che
senza correzioni non si erano mai visti: una carta data di nascosto per l'Oltraggio e scoperta subito dopo; molte
carte scoperte insieme, con una già riconosciuta messa nel posto sbagliato; due copie uguali, di cui un altro ne
aveva vista una; due Oltraggi di fila senza carte adatte, che trovava solo la ricerca lunga. Corretti, ognuno col
suo test.

## D29. Assistente al tavolo: una pagina servita dal Mac, l'Esperto a pezzi di turno

22/12/2026 · `T6.1`, `T6.2` · proposta di Claude approvata da Pietro ("si")

**Contesto.** Il piano metteva il riconoscimento dalla telecamera prima dell'assistente, e parlava di
un'app per Mac. Ma carte, dadi e mosse altrui coperte la telecamera non li vede: l'inserimento a mano
serve comunque, e da solo basta già per giocare una partita vera.

**Decisione e motivo.**
- *Una pagina web servita dal Mac.* Si apre anche dal telefono, che al tavolo sta in mano. Un'app per Mac
  no, e un terminale è scomodo. Server, pagina e prove usano solo quello che c'è già (`http.server`, HTML
  scritto a mano): nessuna dipendenza nuova.
- *Chiave nell'indirizzo, e di base solo questo Mac.* La pagina si apre sulla Wi-Fi solo con `--lan`. La
  chiave ferma chi è sulla stessa rete e anche i siti aperti nello stesso browser, che altrimenti
  potrebbero scrivere a `127.0.0.1`.
- *Il consiglio è l'Esperto misurato (D11), senza ritocchi.* Stessa configurazione e stesso seed dallo
  stato di `make_search_policy_fn`: 101 scelte su 101 uguali. Si mostra il pezzo di turno che si può
  decidere adesso, fino al prossimo dado, carta pescata o risposta altrui, calcolato su una copia della
  partita. Chi lo segue lo conferma con un tocco solo, anche tutto insieme.
- *Stima delle alternative.* Coi mondi a stadi una candidata può uscire dopo 8 o 16 mondi: la sua quota è
  quella della mossa della rete su tutti i mondi più lo scarto appaiato sui mondi che ha giocato. La
  media dei soli mondi giocati non si può confrontare con le altre.
- *Rete su CPU con un thread solo.* Con il Mac occupato da altro, 2 o 4 thread di torch portano una scelta
  da circa 1 a 11–18 secondi; un thread resta fra 0,5 e 1,3.
- *Niente grafica del gioco.* Mappa schematica con le posizioni di `vision/board.py`, testi nostri, nome
  italiano delle carte con accanto quello inglese.

**Esito.** Un turno intero di consigli costa 2–4 secondi. Circa 5.000 tocchi a caso nella pagina vera, in
Chromium e in WebKit (il motore dell'iPhone), con tutte le fazioni e le mappe: nessun errore.

**Stato.** Aperta finché non c'è una partita vera: finora ha visto solo partite simulate.

## D30. Correggere a mano la partita seguita

22/12/2026 · `T6.2` · correzione di pezzi, punti e carte approvata da Pietro ("si"), metodo scelto da Claude

**Contesto.** Al tavolo si sbaglia: un guerriero in più, un punto non segnato, una carta pescata di troppo.
L'assistente applica le regole, quindi da quel momento non dice più quello che c'è davvero.

**Decisione e motivo.**
- *Si mette com'è il tavolo, non la mossa sbagliata.* Punti, guerrieri, edifici, segnalini, pedine, oggetti del
  Vagabondo, numero di carte in mano e di Sostenitori. Il motore controlla solo che i pezzi bastino e ci stiano.
- *Una carta in più viene dal mazzo; una in meno ci torna, o è negli scarti.* Sono due errori diversi: chi ha
  pescato una carta in meno non ha lasciato niente negli scarti, chi ne ha scartata una di troppo sì, e lì la si
  nomina. Rimettere nel mazzo e ripescare corregge anche una carta della propria mano chiamata col nome sbagliato.
- *Solo fra una mossa e l'altra.* A metà di una battaglia i passi in corso danno per scontati i pezzi che
  c'erano, e spostarne uno mandava il motore in errore. La pagina dice di finire la mossa o annullarla.
- *Vale in ogni situazione ancora possibile* (D28): non si sa se un altro ha rinunciato a qualcosa prima o dopo
  che il tavolo fosse così. Per il resto è un evento come gli altri: si annulla, si salva, sta in cronaca.
- *Dopo una correzione la partita sta ferma.* Di solito l'assistente risponde da solo alle domande con una
  risposta sola; qui avrebbe cominciato la battaglia successiva prima della seconda correzione.
- *Scartato: poter cambiare tutto.* Decreto, leader, ministri, complotti scoperti, reliquie, carte fabbricate e
  il nome di una carta negli scarti non si correggono: per quelli si annulla fino all'errore (gli ultimi 50 tocchi
  sono immediati) e si rifà da lì.

**Limite.** Due strade che sembrano uguali, che la pagina unisce prendendo la prima (D28), dopo una correzione
possono non esserlo più: con la Tana corretta a 2 prima o dopo il guerriero che arriva da solo all'Alba, i
guerrieri della Tana poi non tornano e si correggono di nuovo. In 400 partite con 14.132 correzioni è successo
due volte, sempre così.

**Esito.** La prova alla cieca di D28, con correzioni a caso fra una mossa e l'altra: 750 partite con 19.461
correzioni (3.152 di una carta persa) e altre 300 senza, fra le dieci fazioni, tutte uguali alla partita vera
e senza mai la ricerca lunga. Sulla pagina 1.488 tocchi a caso, 163 correzioni comprese, in Chromium e
WebKit: nessun errore. L'Esperto su posizioni corrette: 129 consigli in 14 partite con 591 correzioni,
nessun errore, il più lento 1,6 s. Una correzione costa da 1 a 66 ms.

## D31. Una rete sola per dieci fazioni, su tavoli da 4 e da 5 sorteggiati

22/12/2026 · `T4.11` · proposta di Claude approvata da Pietro ("si")

**Contesto.** Il gruppo di Pietro gioca in 4 o in 5 con tutte le fazioni uscite. La rete dell'assistente
(`t44_v2_h192_4maps_3000it`) ha visto solo le quattro fazioni base in 4: segue ogni tavolo, ma fuori da
quello i consigli non valgono.

**Decisione e motivo.**
- *Una rete condivisa, che parte da quella attuale.* I pesi passano per nome (`rl/layout.py`), le voci delle
  fazioni nuove partono da zero.
- *Scartate: reti separate.* In `T4.6` hanno perso contro quella condivisa (63,3% contro 74,3%), perché ogni
  parte vede meno partite. Una rete solo per le sei fazioni nuove, poi, non insegnerebbe alle base a
  giocarci contro.
- *Scartato: ripartire da zero.* Butterebbe quello che la rete sa già.
- *Tavoli.* A ogni partita si sorteggia se si gioca in 4 o in 5, poi uno dei tavoli con la Portata
  consigliata (Law 5.2): 163 in 4 e 220 in 5. Restano fuori i sei con cinque fazioni che partono da un
  angolo: vogliono l'Advanced Setup (Law 5), che il motore non ha. Il numero di giocatori non segue il giro
  delle mappe, altrimenti ogni mappa vedrebbe sempre la stessa quantità.
- *Avversari.* La rete stessa, le sue versioni precedenti, Greedy e Random. TuberAi siede solo alle fazioni
  base, perché con le altre muove a caso; il clone BC resta fuori, ha visto solo tavoli base.
- *Metro.* `best.pt` segue la media contro Greedy ai tavoli misti, l'unico avversario che gioca tutte e dieci
  le fazioni. Contro TuberAi si misura il tavolo base, per accorgersi se la rete disimpara.
- *Assistente.* Con sole fazioni base resta la rete di prima (in 2, 3 e 4: vedi l'esito); quella nuova serve per gli
  altri tavoli.
- *Raccolta in sei processi (`--workers 6`).* Raccogliere 8.192 decisioni costava 8,4-10 s, contro i 2,3
  dell'aggiornamento su GPU: la raccolta interroga una trentina di reti diverse quasi una decisione alla volta.
  Con sei processi da un thread e il pool pieno costa 1,7 s, e un giro intero passa da 11-12 a 4,2 s: nella
  stessa notte 6.000 iterazioni invece di 2.500. Il pool e i win-rate della league restano gli stessi per tutti,
  uniti a ogni raccolta. Scartati: più thread (non la accelerano), compilare la rete (7,3 s), dimezzare le
  partite di league (6,4 s, e cambia l'allenamento). Senza l'opzione tutto resta com'era.

**Limite.** Le regole delle sei fazioni nuove non sono mai state confrontate col gioco digitale, e le letture
D22–D27 sono ancora aperte: se una cambia molto, la rete va riallenata.

**Prova corta** (22/12, 60 iterazioni, sei minuti). Contro soli Greedy ai tavoli misti, 48 partite a fazione
(±7 punti) sugli stessi semi: media da 40% a 48%. Riverfolk da 9% a 85%, Duchy da 25% a 44%, Lizard da 15% a
25%; Corvid (17%) e Keepers (3%) quasi fermi, Hundreds stabili al 54%. Le base scendono di 2-14 punti (62%, 73%,
67%, 50%), senza crollare.

**Primo tentativo, abbandonato** (23/12, 700 iterazioni su 6.000). La media è salita al 51% a 200 iterazioni e poi è
scesa: 48% a 400, 45% a 600, con le base in calo anche contro TuberAi (da 65% a 28%) e quattro fazioni nuove ferme.
Due cause, trovate nei dati:
- *Learning rate troppo alto.* 2e-4 veniva dai run con la rete v1; quelli con la v2 usavano 8e-5 e 1e-4. A ogni giro
  la politica cambiava dieci volte più del solito (KL 0,033 contro 0,002-0,004), per tutte le fazioni allo stesso
  modo. Ora 1e-4, che scende al 15%.
- *Chi perde sempre non impara.* Una partita in self-play dà decisioni di tutti i posti, una di league di uno solo:
  con `league 0.5` più dell'80% dei dati veniva dal self-play, dove Alleanza e Riverfolk vincevano il 65-75% e Corvid
  e Keepers mai. Lo shaping non aiuta: è a potenziale, quindi con la sconfitta sicura il vantaggio di ogni mossa è zero.

**Correzione: la scala (`--ladder`, `--league 0.9`).** Tre tipi di tavolo per il learner: tutti Random, tutti Greedy,
league. Ogni fazione gioca di più quello dove il suo esito è più incerto, con lo stesso peso p(1-p) già usato per
scegliere le versioni passate; quando comincia a vincere sale da sola. Prova breve a parità di iterazioni (40, lr
1e-4): 45% con gli avversari di prima, 48% con soli tavoli di Greedy e Random. Scartata una ricompensa sui punti:
cambierebbe l'obiettivo del gioco.

**Meno sprechi** (dal salvataggio 1.400, alle 2:45, per usare tutta la notte).
- *Tre ripassi (`--epochs 3`) invece di quattro.* Misurato aggiornando la rete su 10.240 decisioni e guardando 51.200
  decisioni mai viste: a lr 1e-4 il guadagno è massimo al terzo ripasso e poi cala, e l'errore del critico cresce a ogni
  ripasso. Fra 2,5e-5, 5e-5 e 1e-4 il passo migliore sta fra gli ultimi due: si riparte da 8e-5.
- *Decisioni obbligate fuori dai dati (`--skip-forced`).* Il 16% aveva una sola mossa legale: si gioca, ma non insegna
  niente.
- *Raccolta e aggiornamento insieme (`--overlap`), dalle 3:40.* I sei processi giocavano mentre la GPU era ferma e
  viceversa. Ora raccolgono il blocco dopo mentre si aggiorna la rete, quindi con i pesi di un aggiornamento prima: il
  rapporto di PPO è già rispetto a chi ha giocato, e in un aggiornamento la politica cambia poco (KL 0,01).
  Pesi e osservazioni passano in memoria condivisa: dai tubi fra processi i 160 MB di una raccolta costavano 0,58 s,
  così 0,005. Un giro intero scende da 3,8 a 2,6 s.
- Provata e scartata la media dei pesi degli ultimi quattro salvataggi: 61,9% contro 61,0% dell'ultimo da solo, dentro
  l'errore.

**Provato sui Keepers e scartato.** Per tutta la notte sono rimasti indietro: riempiono poco il Seguito (6 carte al quinto
giro) e in otto giri recuperano 1,3 reliquie su 12. Prove a parte, su CPU, contro soli Greedy:
- *Investimenti nello shaping.* Lo shaping conta solo i punti, e il Seguito rende dopo due o tre turni. Un giocatore che
  prova mosse a caso e guarda un turno solo passa da 0% a circa il 25% di vittorie, se oltre ai punti conta carte del Seguito
  e guerrieri. In allenamento però non cambia niente: dopo 120 iterazioni sui soli Keepers, 37% con lo shaping di oggi e 35%
  con quello corretto (400 partite, la rete di partenza 28%).
- *Allenamento dedicato* (`--train-factions`). Sale in fretta all'inizio, poi si ferma allo stesso punto: dopo 1.100 iterazioni
  su Keepers e Lizard fa quanto la rete condivisa dello stesso momento (+0,1 ±6,4 e -4,1 ±5,9 su 320 partite a fazione).

**Esito** (23/12). 8.900 iterazioni in otto ore, circa 440.000 partite: 1.400 dall'1:03, 1.000 dalle 2:41, 6.500 dalle 3:40.
La rete è l'ultimo salvataggio (`checkpoints/t411_ten_factions/best.pt`, `it06500`). Contro soli Greedy ai tavoli misti, 800
partite a fazione (±3 punti) con semi mai usati in allenamento:

| Fazione | Tutti i tavoli | Con i Riverfolk di Greedy | Senza |
|---|---|---|---|
| Marquise | 84% | 64% | 97% |
| Eyrie | 79% | 55% | 95% |
| Alleanza | 82% | 54% | 97% |
| Vagabondo | 62% | 26% | 83% |
| Lizard | 61% | 29% | 79% |
| Riverfolk | 100% | | |
| Duchy | 75% | 48% | 92% |
| Corvid | 75% | 40% | 93% |
| Hundreds | 81% | 60% | 96% |
| Keepers | 34% | 14% | 48% |

- *Criterio raggiunto da nove fazioni su dieci*, Vagabondo e Lizard di misura. I Keepers no.
- *Le base non peggiorano ai tavoli misti.* Agli stessi posti e con gli stessi semi la rete nuova fa 8,2 punti (±1,7) più di
  quella di `T4.4`: Marquise +15, Eyrie +14, Vagabondo +5, Alleanza alla pari (-1,4 ±2,8). Con la rete nuova agli altri posti
  il vantaggio è di 3,4 punti (±2,1).
- *Il metro ha un tetto.* Fra mosse di pari punteggio Greedy sceglie a caso, quindi compra ai Riverfolk servizi che non gli
  servono e li riempie di guerrieri: a un tavolo di soli Greedy vincono loro il 76% delle volte. È la differenza fra le ultime
  due colonne, e per lo stesso motivo il 100% dei Riverfolk della rete dice poco.
- *Ai tavoli base resta la rete di prima.* Contro TuberAi `hard` quella nuova fa 13 punti in meno in 2, 10 in 3 e 11 in 4 (±5).
  L'assistente usa quindi la rete di `T4.4` ogni volta che al tavolo ci sono solo fazioni base, non solo in 4.

- *Ricerca dell'assistente ai tavoli misti: resta accesa.* Era stata misurata solo al tavolo base (`T4.5`). Contro soli Greedy, su
  49 tavoli giocati con e senza, la rete con la ricerca vince il 61% e da sola il 43% (+18 ±18): 15 tavoli vinti solo con, 6 solo
  senza. Il guadagno viene dai Keepers (da 25% a 60% su 25 tavoli, +35 ±25), Lizard alla pari. Poche partite: indica la
  direzione, non quanto.

**Stato.** Rete pronta per i tavoli misti. Aperto, decide Pietro:
- *Metro.* Proposta: a parità di punti Greedy non compra servizi. Così il 60% misura la rete e non i Riverfolk.
- *Keepers.* La rete da sola li gioca male; con la ricerca forse no, da confermare con più partite. Prima di un'altra notte
  conviene confermare D22–D27: se una regola cambia, la rete va riallenata comunque.

## D32. Le foto per il riconoscimento le annota l'assistente

23/12/2026 · `T5.2` · proposta di Claude approvata da Pietro ("si, procedi con tutte e tre")

**Contesto.** Per riconoscere i pezzi servono almeno 300 foto vere annotate (T5.2), e segnare a mano ogni pezzo di
ogni foto è il lavoro più lungo della visione. Mentre si gioca con l'assistente, però, lui sa già dov'è ogni pezzo.

**Decisione e motivo.** Un pulsante «Foto» nella pagina: si scatta col telefono e il Mac conserva la foto e, accanto,
la posizione che l'assistente conosce in quel momento (`saves/<partita>/0042_1.jpg` e `.json`).
- *La posizione si salva allo scatto.* Rigiocare la partita fino a quel punto non basterebbe: un annulla fatto dopo
  cambia gli eventi.
- *Solo a posizione sicura.* Se la pagina sta chiedendo quale di due cose è successa e i pezzi sarebbero diversi, prima
  si risponde.
- *Scartato: riconoscere dal video durante la partita.* Prima servono i dati per capire quanto sbaglia.

**Limite.** Dice quanti pezzi ci sono in ogni radura, non dove stanno nell'immagine: per un rilevatore a riquadri la
posizione esatta va ricavata dall'omografia (`vision/board.py`). Una foto pesa qualche MB e resta solo sul Mac
(`saves/` non va nel repo).

**Stato.** Approvata il 23/12, ramo `feat/t5.2-table-photos`. Mancano le foto: arrivano con le partite vere.
