# Finger Counter & Rock, Paper, Scissors

Applicazione di **Computer Vision** in Python basata su **OpenCV** e **MediaPipe Hands** per il conteggio delle dita in tempo reale, il riconoscimento di gesture personalizzate e una modalità minigioco **Sasso, Carta, Forbice** contro il computer.

---

## Funzionalità principali

* **Conteggio dita indipendente dall'orientamento:** calcola le dita alzate (`0–5`) confrontando le distanze tridimensionali tra i landmark della mano, funzionando anche con la mano inclinata o ruotata.
* **Database gesture personalizzabile (`gesture_db.json`):** riconosce 17 gesture diverse (combinazioni di dita e pose speciali come *OK*, *Pinch*, *Vulcan Salute*, *Thumbs Down*, *Point Left/Right*) associando nome e icona PNG.
* **Stabilizzazione anti-sfarfallio:** utilizza una finestra mobile sugli ultimi 5 frame (*majority voting*) per evitare cambi improvvisi di lettura.
* **Minigioco Sasso, Carta, Forbice:** sfida al meglio dei 3 round contro il PC con countdown animato, rilevamento mossa in tempo reale, gestione dei round non validi e schermata riepilogativa.
* **HUD adattivo:** interfaccia grafica ridimensionata automaticamente in base alla risoluzione del frame della webcam.

---

## Struttura del progetto

```text
├── main.py              # Script principale (tracking, HUD e logica di gioco)
├── gesture_db.json      # Configurazione delle gesture e percorsi delle icone
└── assets/              # Icone PNG con trasparenza per le gesture
    ├── sasso.png
    ├── carta.png
    ├── forbice.png
    └── ...