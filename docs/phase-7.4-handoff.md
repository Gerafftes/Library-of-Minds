# Technical Handoff – Library of Minds
## Phase 7.4 – Search Failure Analysis, Fitness Landscape & Evolution Strategies

### 1. Entwicklungsauftrag

Untersuche systematisch, warum die bisherigen Suchverfahren der Library of Minds keine nachweislich generalisierbaren Fähigkeiten innerhalb des vollständigen Q8-Modellraums gefunden haben.

Entwickle und überprüfe alternative Such- und Analyseverfahren auf Grundlage der bisherigen Forschungsergebnisse und der drei relevanten wissenschaftlichen Arbeiten.

Der Schwerpunkt liegt ausdrücklich auf dem Verständnis der bisherigen Suchprobleme und nicht auf einer weiteren ungezielten Erhöhung des Rechenbudgets.

**Repository:**  
https://github.com/Gerafftes/Library-of-Minds

### 2. Wissenschaftliche Grundlagen

Berücksichtige folgende Arbeiten einschließlich ihrer Methoden, experimentellen Voraussetzungen und Einschränkungen.

**Qiu et al. – Evolution Strategies at Scale: LLM Fine-Tuning Beyond Reinforcement Learning**

https://arxiv.org/abs/2509.24372

Untersuche die Übertragbarkeit populationsbasierter, bewertungsgewichteter Parameterupdates auf kleine untrainierte Transformer.

Verwende zunächst Algorithmus 1 und 2 aus Version 3 der Arbeit als methodische Referenz.

Berücksichtige, dass die Autoren bereits vortrainierte Modelle optimieren. Ihre Ergebnisse stellen keinen Nachweis dafür dar, dass sich entsprechende Fähigkeiten auch aus zufälligen Gewichten entwickeln lassen.

**Mouret & Clune – Illuminating Search Spaces by Mapping Elites**

https://arxiv.org/abs/1504.04909

Nutze die Grundlagen von MAP-Elites zur Untersuchung unterschiedlicher Modellverhaltensweisen. Analysiere insbesondere die Auswirkungen der Mutationsoperatoren, globaler Stichproben und der gewählten Verhaltensmerkmale auf die Abdeckung des Atlas.

**Zhong & Andreas – Algorithmic Capabilities of Random Transformers**

https://arxiv.org/abs/2410.04368

Untersuche, ob funktionierende Modelle durch geeignete Ein- und Ausgaberepräsentationen niedrigdimensionale Berechnungsräume innerhalb zufälliger Transformer-Kerne erschließen.

Übertrage insbesondere die Analyse mittels Hauptkomponentenanalyse und den Vergleich zwischen verteilten niedrigdimensionalen Repräsentationen und einzelnen Neuronen auf die bestehende Modellarchitektur.

**Weitere Grundlagen: Johns Experimente**

https://discuss.huggingface.co/t/library-of-minds-a-library-of-babel-for-untrained-transformers/193117/3

**Bisherige Forschungsergebnisse:**

- https://github.com/Gerafftes/Library-of-Minds/releases/tag/phase-7.1
- https://github.com/Gerafftes/Library-of-Minds/releases/tag/phase-7.2
- https://github.com/Gerafftes/Library-of-Minds/releases/tag/phase-7.3

Dokumentiere, welche Methoden direkt übernommen werden und welche Verfahren eigene experimentelle Anpassungen darstellen.

### 3. Ausgangslage

Die bisherigen Entwicklungsphasen haben folgende Ergebnisse geliefert:

| Hypothese | Forschungsstand |
|---|---|
| Brauchbare Modelle existieren im Q8-Raum | Bestätigt |
| Zufällige Transformer-Kerne können nützlich sein | Bestätigt |
| Q8 erhält bestimmte erlernte Fähigkeiten | Bestätigt |
| Frozen Core verbessert die evolutionäre Suche | Bisher nicht bestätigt |
| MAP-Elites entdeckt pro Lauf mehr Verhaltensweisen | Bisher nicht bestätigt |
| Evolution findet generalisierbare Fähigkeiten | Bisher nicht nachgewiesen |

In Phase 7.2 wurden 391.636 Modellkandidaten bei rund 18,8 Millionen logischen Logit-Berechnungen untersucht.

In Phase 7.3 wurden weitere 329.976 Suchkandidaten bei rund 15,8 Millionen logischen Logit-Berechnungen bewertet.

Random Search belegte in allen 36 gepaarten Vergleichen bei 99.984 Logit-Berechnungen mehr Atlas-Zellen als MAP-Elites.

Gleichzeitig erreichen trainierte Frozen-Core-Modelle bei bekannten Aufgabenformaten bis zu 100 % Trefferquote.

Auch diese Modelle scheitern jedoch beim Zwei-Schlüssel-Abruf, sobald die Reihenfolge der beiden Datensätze vertauscht wird.

Es muss daher getrennt untersucht werden:

- Ob eine Fähigkeit innerhalb der Architektur darstellbar ist.
- Ob sie durch ein Suchverfahren erreichbar ist.
- Ob sie durch die Fitness-Funktion zuverlässig erkannt wird.
- Ob sie tatsächlich auf neue Aufgaben übertragbar ist.

### 4. Vorbereitung und Repository-Abgleich

Prüfe vor Beginn:

- Aktuellen lokalen Entwicklungsstand.
- Aktuellen GitHub-Branch.
- Vollständigkeit von Phase 7.3.
- Veröffentlichte Experimentarchive.
- Vorhandene Implementierungen für Mutation, Evolution, Fitness, Frozen Core und MAP-Elites.
- Bestehende Referenzmodelle und Benchmark-Datensätze.

Verwende den tatsächlich abgeschlossenen Phase-7.3-Stand als Ausgangspunkt.

Wiederhole bereits abgeschlossene Versuche nur, wenn dies zur Reproduktion, Fehleranalyse oder Durchführung eines kontrollierten Vergleichs erforderlich ist.

Sichere die Ausgangsversion und dokumentiere sämtliche Änderungen.

### 5. Technische Grundsätze

- Rust-first für rechenintensive Such-, Analyse- und Bewertungsverfahren.
- WebAssembly für geeignete browserbasierte Experimente.
- TypeScript für die Benutzeroberfläche.
- Python und NumPy für wissenschaftliche Auswertung und unabhängige Referenzberechnungen.
- PyTorch ausschließlich für ausdrücklich gekennzeichnete Trainings- und Kontrollversuche.
- Bestehende Transformer-Architektur unverändert beibehalten.
- Bestehendes Adressformat `babel-q8-v1` unverändert beibehalten.
- Keine externen KI-Dienste.
- Keine serverseitige Inference.
- Keine künstliche Manipulation generierter Antworten.
- Keine Verwendung trainierter Gewichte als Ausgangspunkt der primären Suche aus untrainierten Modellen.

Umfangreiche Experimente dürfen nativ ausgeführt werden. Eine vollständige Browserintegration aller Forschungsfunktionen ist nicht Voraussetzung für den wissenschaftlichen Erkenntnisgewinn dieser Phase.

### 6. Forschungsfragen

Untersuche folgende zentrale Fragen:

1. Sind die bisher verwendeten Mutationen zu klein oder zu schwach?
2. Existieren kontinuierliche Verbesserungsrichtungen zwischen schlechten und guten Modellen?
3. Wie stabil sind funktionierende Modelle gegenüber Gewichtsveränderungen?
4. Welche Parametergruppen sind für bestimmte Fähigkeiten besonders relevant?
5. Können Evolution Strategies die bisherige mutationsbasierte Evolution übertreffen?
6. Behindert die diskrete Q8-Darstellung die Optimierung?
7. Lassen sich geeignete niedrigdimensionale Repräsentationen zufälliger Transformer identifizieren?
8. Belohnen unsere Fitness-Funktionen tatsächlich sinnvolle Modellfähigkeiten?
9. Warum erreicht MAP-Elites weniger Verhaltensbereiche als reine Zufallssuche?
10. Welche Verfahren sollten in späteren Phasen weiterverfolgt werden?

Negative Ergebnisse sind ausdrücklich zulässig.

---

# Teil A – Benchmark- und Fitness-Diagnostik

### 7. Benchmark Engine überprüfen

Bevor neue Suchverfahren miteinander verglichen werden, muss sichergestellt werden, dass die verwendeten Aufgaben die gewünschten Fähigkeiten tatsächlich messen.

Verwende zunächst weiterhin:

- Character Selection.
- Two-Key Associative Retrieval.

Erweitere den bestehenden Zwei-Schlüssel-Abruf so, dass unterschiedliche Reihenfolgen der Datensätze bereits innerhalb des Discovery-Datensatzes vorkommen.

Beispiel:

```text
aAbB?a= → A
aAbB?b= → B

bBaA?a= → A
bBaA?b= → B
```

Ein Modell soll nicht durch eine feste Zuordnung zwischen Abfrage und Zeichenposition erfolgreich sein können.

Erfasse zusätzlich:

- Pair Exact Match.
- Order-invariant Exact Match.
- Korrekte Reaktion auf veränderte Abfragen.
- Korrekte Reaktion auf veränderte relevante Werte.
- Unveränderte korrekte Antwort bei irrelevanten Änderungen.

Eine vollständige, reihenfolgeunabhängige Abrufgruppe gilt nur dann als korrekt, wenn sämtliche zugehörigen Abfragen in beiden Reihenfolgen richtig beantwortet werden.

Verwende ausgewogene Aufgaben und Antwortklassen.

Die bisherigen Benchmarks und historischen Ergebnisse müssen weiterhin reproduzierbar bleiben.

### 8. Neue Referenzkontrollen

Trainiere bei Bedarf neue positive Referenzmodelle auf den korrigierten Discovery- und Trainingsaufgaben.

Vergleiche:

- Full Training.
- Frozen Core.
- Output-only.
- Untrainierte Modelle.
- Regelbasierte Oracle-Kontrolle.

Die trainierten Modelle müssen getrennt von den gradientenfreien Suchversuchen behandelt werden.

Prüfe insbesondere, ob die bisherige Architektur einen reihenfolgeunabhängigen Zwei-Schlüssel-Abruf überhaupt zuverlässig darstellen kann.

Quantisiere die trainierten Referenzmodelle mit dem unveränderten Complete-Babel-Codec.

Ein erfolgloser Referenztrainingsversuch beweist nicht, dass die Fähigkeit mathematisch unmöglich ist.

### 9. Fitness Function Analysis

Untersuche systematisch, welche Bewertungsfunktionen zwischen tatsächlich brauchbaren und unbrauchbaren Modellen unterscheiden.

Vergleiche:

| Fitness | Beschreibung |
|---|---|
| Target Log Probability | Wahrscheinlichkeit der richtigen Antwort |
| Answer Mass | Wahrscheinlichkeit gültiger Antwortzeichen |
| Conditional Target Probability | Wahrscheinlichkeit der richtigen Antwort innerhalb gültiger Antworten |
| Raw Exact Match | Tatsächlich richtige Antworten |
| Pair Exact Match | Vollständig richtige Abfragepaare |
| Order-invariant Exact Match | Korrekte Antworten unabhängig von der Reihenfolge |
| Correct Reaction Rate | Sinnvolle Reaktion auf veränderte Eingaben |
| Combined Fitness | Vorab definierte Kombination mehrerer Metriken |

Untersuche diese Funktionen zunächst anhand vorhandener Modelle, bevor sie als Optimierungsziele eingesetzt werden.

Verwende:

- Zufallsmodelle.
- Historische Evolutionsfinalisten.
- MAP-Elites-Modelle.
- Trainierte Referenzmodelle.
- Konstante Antwortmodelle.
- Positionsabhängige Antwortmodelle.

Miss insbesondere:

- Zusammenhang zwischen Fitness und tatsächlicher Aufgabenleistung.
- Zusammenhang zwischen Discovery-Fitness und unabhängiger Testleistung.
- Häufigkeit irreführend hoher Bewertungen.
- Anteil gleich bewerteter Modelle.
- Unterschiede zwischen geringfügig veränderten Modellen.

Dokumentiere Pearson- und Spearman-Korrelationen, Rangfolgen sowie konkrete Gegenbeispiele.

Vermeide die nachträgliche Auswahl einer Fitness-Funktion anhand bereits geöffneter Held-out-Ergebnisse.

### 10. Fitness-Kontrollen und statistische Aussagekraft

Implementiere einen Preflight, der überprüft, ob die gewählten Aufgaben und Testgrößen einen belastbaren Nachweis überhaupt ermöglichen.

Verwende mindestens:

- Gleichverteilte Byte-Antworten.
- Zufällige gültige Antworten.
- Konstante Antworten.
- First-value Predictor.
- Fixed-position Predictor.
- Perfekte regelbasierte Antworten.

Kontrollen müssen exakt dieselben Aufgaben erhalten wie die untersuchten Modelle.

Bestimme vor Beginn der Hauptversuche:

- Relevante Baseline.
- Kleinsten praktisch relevanten Leistungsunterschied.
- Erforderliche Anzahl unabhängiger Aufgaben.
- Anzahl geplanter Modell- und Methodenvergleiche.
- Statistische Entscheidungsregeln.

Berücksichtige Abhängigkeiten innerhalb von Abfragepaaren und Tags.

**Abnahmepunkt A:** Die Aufgaben unterscheiden nachweislich zwischen echtem Informationsabruf, positionsabhängigen Abkürzungen und zufälligen Antworttreffern.

---

# Teil B – Fitness Landscape & Reverse Search

### 11. Fitness Landscape Analysis

Untersuche die lokale Struktur des neuronalen Parameterraums.

Ziel ist die Frage, ob kleine Gewichtsveränderungen zu vorhersehbaren Verbesserungen führen oder ob die Fitness-Landschaft überwiegend unstrukturiert, flach beziehungsweise stark zerklüftet erscheint.

Verwende mehrere Modellgruppen:

- Untrainierte Q8-Modelle.
- Historische Random-Search-Gewinner.
- Evolutionäre Gewinner.
- MAP-Elites-Modelle.
- Trainierte Frozen-Core-Modelle.
- Vollständig trainierte Referenzmodelle.

Untersuche um jedes ausgewählte Modell eine reproduzierbare Stichprobe benachbarter Gewichtskombinationen.

Erfasse:

- Verteilung der Fitness-Veränderungen.
- Anteil verbessernder Mutationen.
- Anteil verschlechternder Mutationen.
- Anteil unveränderter Bewertungen.
- Veränderung tatsächlicher Modellausgaben.
- Veränderung der Eingabesensitivität.
- Veränderung der Atlas-Zelle.
- Zusammenhang zwischen Mutationsdistanz und Aufgabenleistung.

Unterscheide zwischen verschiedenen Distanzmaßen:

- Hamming-Distanz der Q8-Adresse.
- Summe absoluter Änderungen der Q8-Codes.
- Euklidische Distanz dekodierter Gewichte.
- Tensorweise normierte Distanz.
- Funktionale Distanz der Modellausgaben.

Die numerische Differenz zweier vollständiger Babel-Adressen ist kein geeignetes allgemeines Maß für neuronale Ähnlichkeit.

### 12. Mutation Scaling

Untersuche deutlich unterschiedliche Mutationsgrößen.

Vorgeschlagene Ausgangskonfigurationen:

| Mutationsgröße | Veränderte Gewichte |
|---|---:|
| Einzelgewicht | 1 |
| Sehr klein | 17 |
| Klein | 108 |
| Mittel | 512 |
| Groß | 1.024 |
| Sehr groß | 5.414 |

Untersuche zusätzlich verschiedene Mutationsstärken:

- ±1 Q8-Einheit.
- ±4 Q8-Einheiten.
- ±8 Q8-Einheiten.
- ±16 Q8-Einheiten.
- ±32 Q8-Einheiten.

Führe zunächst einen begrenzten Screening-Versuch durch. Teste nicht unkontrolliert jede Kombination sämtlicher Parameter.

Unterscheide anschließend zwischen:

- Identischer absoluter Mutationsgröße.
- Identischer relativer Mutationsgröße.
- Identischer normierter Gewichtsänderung.

Berücksichtige die unterschiedlichen Q8-Skalierungsfaktoren der Tensoren.

Dieselbe Änderung eines Q8-Codes kann je nach Tensor eine unterschiedliche Änderung des dekodierten Gewichts bedeuten.

Erfasse die tatsächlich realisierten Änderungen nach Rundung und Clipping.

### 13. Layer Sensitivity Analysis

Erweitere die bereits in Phase 6 implementierte Sensitivitätsanalyse.

Untersuche getrennt:

- Token Embeddings.
- Position Embeddings.
- Attention-Projektionen.
- Feedforward-Gewichte.
- LayerNorm.
- Biases.
- Output Head.

Verwende kontrollierte Mutationen, Nullsetzungen und zufällige Neuinitialisierungen.

Ermittle, welche Bereiche besonders empfindlich oder robust gegenüber Veränderungen sind.

Vergleiche trainierte und untrainierte Modelle.

Eine hohe Empfindlichkeit gegenüber Veränderungen beweist nicht, dass ein einzelner Parameter allein eine bestimmte Fähigkeit repräsentiert.

### 14. Reverse Search

Untersuche die Umgebung bereits funktionierender Modelle.

Beginne mit einem vollständig bekannten und validierten Q8-Referenzmodell.

Erzeuge schrittweise zunehmend veränderte Varianten.

```text
Funktionierendes Referenzmodell
              ↓
Wenige Gewichte verändern
              ↓
Verbleibende Fähigkeiten messen
              ↓
Weitere Gewichte verändern
              ↓
Fähigkeitsverlust untersuchen
              ↓
Wiederherstellung durch Optimierung testen
```

Untersuche mindestens folgende Störungen:

| Anteil veränderter Gewichte | Zweck |
|---|---|
| 0,001 % | Lokale Empfindlichkeit |
| 0,01 % | Kleine Störungen |
| 0,1 % | Bisherige Evolutionsgrößen |
| 1 % | Mittlere Störung |
| 5 % | Größere Störung |
| 10 % | Deutliche Veränderung |
| 25 % | Teilweise Zerstörung |
| 50 % | Massive Veränderung |
| 100 % | Vollständige Neuinitialisierung des gewählten Bereichs |

Definiere für jede Stufe sowohl den Anteil der veränderten Gewichte als auch die Stärke der Veränderung.

Unterscheide zwischen:

- Unabhängigen Störungen desselben Referenzmodells.
- Aufeinanderfolgenden Mutationsketten.
- Vollständiger Neuinitialisierung ausgewählter Tensoren.

Erfasse die verbleibende Leistung über mehrere unabhängige Störungs-Seeds.

Die Ergebnisse sollen zeigen, ob funktionierende Modelle eher in robusten Regionen oder in empfindlichen, kleinen Bereichen des Parameterraums liegen.

Die tatsächliche globale Größe brauchbarer Regionen darf nicht allein aus lokalen Messungen abgeleitet werden.

### 15. Recovery Experiments

Verwende gezielt beschädigte Referenzmodelle als Ausgangspunkt.

Untersuche, ob unterschiedliche Suchverfahren die verlorene Leistung wiederherstellen können:

- Random Search im eingeschränkten Bereich.
- Hill Climbing.
- Standard Evolution.
- Evolution Strategies.
- MAP-Elites, sofern sinnvoll.

Trenne diese Recovery-Versuche vollständig von der Suche aus untrainierten Gewichten.

Eine erfolgreiche Wiederherstellung eines trainierten Modells ist kein Nachweis dafür, dass sich seine Fähigkeiten auch aus einem zufälligen Modell entwickeln lassen.

Die Recovery-Experimente dienen der Untersuchung der lokalen Optimierbarkeit.

### 16. Visualisierung der Fitness Landscape

Erstelle geeignete Darstellungen:

- Fitness-Verteilung benachbarter Modelle.
- Fitness-Veränderung in Abhängigkeit von Mutationsgröße.
- Anteil verbessernder Mutationen pro Tensorgruppe.
- Fähigkeitsverlust bei zunehmender Störung.
- Wiederherstellungskurven.
- Vergleich der lokalen Fitness-Struktur trainierter und untrainierter Modelle.

Ergänze optional zweidimensionale Parameterschnitte entlang festgelegter Zufallsrichtungen und Richtungen zwischen bekannten Modellen.

Kennzeichne diese Darstellungen ausdrücklich als lokale Schnitte beziehungsweise Projektionen. Sie sind keine vollständigen Karten des hochdimensionalen Parameterraums.

**Abnahmepunkt B:** Es liegt ein quantitativer Bericht darüber vor, wie sich unterschiedliche Gewichtsänderungen auf die Modellleistung auswirken.

---

# Teil C – Evolution Strategies

### 17. Evolution Strategies Engine

Implementiere eine populationsbasierte Evolution-Strategies-Engine auf Grundlage von Qiu et al.

Die bisherige Standard Evolution arbeitet hauptsächlich durch Auswahl erfolgreicher Individuen und anschließende Mutation.

Evolution Strategies soll dagegen aus den Bewertungen mehrerer gestörter Modelle eine gemeinsame Verbesserungsrichtung berechnen.

### 18. Mathematisches Verfahren

Verwende zunächst eine kontinuierliche FP32-Referenzimplementierung entsprechend der Forschungsarbeit.

Für einen aktuellen Parametervektor `θ`:

1. Erzeuge N unabhängige normalverteilte Störungsvektoren `ε`.
2. Erzeuge für jeden Störungsvektor einen Modellkandidaten.
3. Bewerte sämtliche Kandidaten anhand derselben Discovery-Aufgaben.
4. Normalisiere deren Fitness-Werte.
5. Kombiniere die Störungsvektoren entsprechend ihrer normalisierten Bewertungen.
6. Aktualisiere den zentralen Parametervektor.

```text
εᵢ ~ N(0, I)

θᵢ = θ + σ × εᵢ

Rᵢ = Fitness(θᵢ)

Zᵢ = (Rᵢ − Mean(R)) / Std(R)

θ_neu = θ + α/N × Σ(Zᵢ × εᵢ)
```

Dabei bezeichnet:

- `N` die Populationsgröße.
- `σ` die Stärke der zufälligen Störungen.
- `α` die Stärke des gemeinsamen Parameterupdates.
- `Rᵢ` die Bewertung des jeweiligen Kandidaten.

Verwende zunächst die Update-Konvention der zitierten Arbeit. Weitere Varianten, beispielsweise eine explizite Skalierung durch `1/σ`, sind separat zu versionieren und zu vergleichen.

Bei einer Fitness-Standardabweichung von null darf kein undefiniertes Update entstehen. Protokolliere solche Iterationen und überspringe das Update.

Das Verfahren verwendet keine Backpropagation. Es ist dennoch eine zielgerichtete Optimierung und kann als gradientenfreies Training bezeichnet werden.

### 19. ES-Varianten

Implementiere folgende Varianten in getrennten Experimenten:

**ES-Basic**

- Unabhängige gaußverteilte Störungen.
- Z-Score-Normalisierung.
- Bewertungsgewichtetes Parameterupdate.

Diese Variante bildet die methodische Referenz.

**Antithetic ES**

- Paarweise positive und negative Störungen.
- Vergleich von `θ + σ × ε` und `θ − σ × ε`.
- Verringerung der Varianz des geschätzten Updates.

**Rank-based ES**

- Gewichtung anhand der Rangfolge der Kandidaten.
- Vergleich mit der ursprünglichen Z-Score-Normalisierung.

**Layer-scaled ES**

- Anpassung der Störungsstärke an Tensorgruppen.
- Berücksichtigung unterschiedlicher Gewichtsskalen.

**Masked ES**

- Einschränkung auf Full Model, Frozen Core oder Output-only.
- Wiederverwendung der bestehenden Parameter Mask Engine.

Die zusätzlichen Varianten sind eigene experimentelle Erweiterungen und dürfen nicht als unveränderte Reproduktion des Papers bezeichnet werden.

### 20. Kontinuierliche und diskrete Optimierung

Der vollständige Babel-Modellraum verwendet diskrete Q8-Gewichte.

Das ursprüngliche ES-Verfahren arbeitet dagegen mit kontinuierlichen Parameterwerten.

Untersuche deshalb drei getrennte Betriebsmodi.

#### Modus A – FP32 ES

- Kontinuierlicher FP32-Parametervektor.
- FP32-Störungen.
- FP32-Inference.
- Abschließende Q8-Konvertierung.

Dieser Modus dient als methodische Referenz.

#### Modus B – Latent FP32 / Q8 ES

- Kontinuierlicher FP32-Parametervektor als Optimierungszustand.
- Jeder Kandidat wird vor seiner Bewertung kanonisch in Q8 quantisiert.
- Inference erfolgt ausschließlich mit der dekodierten Q8-Version.
- Kleine kontinuierliche Updates können sich über mehrere Iterationen ansammeln.

Die bewerteten Modelle liegen vollständig innerhalb der Library of Minds. Der interne Optimierungszustand selbst muss keine gültige Babel-Adresse darstellen.

#### Modus C – Projected Q8 ES

- Zentraler Modellzustand besteht ausschließlich aus gültigen Q8-Gewichten.
- Störungen werden kanonisch auf Q8 projiziert.
- Auch der kombinierte Parameterupdate wird unmittelbar auf Q8 projiziert.
- Kein dauerhaft gespeicherter kontinuierlicher Restwert.

Dieser Modus untersucht direkte Evolution Strategies im diskreten Modellraum.

Bereits bestehende Q8-Adressen und Skalierungsfaktoren bleiben unverändert.

### 21. Untersuchung der Quantisierungseffekte

Erfasse für sämtliche ES-Modi:

- Anteil unveränderter Kandidaten nach Quantisierung.
- Anzahl tatsächlich veränderter Parameter.
- Anteil identischer Kandidatenadressen.
- Quantisierungsfehler.
- Clipping pro Tensor.
- Verlust kleiner Parameterupdates durch Rundung.
- Veränderung des zentralen Modells pro Iteration.
- Unterschiede zwischen FP32- und Q8-Leistung.

Untersuche, ob die Optimierung bereits an der diskreten Darstellung scheitert oder ob andere Ursachen dominieren.

Vergleiche Störungen sowohl in absoluten FP32-Einheiten als auch in tensorabhängigen Q8-Einheiten.

### 22. ES-Hyperparameter

Beginne mit kleinen, kontrollierten Versuchen.

Vorgeschlagene Populationsgrößen:

- 16.
- 32.
- 64.
- 128.

Untersuche unterschiedliche Störungsstärken und Lernraten in Bezug auf die typischen Gewichtsgrößen und Q8-Schrittweiten.

Definiere die konkreten Werte anhand eines dokumentierten Pilotversuchs.

Teste zunächst die grundlegende ES-Variante. Erweitere die Versuchsreihen erst, wenn die Referenzimplementierung korrekt funktioniert.

Wähle die Hyperparameter ausschließlich anhand vorab definierter Pilot- und Entwicklungsdaten.

### 23. ES-Positive-Control

Bevor Evolution Strategies auf zufällige Transformer angewendet wird, muss die Engine an einfachen, nachvollziehbaren Optimierungsproblemen überprüft werden.

Verwende:

1. Eine einfache quadratische Zielfunktion.
2. Ein kleines lineares Klassifikationsproblem.
3. Einen eingefrorenen Transformer mit optimierbarem Output Head.
4. Ein gezielt beschädigtes trainiertes Referenzmodell.
5. Einen vollständig untrainierten Transformer.

Prüfe die Richtung und Größenordnung berechneter Updates zusätzlich anhand einer unabhängigen Python-Referenz.

Ein Fehlschlag auf den einfachen Kontrollproblemen muss vor weiteren Transformer-Experimenten untersucht werden.

### 24. ES-Performance

Verwende deterministische Störungs-Seeds.

Erzeuge die Störungsvektoren bei Bedarf erneut, anstatt sämtliche Populationen dauerhaft im Speicher zu halten.

Berücksichtige:

- Wiederverwendung vorhandener Modellstrukturen.
- Wiederverwendung von Parameterpuffern.
- Effiziente Normalverteilungsgenerierung.
- Deterministische Reduktionsreihenfolge.
- Native Parallelisierung.
- Output-only-Caching.
- Begrenzte Speicherbudgets.

Stelle sicher, dass der Ausgangsparametervektor bei der Bewertung einzelner Kandidaten unverändert bleibt.

Vermeide numerische Drift durch wiederholtes Addieren und Subtrahieren von Störungen.

Exportiere den zentralen Modellzustand und alle notwendigen Seeds, Hyperparameter und Bewertungsdaten zur Rekonstruktion des Experiments.

**Abnahmepunkt C:** Evolution Strategies ist mathematisch korrekt implementiert, kontrolliert getestet und sowohl in FP32 als auch mit Q8-Bewertung experimentell untersucht.

---

# Teil D – Subspace Selection & Random Transformer Analysis

### 25. Hidden State Explorer

Erweitere die Rust-Inference-Engine um einen optionalen diagnostischen Zugriff auf interne Repräsentationen.

Erfasse:

- Token Embeddings.
- Position Embeddings.
- Kombinierte Eingaberepräsentationen.
- Hidden States nach Transformer-Block 1.
- Hidden States nach Transformer-Block 2.
- Repräsentationen unmittelbar vor dem Output Head.
- Optional Attention-Matrizen.

Der normale Inference-Pfad darf durch die diagnostische Erweiterung nicht verändert werden.

Verwende ausschließlich definierte Prompts und nachvollziehbare Modellzustände.

### 26. Principal Component Analysis

Untersuche entsprechend Zhong & Andreas, ob brauchbare Modellberechnungen in niedrigdimensionalen Teilräumen der internen Repräsentationen stattfinden.

Verwende Principal Component Analysis (PCA) auf den erfassten Aktivierungen.

Untersuche insbesondere die ersten:

- 1 Hauptkomponente.
- 2 Hauptkomponenten.
- 4 Hauptkomponenten.
- 8 Hauptkomponenten.
- 16 Hauptkomponenten.
- 32 Hauptkomponenten.

Die interne Repräsentation der bestehenden Architektur besitzt 64 Dimensionen.

Erfasse:

- Erklärte Varianz.
- Effektiven Rang.
- Kumulative erklärte Varianz.
- Trennbarkeit unterschiedlicher Antwortklassen.
- Unterschiede zwischen trainierten und untrainierten Modellen.

Vergleiche:

- Zufällige Transformer.
- Output-only-Modelle.
- Trainierte Frozen-Core-Modelle.
- Vollständig trainierte Modelle.
- Evolutionäre Gewinner.
- ES-Gewinner.

Unterscheide explizit zwischen niedrigdimensionalen, über mehrere Neuronen verteilten Repräsentationen und der bloßen Aktivität weniger einzelner Neuronen.

### 27. Subspace Selection Analysis

Untersuche, welche internen Repräsentationen mit der Aufgabenleistung zusammenhängen.

Verwende:

- PCA-basierte Projektionen.
- Zufällige orthogonale Projektionen.
- Auswahl einzelner Neuronen.
- Gezieltes Entfernen bestimmter Hauptkomponenten.
- Kontrollierte Veränderungen der ausgewählten Repräsentationen.

Prüfe, wie sich diese Eingriffe auf die tatsächlich erzeugten Antworten auswirken.

Eine hohe erklärte Varianz allein beweist nicht, dass die entsprechenden Komponenten für die Aufgabe relevant sind.

Führe ergänzend einfache diagnostische Readout-Experimente durch, beispielsweise lineare Klassifikatoren auf eingefrorenen Hidden States.

Unterscheide:

- Informationen, die bereits in der internen Repräsentation vorhanden sind.
- Informationen, die sich durch einen optimierten Output Head zugänglich machen lassen.
- Informationen, die erst durch geeignete Eingabe-Embeddings entstehen.

Trainierte diagnostische Readouts gelten als separat gekennzeichnete Referenzexperimente und nicht als zufällige Modellfunde.

### 28. Low-Dimensional Parameter Search

Untersuche zusätzlich, ob sich die Suche selbst auf niedrigdimensionale Parameterteilräume beschränken lässt.

Dies ist eine eigene Forschungshypothese, inspiriert durch die Arbeit von Zhong & Andreas.

Unterscheide:

- Niedrigdimensionale interne Aktivierungsräume.
- Niedrigdimensionale Parameterupdate-Räume.

Beide Konzepte sind nicht identisch.

Verwende eine feste, deterministisch erzeugte Projektionsmatrix:

```text
θ = θ₀ + B × z
```

Dabei ist:

- `θ₀` das Ausgangsmodell.
- `B` eine festgelegte Projektionsbasis.
- `z` ein kleiner optimierbarer Parametervektor.

Vorgeschlagene Suchdimensionen:

- 16.
- 64.
- 256.
- 1.024.
- Vollständiger Parameterraum als Referenz.

Untersuche zunächst zufällige normierte Projektionsbasen und anschließend geeignete, aus Discovery-Daten abgeleitete Basen.

Verwende keine Informationen aus unabhängigen Testdatensätzen zur Konstruktion der Basis.

Vergleiche die Teilraumsuche mit direkten Parameterupdates unter identischen logischen Evaluationsbudgets.

Das resultierende Modell muss als vollständige Q8-Adresse exportierbar sein.

**Abnahmepunkt D:** Es liegt eine nachvollziehbare Untersuchung darüber vor, welche internen Repräsentationen zufällige Transformer besitzen und ob diese Erkenntnisse die Suche praktisch verbessern können.

---

# Teil E – MAP-Elites Failure Analysis

### 29. Analyse der bisherigen Ergebnisse

Phase 7.3 zeigte, dass Random Search pro Lauf mehr Atlas-Zellen belegt als MAP-Elites.

Untersuche insbesondere folgende mögliche Ursachen:

- Zu kleine lokale Mutationen.
- Zu geringe Mutationsstärke.
- Unzureichende globale Exploration.
- Ungeeignete Elternauswahl.
- Zu grobe Atlas-Auflösung.
- Stark unausgewogene Verteilung der Verhaltensmerkmale.
- Zu geringer Unterschied zwischen benachbarten Modellen.
- Ungeeignete Kombination aus Verhaltensmerkmalen und Qualitätsmetrik.

Behandle diese Ursachen als Hypothesen und nicht als bereits nachgewiesene Erklärungen.

### 30. Multi-scale Mutation

Ergänze MAP-Elites und Standard Evolution um unterschiedliche Mutationsskalen.

Ein Suchlauf soll sowohl lokale Verbesserungen als auch größere Sprünge ermöglichen.

Beispielhafte Operatoren:

- Einzelgewicht-Mutation.
- Kleine lokale Mutation.
- Mittlere Mutation.
- Große Mutation.
- Tensorweise Neuinitialisierung.
- Globale Zufallsstichprobe im erlaubten Parameterbereich.

Untersuche feste Mischungsverhältnisse und dokumentiere die tatsächlich verwendeten Operatoren.

Verwende zunächst vorab festgelegte Wahrscheinlichkeiten.

Adaptive Operatorauswahl ist erst als zusätzlicher Versuchsarm vorgesehen.

### 31. Immigrant Rate Analysis

Untersuche die Auswirkungen zusätzlicher zufälliger Modelle innerhalb der Suchverfahren.

Vorgeschlagene Raten:

- 0 %.
- 10 %.
- 25 %.
- 50 %.

100 % unabhängige Zufallsstichproben dienen als Random-Search-Kontrolle.

Jeder neue Kandidat wird vollständig auf das Rechenbudget angerechnet.

Verwende bei eingeschränkten Suchräumen die bestehenden Frozen-Core-Masken.

### 32. Behavioral Atlas Sensitivity

Behalte das bestehende 10×10-Raster als primäre Vergleichsgrundlage bei.

Untersuche zusätzlich in separat ausgewiesenen Analysen:

- Unterschiedliche Rasterauflösungen.
- Alternative Verhaltensachsen.
- Allgemeine Eingabesensitivität statt ausschließlich korrekter Reaktionen.
- Answer Mass.
- Conditional Accuracy.
- Output Diversity.
- Positionsempfindlichkeit.

Prüfe, ob die bisherige Atlas-Definition nahezu sämtliche untrainierten Modelle in wenigen Zellen zusammenfasst und dadurch informative Unterschiede nicht ausreichend sichtbar macht.

Alternative Atlas-Definitionen müssen vor den jeweiligen Vergleichsversuchen festgelegt werden.

Eine höhere Abdeckung durch eine veränderte Rasterdefinition darf nicht als Verbesserung des Suchverfahrens dargestellt werden.

### 33. MAP-Elites-Vergleich

Vergleiche unter gleichen Bedingungen:

- Random Search.
- Standard Evolution.
- Ursprüngliches MAP-Elites.
- MAP-Elites mit Multi-scale Mutation.
- MAP-Elites mit zufälligen Neuzugängen.
- Standard Evolution mit entsprechenden Multi-scale-Mutationen.

Halte Bewertungsregeln, Discovery-Datensätze, Ausgangsverteilungen und Rechenbudgets konstant.

Verwende passive Vergleichsatlanten auch für Verfahren, die nicht anhand eines Atlas optimieren.

Erfasse:

- Belegte Zellen pro Lauf.
- Gesamte Abdeckung über alle Läufe.
- QD Score.
- Beste Aufgabenleistung.
- Mittlere Qualität der Zell-Eliten.
- Zahl neu entdeckter Zellen pro Rechenbudget.
- Anteil der Mutationen, die einen Zellwechsel erzeugen.
- Beitrag jedes Mutationsoperators.
- Unabhängige Generalisierungsleistung.

Unterscheide konsequent zwischen der Abdeckung eines einzelnen Laufs und der vereinigten Abdeckung mehrerer Läufe.

**Abnahmepunkt E:** Es ist untersucht, ob Mutationsgrößen, globale Stichproben oder Atlas-Definitionen die bisherige Unterlegenheit von MAP-Elites erklären können.

---

# Teil F – Wissenschaftliche Vergleichsexperimente

### 34. Versuchsübersicht

Führe die Forschung in aufeinander aufbauenden Experimenten durch.

| Experiment | Schwerpunkt |
|---|---|
| Q – Benchmark & Fitness | Ursachen irreführender Modellbewertungen |
| R – Fitness Landscape | Lokale Struktur des Parameterraums |
| S – Mutation Scaling | Geeignete Mutationsgrößen und -stärken |
| T – Reverse Search | Robustheit und Wiederherstellung brauchbarer Modelle |
| U – Evolution Strategies | Vergleich neuer populationsbasierter Optimierung |
| V – Quantization | FP32- und Q8-Optimierbarkeit |
| W – Subspace Selection | Niedrigdimensionale Repräsentationen und Suchräume |
| X – MAP-Elites Analysis | Ursachen geringer Verhaltensabdeckung |
| Y – Final Comparison | Vergleich ausgewählter Verfahren und Generalisierung |

Jedes Experiment muss eine klar definierte Forschungsfrage besitzen.

Vermeide einen vollständigen kombinatorischen Versuch über alle Parameter, Verfahren und Modelle. Verwende zunächst Pilotversuche und anschließend vorab festgelegte Hauptvergleiche.

### 35. Experiment Y – Final Comparison

Vergleiche mindestens folgende Verfahren:

| Verfahren | Funktion |
|---|---|
| Random Search | Globale Stichprobensuche |
| Standard Evolution | Bisherige Referenz |
| Multi-scale Evolution | Unterschiedliche Mutationsgrößen |
| MAP-Elites | Quality-Diversity-Referenz |
| Improved MAP-Elites | Beste vorab ausgewählte Variante |
| FP32 ES | Kontinuierliche ES-Referenz |
| Q8-evaluated ES | Evolution Strategies mit Q8-Bewertung |
| Low-dimensional ES | Evolution Strategies in eingeschränkten Suchräumen |

Ergänze nur solche Varianten, deren technische Korrektheit und Nutzen im Pilotversuch ausreichend untersucht wurden.

Vergleiche nach Möglichkeit:

- Full Model.
- Frozen Core.
- Output-only.

Die primären Vergleiche müssen von untrainierten Ausgangsmodellen starten.

Recovery- und referenzgestützte Experimente bleiben getrennte Versuchsgruppen.

Ein FP32-Verfahren darf nur hinsichtlich seiner Q8-Fähigkeiten mit der Complete Babel Library verglichen werden, nachdem sein resultierendes Modell kanonisch quantisiert und erneut bewertet wurde.

### 36. Rechenbudgets

Verwende zunächst folgende Größenordnungen:

| Stufe | Logische Logit-Berechnungen |
|---|---:|
| Smoke Test | 1.000 |
| Pilot | 10.000 |
| Hauptvergleich | 100.000 |
| Erweiterter Vergleich | 240.000 |
| Optionaler Skalierungsversuch | 1.000.000 |

Passe die tatsächlichen Budgets an vollständige Kandidatenbewertungen und ES-Populationen an.

Verwende pro Vergleich möglichst identische tatsächlich verbrauchte Budgets.

Sofern ein vollständiger ES-Iterationsschritt nicht mehr innerhalb des verbleibenden Budgets durchgeführt werden kann, muss das Verfahren kontrolliert stoppen.

Führe zunächst einen Hardware- und Speicherpilot durch.

Berücksichtige insbesondere die bisherigen Archivgrenzen und die Kosten dichter ES-Parameterupdates.

Eine Million Logit-Berechnungen soll nur dann verwendet werden, wenn die Ergebnisse kleinerer Versuche eine weiterführende Untersuchung begründen.

### 37. Faire Vergleiche

Vergleiche die Verfahren anhand mehrerer Kostengrößen:

- Logische Logit-Berechnungen.
- Tatsächliche Transformer-Aufrufe.
- Output-Head-Berechnungen.
- Verarbeitete Promptbytes.
- Eindeutige Modellkandidaten.
- Aufwand der Kandidatengenerierung.
- Parameterupdate-Kosten.
- Aktive Berechnungsdauer.
- Speicherverbrauch.
- Unabhängige Aufgabenleistung.

Alle zusätzlichen Bewertungen müssen berücksichtigt werden, insbesondere:

- Bewertung zentraler ES-Modelle.
- Berechnung zusätzlicher Fitness-Metriken.
- Bewertung von Mutationsstörungen.
- Adaptive Parameterentscheidungen.
- Wiederholte Kandidatenbewertungen.

Protokolliere Cache-Treffer, vermiedene Inference-Aufrufe und identische Q8-Adressen separat.

Ein Vorteil bei der Anzahl logischer Bewertungen ist nicht automatisch ein Vorteil bei tatsächlicher Laufzeit.

### 38. Seeds und Reproduzierbarkeit

Verwende zunächst die sechs etablierten Initialisierungs-Seeds:

```text
226
7
73
733
7333
73333
```

Trenne:

- Modellinitialisierung.
- Suchseed.
- Mutationsseed.
- Störungsseed.
- Datensatzseed.
- Projektionsseed.
- Referenztrainingsseed.

Verwende mehrere unabhängige Suchläufe pro Konfiguration, soweit das Rechenbudget dies erlaubt.

Vergleiche gepaarte Ausgangsbedingungen.

Berichte:

- Median.
- Minimum und Maximum.
- Streuung.
- Einzelergebnisse.
- Gepaarte Leistungsunterschiede.
- Geeignete Konfidenzintervalle.

Eine einzelne erfolgreiche Initialisierung darf nicht als allgemeiner Vorteil eines Suchverfahrens ausgegeben werden.

### 39. Unabhängige Generalisierung

Verwende neue, vorab reservierte Testdatensätze.

Unterscheide:

- Neue Tags.
- Neue Formulierungen.
- Andere Trennzeichen.
- Andere Reihenfolge.
- Andere Eingabesymbole.
- Andere Zielkodierungen.
- Gemeinsame Änderungen von Ein- und Ausgabe.

Berücksichtige bekannte Einschränkungen der bisherigen Referenzmodelle.

Die bereits veröffentlichten Testdatensätze der Phasen 7.1 bis 7.3 gelten nicht mehr als vollständig unabhängige Bestätigung.

Lege die zu testenden Finalisten vor Öffnung der Held-out-Daten fest.

Verwende bei methodischen Verbesserungen nach einem abgeschlossenen Test neue unabhängige Bestätigungsdaten.

### 40. Entscheidungskriterien

Lege vor den Hauptversuchen konkrete Entscheidungskriterien fest.

**Evolution Strategies wird weiterverfolgt, wenn:**

- Die Kontrollprobleme korrekt gelöst werden.
- Ein reproduzierbarer Vorteil bei Aufgabenleistung, Rechenaufwand oder Recovery nachgewiesen wird.
- Der Vorteil nicht ausschließlich auf trainierten Ausgangsmodellen beruht, sofern Aussagen über die untrainierte Suche getroffen werden.

**Frozen Core wird weiterverfolgt, wenn:**

- Die eingeschränkte Suche einen nachvollziehbaren Qualitäts- oder Effizienzgewinn zeigt.
- Oder die Subspace-Analyse einen konkreten, überprüfbaren neuen Suchansatz liefert.

**MAP-Elites wird als Optimierungsverfahren weiterverfolgt, wenn:**

- Die Abdeckung bei vergleichbarem Budget verbessert wird.
- Oder besonders interessante und unabhängig überprüfbare Verhaltensweisen gefunden werden.

Der Behavioral Atlas kann unabhängig davon als diagnostisches Werkzeug erhalten bleiben.

**Curriculum Search wird begonnen, wenn:**

- Die bisherigen Suchprobleme ausreichend charakterisiert wurden.
- Eine geeignete Bewertungsmethodik vorliegt.
- Ein belastbares Kontrollproblem für die nächste Phase definiert ist.

Ein positiver Nachweis generalisierbarer Fähigkeiten ist nicht zwingend erforderlich, um mit einer klar begründeten Folgephase fortzufahren.

---

# Teil G – Integration, Qualitätssicherung und Abschluss

### 41. Erweiterung des Research Lab

Ergänze nach erfolgreicher nativer Validierung geeignete Forschungsfunktionen im bestehenden Research Lab.

**Fitness Landscape Lab**

- Modell auswählen.
- Mutationsgröße und -stärke konfigurieren.
- Nachbarschaft untersuchen.
- Fitness-Verteilungen visualisieren.

**Reverse Search Lab**

- Referenzmodell auswählen.
- Gewichte kontrolliert verändern.
- Fähigkeitsverlust messen.
- Wiederherstellung untersuchen.

**Evolution Strategies Lab**

- ES-Verfahren auswählen.
- FP32- oder Q8-Modus auswählen.
- Population, Störungsstärke und Lernrate konfigurieren.
- Entwicklung der zentralen Modellleistung verfolgen.

**Subspace Lab**

- Interne Repräsentationen untersuchen.
- PCA-Ergebnisse visualisieren.
- Teilraumdimension konfigurieren.
- Modellgruppen vergleichen.

**Behavioral Atlas Lab**

- Mutationsskalen vergleichen.
- Immigrant Rate konfigurieren.
- Ursprüngliches und erweitertes MAP-Elites vergleichen.

Priorisiere zunächst native wissenschaftliche Experimente. Vermeide umfangreiche UI-Entwicklung für Verfahren, deren Nutzen noch ungeklärt ist.

### 42. Vorgeschlagene Projektstruktur

```text
engine/
├── src/
│   ├── evolution/
│   │   ├── strategies.rs
│   │   ├── es_noise.rs
│   │   └── es_update.rs
│   ├── landscape/
│   │   ├── mod.rs
│   │   ├── neighborhood.rs
│   │   ├── perturbation.rs
│   │   └── recovery.rs
│   ├── subspace/
│   │   ├── mod.rs
│   │   ├── activations.rs
│   │   └── projection.rs
│   └── bestehende Engine
├── examples/
│   └── search_failure_study.rs
└── tests/

tests/reference/
├── evolution_strategies_reference.py
├── fitness_landscape_reference.py
└── subspace_analysis.py

docs/
├── search-failure-analysis.md
├── fitness-landscape.md
├── evolution-strategies.md
├── subspace-selection.md
└── results/
    └── phase7-4/
```

Die Struktur dient als Orientierung. Nutze bestehende Module und vermeide doppelte Implementierungen.

### 43. Automatisierte Tests

Implementiere Tests für:

- Korrekte Benchmark- und Kontrollaufgaben.
- Reihenfolgeunabhängige Paartreffer.
- Fitness-Berechnungen.
- Deterministische Störungsvektoren.
- Korrekte Z-Score-Normalisierung.
- Korrekte bewertungsgewichtete Parameterupdates.
- Behandlung identischer Fitness-Werte.
- Übereinstimmung mit unabhängigen Python-Referenzen.
- Unveränderte eingefrorene Parameter.
- Korrekte FP32- und Q8-Projektion.
- Reproduzierbare Quantisierung.
- Korrekte Distanzberechnungen.
- Unveränderte Referenzmodelle.
- Rekonstruktion von Mutationsketten.
- Korrekte Berechnung interner Repräsentationen.
- Einhaltung der Rechen- und Speicherbudgets.
- Deterministische Wiederaufnahme von Experimenten.
- Import und Export vollständiger Modelladressen.
- Rust- und WASM-Übereinstimmung für integrierte Funktionen.
- Unveränderte Funktionalität der bisherigen Entwicklungsphasen.

### 44. Wissenschaftliche Dokumentation

Dokumentiere pro Experiment:

- Forschungsfrage.
- Verwendete wissenschaftliche Grundlage.
- Hypothese.
- Git-Commit.
- Algorithmusversion.
- Modellarchitektur.
- Adressversion.
- Ausgangsmodelle.
- Sämtliche Seeds.
- Fitness-Definition.
- Datensatzversion.
- Hyperparameter.
- Rechenbudgets.
- Tatsächlichen Ressourcenverbrauch.
- Vollständige Modelladressen.
- FP32-Optimierungszustände, sofern erforderlich.
- Rohdaten.
- Statistische Auswertung.
- Einschränkungen.
- Positive und negative Ergebnisse.

Veröffentliche reproduzierbare Versuchsergebnisse und vollständige Experimentarchive.

Unterscheide eindeutig zwischen bestätigten Erkenntnissen, plausiblen Erklärungen und noch ungeprüften Hypothesen.

### 45. Definition of Done

Phase 7.4 gilt als abgeschlossen, wenn:

- Die bisherigen Benchmark- und Fitness-Probleme untersucht wurden.
- Positionsabhängige Antwortstrategien zuverlässig erkannt werden.
- Die lokale Fitness Landscape verschiedener Modelltypen untersucht wurde.
- Unterschiedliche Mutationsgrößen kontrolliert verglichen wurden.
- Reverse Search und Recovery-Experimente durchgeführt wurden.
- Evolution Strategies mathematisch korrekt implementiert wurde.
- FP32- und Q8-Optimierung verglichen wurden.
- Subspace Selection und interne Repräsentationen untersucht wurden.
- Ursachen der geringen MAP-Elites-Abdeckung experimentell geprüft wurden.
- Ausgewählte Suchverfahren unter fairen Bedingungen verglichen wurden.
- Unabhängige Generalisierungstests vorliegen.
- Reproduzierbare Experimentarchive veröffentlicht wurden.
- Automatisierte Tests erfolgreich sind.
- Eine begründete Empfehlung für Phase 7.5 vorliegt.

Ein wissenschaftlicher Durchbruch ist keine Abschlussvoraussetzung.

Auch die belastbare Eingrenzung der Ursachen erfolgloser Suchverfahren stellt einen erfolgreichen Forschungsabschluss dar.

### 46. Abgrenzung

Folgende Aufgaben sind nicht Bestandteil von Phase 7.4:

- Curriculum Search.
- Größere Transformer-Architekturen.
- Allgemeine Sprachmodellfähigkeiten.
- Verteilte Modellsuche.
- Öffentlicher Modellkatalog.
- Umfangreiche GPU-Infrastruktur.

Diese Aufgaben werden erst nach Auswertung der Ergebnisse erneut priorisiert.

### 47. Entwicklungsreihenfolge

1. Phase-7.3-Stand und Forschungsarbeiten abgleichen.
2. Benchmark- und Fitness-Diagnostik durchführen.
3. Neue positive Referenzkontrollen erstellen.
4. Fitness Landscape und Mutationsgrößen untersuchen.
5. Reverse Search und Recovery durchführen.
6. Evolution Strategies implementieren und validieren.
7. FP32- und Q8-Optimierung vergleichen.
8. Subspace Selection und Parameterteilräume untersuchen.
9. MAP-Elites mit unterschiedlichen Explorationsverfahren testen.
10. Ausgewählte Verfahren vergleichend untersuchen.
11. Unabhängige Generalisierung überprüfen.
12. Ergebnisse dokumentieren, veröffentlichen und Phase 7.5 bewerten.

Jeder größere Forschungsschritt erhält einen eigenen Zwischenbericht.

### 48. Abschlussbericht

Beantworte zum Abschluss insbesondere:

1. Warum waren die bisherigen Suchverfahren so wenig erfolgreich?
2. Welche Rolle spielen Mutationsgröße und Mutationsstärke?
3. Ist die lokale Fitness Landscape für gezielte Optimierung geeignet?
4. Welche Auswirkungen hat Q8 auf die Optimierung?
5. Können Evolution Strategies die bisherigen Verfahren übertreffen?
6. Sind niedrigdimensionale Repräsentationen praktisch nutzbar?
7. Warum erreicht MAP-Elites bisher weniger Verhaltensbereiche?
8. Welche Verfahren liefern die besten unabhängigen Ergebnisse?
9. Welche Hypothesen wurden bestätigt, widerlegt oder bleiben offen?
10. Wie sollte Phase 7.5 gestaltet werden?

Priorisiere wissenschaftlichen Erkenntnisgewinn gegenüber einer bloßen Erweiterung der Software.

**Library of Minds – Phase 7.4: Understanding the Search Space Before Searching Further.**