# Harness RSI con SIM — primer loop real (LongMemEval-S evolve, 27-nov-2026)

ArXiv:2611.18856 aplicado a `m3-glm-protocol`. Política congelada (glm-5.3-flash, escalera), juez glm-5.4,
proponente/selector glm-5.4. 10 rondas, k=5, condición `full`, réplica obligatoria del finalista.
H_0 = `800×16` (el intento que pasó la regla del mismo día). Held-out **no leído**.

## Trayectoria (250 preguntas evolve)

```
ronda  H_t        candidatos  filtro-LLM   mejor candidato (Δpp, p1)   réplica   decisión
r00    207/250        5           0          +2.4  0.164               +2.0     ACEPTA c1
r01    211/250        5           0          +2.0  0.113                0.0     conserva
r02    207/250        5           0          +2.8  0.084               +4.4     ACEPTA c1
r03    215/250        5           0          +0.8  0.402               -2.4     conserva
r04    208/250        5           1          -0.8  0.613                 -      conserva
r05    216/250        5           1           0.0  0.500                 -      conserva
r06    209/250        5           1          +0.4  0.500                0.0     conserva
r07    212/250        5           1          +1.2  0.304               -1.2     conserva
r08    211/250        5           0          +1.6  0.227                0.0     conserva
r09    210/250        5           0          +1.6  0.227               -0.4     conserva
```

50 candidatos propuestos, 4 rechazados por el filtro LLM (tres de ellos citando el SIM), 46 evaluados,
8 réplicas. Δ de los 46 evaluados: media −0,12 pp (21 positivos, 5 nulos, 20 negativos): sin selector,
aceptar al mejor por rollout único habría sido una moneda.

## Edits aceptados (predicho vs observado)

1. r00 · `ABSTAIN_MISSING` · `protocol/prompts.py`: escotilla de abstención estrecha (decir "no fue
   mencionado" solo si la entidad pedida no aparece en absoluto). Predijo 9 arreglos. Observado:
   rollout 1 +16/−10, réplica +16/−11 → agrupado +11 neto, Δ̄ +2,2 pp, p1 0,085.
2. r02 · `EVIDENCE_TRUNCATED` · `M3_FULL_MAX_CHARS=24000` (de 16k): las sesiones escaladas se
   renderizan enteras. Predijo 4. Observado: +13/−6 y +18/−7 → agrupado +18 neto, Δ̄ +3,6 pp, p1 0,005.

Previo al loop (semilla): `M3_BLOCK_MAX_CHARS=800`, `M3_BLOCK_MAX_TURNS=16` — mismo día 192→202,
+25/−15, Δ +4,0 pp, p1 0,077; consistente en 4 celdas +10/−3; arregla 9/18 errores de truncamiento en
ambos rollouts (ruido: 2).

H_3 = H_0 + los dos edits. Siete re-evaluaciones de H_3 hoy: 215, 208, 216, 209, 212, 211, 210
(media 211,6 = 84,6 %). H_0 evaluado: 207 (201/202 en las corridas previas). Efecto aceptado acumulado
por estimación pareada: +2,2 y +3,6 pp; contra el harness publicado (`400×14`, 197/250): ~+6 pp.

## Ruido, medido

- Mismo harness, corridas distintas: 201/202/207 (800×16), 207/211/207 (H_1), banda ±4 preguntas.
- La base publicada vs la base replicada el mismo día: −2,0 pp. Por eso toda aceptación se decide
  pareada y en la misma hora, y todo finalista se replica.
- ~10 % de las preguntas flipan entre dos corridas (46 de 250 volátiles en las 4 celdas).

## Regla del selector

Acepta solo si Δ>0 en **todos** los rollouts y el McNemar exacto unilateral agrupado < 0,10; si no,
H_t+1 = H_t. Ocho rondas conservaron: en cada una el mejor candidato por rollout único dio entre
+0,4 y +2,0 pp y su réplica 0,0 o negativa.

## Errores del camino (corregidos en main)

- Rondas 4–9 de la primera pasada perdidas: `max_tokens=7000` con archivos completos cortó el JSON
  del proponente; el loop había pagado la evaluación de H_t cada vez (PR #7: proponer primero,
  16k + reintentos compactos, ids secuenciales). Una caída por `summary.json` fuera de `h/` (PR #8).
- El pareado contaba filas en error como "mal" (PR #5).

## Costo

70 evaluaciones, 17.500 filas, 134,5 M tokens de prompt + 3,0 M de completion, 0 filas en error;
~1,9 M tokens de prompt y ~8 min por evaluación de 250 preguntas. Precio/cupo de la cuenta no verificados.

## Qué NO prueba

- El held-out no se leyó: la validación fuera de evolve está pendiente (base y H_3 el mismo día).
- 10 rondas con un solo proponente y k=5 no muestran mejora continua: las dos aceptaciones salieron en
  las rondas 0 y 2; de la 3 a la 9, nada superó el ruido con réplica. H_3 es un óptimo local para lo que
  este proponente genera.
- El edit 1 (abstención) tiene evidencia modesta (p1 0,085); el 2 y el previo son sólidos.

Artefactos: `sim.json` (SIM con 3 intentos), `ledger.jsonl` (10 rondas). Corrida completa en
`scratch/m3sim/runs/loop_full_v1/`.
