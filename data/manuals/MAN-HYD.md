---
doc_id: MAN-HYD
title: HP-250 Hydraulic Press - Troubleshooting Guide
doc_type: manual
revision: C
published: 2024-03-15
categories: HYD
synthetic: true
---
# HP-250 Hydraulic Press - Troubleshooting Guide

> SYNTHETIC DOCUMENT created for the Rootline prototype. It does not describe any real product.

## 1 Scope and safety

Covers the HP-250 250-tonne hydraulic presses (HYD-PR line). Stored hydraulic energy is
dangerous: depressurise the system and discharge accumulators before opening any line. Never
work under a raised ram without mechanical blocking.

## 2 Error code overview

| Code | Meaning | Section |
|------|---------|---------|
| E-HYD-201 | Pressure drop during hold phase | 3.1 |
| E-HYD-205 | Oil over-temperature (> 60 C) | 3.2 |
| E-HYD-210 | Pump cavitation or abnormal pump noise | 3.3 |
| E-HYD-220 | Ram position deviation | 3.4 |

## 3.1 E-HYD-201 Pressure drop during hold

The press raises E-HYD-201 when hold pressure falls more than 8 % below setpoint. The shape of
the pressure decay is the most useful discriminator:

- **RC-HYD-SEAL-WEAR** - Internal leakage across the main piston seal. Indicators: pressure
  decays steadily and roughly linearly during the whole hold, the decay rate is worse when the
  oil is warm (above 50 C), the ram creeps down slowly, the rod-end port feels warm.
- **RC-HYD-VALVE-CONTAM** - Check or proportional valve held partly open by particles.
  Indicators: decay is erratic or step-like and varies from cycle to cycle, oil cleanliness is
  worse than ISO 4406 18/16/13, filter change overdue.
- **RC-HYD-ACCUM-PRECHARGE** - Low nitrogen precharge in the hold accumulator. Indicators: a sharp
  dip in the first 1-2 seconds of the hold followed by a stable pressure, the pump cycles more
  often than usual, precharge below the 90 bar minimum
  (nominal 100 bar) when checked with the charging kit.

Checks:
1. Record the hold pressure curve at 10 ms resolution and classify the decay shape.
2. Take an oil sample for particle count.
3. Check accumulator precharge with the system depressurised.

## 3.2 E-HYD-205 Oil over-temperature

- **RC-HYD-COOLER-FOULED** - Oil/water cooler fouled. Indicators: cooling water temperature
  difference across the cooler below 3 K, oil temperature rises slowly over the shift, worse in
  summer.
- **RC-HYD-RELIEF-STUCK** - Main relief valve partly open. Indicators: continuous bypass flow, a
  hissing sound at the valve block, pressure cannot reach setpoint, temperature rises quickly
  even while the press is idle.

## 3.3 E-HYD-210 Pump cavitation or abnormal noise

- **RC-HYD-SUCTION-FILTER** - Clogged suction strainer. Indicators: suction vacuum below -0.3 bar,
  whining that increases with flow, foam in the tank.
- **RC-HYD-LOW-OIL** - Oil level below minimum causing air entrainment. Indicators: low level in
  the sight glass, external leaks at fittings, milky or foamy oil.

## 3.4 E-HYD-220 Ram position deviation

- **RC-HYD-LINEAR-SCALE** - Contaminated or damaged linear scale. Indicators: position jumps,
  deviation is not repeatable, read-head error counter increasing, while a dial gauge shows the
  ram at the correct mechanical position.
- **RC-HYD-VALVE-CONTAM** - Slow or erratic valve response; deviation correlates with pressure
  ripple. See section 3.1.

## 4 Oil care

Change return filters every 1000 hours. Keep oil cleanliness at ISO 4406 17/15/12 or better.
Check accumulator precharge once a year.
