---
doc_id: MAN-UTL
title: Plant Utilities - Compressed Air and Chiller Systems
doc_type: manual
revision: E
published: 2023-06-12
categories: PNE, CLR
synthetic: true
---
# Plant Utilities - Compressed Air and Chiller Systems

> SYNTHETIC DOCUMENT created for the Rootline prototype. It does not describe any real product.

## 1 Scope and safety

Covers the compressed air station (PNE) and the CH-series process chillers (CLR). Refrigerant
circuits may only be opened by certified refrigeration technicians. Vent compressed air lines
before disconnecting.

## 2 Error code overview

| Code | Meaning | Section |
|------|---------|---------|
| E-PNE-601 | Low supply pressure | 3.1 |
| E-PNE-610 | Compressor discharge over-temperature | 3.2 |
| E-PNE-620 | High pressure dew point | 3.3 |
| E-CLR-901 | High condenser pressure | 5.1 |
| E-CLR-905 | Low suction pressure | 5.2 |
| E-CLR-910 | Low chilled water flow | 5.3 |
| E-CLR-920 | Supply water temperature out of range | 5.4 |

## 3.1 E-PNE-601 Low supply pressure

- **RC-PNE-LEAK** - Leak in the distribution network. Indicators: compressor duty cycle above
  90 %, pressure falls on every drop, audible hissing, ultrasonic leak detector finds leaks.
- **RC-PNE-DRYER-BLOCKED** - Blocked dryer or line filter. Indicators: pressure difference across
  the dryer above 0.8 bar, compressor outlet pressure normal.
- **RC-PNE-REGULATOR-DRIFT** - Point-of-use regulator drifted or set too low. Indicators: header
  pressure normal, only one machine or one drop affected.

## 3.2 E-PNE-610 Compressor discharge over-temperature

- **RC-PNE-OIL-COOLER** - Fouled oil cooler. Indicators: temperature rises with load, dirty
  cooler fins.
- **RC-PNE-AMBIENT-VENT** - Insufficient ventilation of the compressor room. Indicators: room
  temperature above 40 C, closed or blocked louvres.

## 3.3 E-PNE-620 High pressure dew point

- **RC-PNE-DRYER-FAIL** - Refrigeration dryer failure. Indicators: dew point continuously above
  +10 C.
- **RC-PNE-DRAIN-STUCK** - Condensate drain stuck closed. Indicators: water slugs, intermittent
  dew point alarms, the drain does not cycle when tested.

## 4 Compressed air preventive maintenance

Survey the distribution network for leaks every quarter. Replace dryer prefilters every 4000 hours.
Test condensate drains weekly with the test button.

## 5.1 E-CLR-901 High condenser pressure

- **RC-CLR-CONDENSER-DIRTY** - Fouled condenser coil. Indicators: pressure rises with ambient
  temperature, visibly dirty coil.
- **RC-CLR-FAN-FAIL** - Condenser fan not running. Indicators: sudden onset, fan motor overload
  tripped.

## 5.2 E-CLR-905 Low suction pressure

- **RC-CLR-REFRIGERANT-LEAK** - Loss of refrigerant charge. E-CLR-905 indicates refrigerant loss in
  nearly all cases; arrange a leak test before any other action. Indicators: low suction
  pressure confirmed with manifold gauges, high superheat, oily residue at joints, cooling
  capacity reduced.

## 5.3 E-CLR-910 Low chilled water flow

- **RC-CLR-PUMP-FAIL** - Circulation pump not delivering. Indicators: pump current low or zero,
  no pressure difference across the pump.
- **RC-CLR-STRAINER-CLOG** - Clogged water strainer. Indicators: pressure drop across the strainer
  above 0.5 bar, flow falling gradually.

## 5.4 E-CLR-920 Supply water temperature out of range

- **RC-CLR-CONDENSER-DIRTY** - Supply temperature rises in the afternoon or at high ambient
  temperature, condenser pressure high.
- **RC-CLR-REFRIGERANT-LEAK** - Capacity loss together with low suction pressure. See 5.2.
