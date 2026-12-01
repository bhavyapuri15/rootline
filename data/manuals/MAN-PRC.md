---
doc_id: MAN-PRC
title: Process Equipment Troubleshooting - Injection Moulding and Welding Cells
doc_type: manual
revision: B
published: 2024-10-01
categories: INJ, WLD
synthetic: true
---
# Process Equipment Troubleshooting - Injection Moulding and Welding Cells

> SYNTHETIC DOCUMENT created for the Rootline prototype. It does not describe any real product.

## 1 Scope and safety

Part A covers the INJ injection moulding machines, Part B the robotic WLD welding cells. Barrel
surfaces exceed 250 C. Welding cells must be locked out before torch maintenance.

## 2 Error code overview

| Code | Meaning | Section |
|------|---------|---------|
| E-INJ-501 | Barrel heater zone fault | 3.1 |
| E-INJ-510 | Short shot / injection pressure limit | 3.2 |
| E-INJ-520 | Mould temperature deviation | 3.3 |
| E-WLD-1101 | Wire feed fault | 4.1 |
| E-WLD-1105 | Arc instability / porosity | 4.2 |
| E-WLD-1110 | Torch collision sensor tripped | 4.3 |

## 3.1 E-INJ-501 Barrel heater zone fault

- **RC-INJ-HEATER-BAND** - Open heater band. Indicators: zone current zero, the zone cannot reach
  setpoint, band resistance open circuit.
- **RC-INJ-THERMOCOUPLE** - Loose or open thermocouple. Indicators: erratic reading, or ambient
  temperature shown while the zone is heating, temperature overshoot.

## 3.2 E-INJ-510 Short shot / injection pressure limit

- **RC-INJ-CHECK-RING** - Worn non-return (check) ring. Indicators: cushion inconsistent or
  dropping to zero, screw drifts forward during hold, part weight varies.
- **RC-INJ-MATERIAL-MOISTURE** - Wet resin. Indicators: splay or silver streaks, nozzle drool,
  dryer dew point high, started with a new material lot.

## 3.3 E-INJ-520 Mould temperature deviation

- **RC-INJ-TCU-SCALE** - Scale in the temperature control unit or mould channels. Indicators:
  reduced flow, high temperature difference across the mould, gradual onset.
- **RC-CLR-CONDENSER-DIRTY** - Chiller supply water too warm. Indicators: several machines on the
  same chiller deviate at the same time. See MAN-UTL sections 5.1 and 5.4.

## 4.1 E-WLD-1101 Wire feed fault

- **RC-WLD-LINER-WORN** - Worn or kinked liner. Indicators: high feed motor current, erratic feed,
  burnback to the contact tip.
- **RC-WLD-DRIVE-ROLL** - Worn drive roll or wrong groove. Indicators: wire slipping, metal
  shavings at the drive rolls, feed motor current normal.

## 4.2 E-WLD-1105 Arc instability / porosity

- **RC-WLD-GAS-FLOW** - Insufficient shielding gas. Indicators: porosity, flow below 12 L/min,
  cylinder low or leaking hose, drafts at the cell.
- **RC-WLD-CONTACT-TIP** - Worn contact tip. Indicators: erratic arc, oval tip bore, heavy
  spatter, tip in service for more than 8 hours.

## 4.3 E-WLD-1110 Torch collision sensor tripped

- **RC-ROB-REAL-COLLISION** - Torch struck the fixture or part. Indicators: bent torch neck, TCP
  check fails after the event.
- **RC-WLD-TORCH-SENSOR** - Faulty breakaway sensor. Indicators: trips without any contact, TCP
  check passes, sensor spring weak.
