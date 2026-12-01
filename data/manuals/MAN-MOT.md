---
doc_id: MAN-MOT
title: Motion Systems Guide - Robot Arms and Servo Drives
doc_type: manual
revision: B
published: 2022-09-30
categories: ROB, SRV
synthetic: true
---
# Motion Systems Guide - Robot Arms and Servo Drives

> SYNTHETIC DOCUMENT created for the Rootline prototype. It does not describe any real product.

## 1 Scope and safety

Part A covers the six-axis handling robots (ROB cells). Part B covers the servo drives of the
gantry and machine axes (SRV). Never enter a robot cell in automatic mode. Drive DC bus
capacitors stay charged for up to 5 minutes after power-off.

## 2 Error code overview

| Code | Meaning | Section |
|------|---------|---------|
| E-ROB-401 | Joint collision detected | 3.1 |
| E-ROB-410 | Encoder communication loss | 3.2 |
| E-ROB-420 | Gripper vacuum not achieved | 3.3 |
| E-ROB-430 | Brake check failed | 3.4 |
| E-SRV-801 | Drive overcurrent | 4.1 |
| E-SRV-805 | DC bus overvoltage | 4.2 |
| E-SRV-810 | Following error limit exceeded | 4.3 |
| E-SRV-820 | Encoder signal fault | 4.4 |

Drive codes E-SRV-850 to E-SRV-899 are internal drive hardware diagnostics. They have no
field-level root cause: record the code and contact the drive service team.

## 3.1 E-ROB-401 Joint collision detected

- **RC-ROB-PAYLOAD-CONFIG** - Wrong payload data (mass or centre of gravity). Indicators: false
  collisions at high acceleration, repeated at the same path points, typically after a gripper
  or tool change, no contact marks.
- **RC-ROB-REAL-COLLISION** - Physical contact with the environment. Indicators: visible marks,
  displaced fixture, a single torque spike on one joint.

## 3.2 E-ROB-410 Encoder communication loss

- **RC-ROB-ENCODER-CABLE** - Wear of the encoder cable in the dress pack. Indicators: intermittent
  loss correlated with axis 4-6 motion or specific poses, continuity breaks when the cable is
  flexed.
- **RC-ROB-ENCODER-BATTERY** - Low encoder backup battery. Indicators: the alarm appears after a
  power-off/power-on cycle, the revolution counter is lost, an earlier battery warning, battery
  voltage below 3.0 V.

## 3.3 E-ROB-420 Gripper vacuum not achieved

- **RC-ROB-SUCTION-CUP-WEAR** - Cracked or worn suction cups. Indicators: vacuum is low only on
  some cups, an audible leak at the cup lip.
- **RC-PNE-REGULATOR-DRIFT** - Vacuum ejector supply pressure below 5 bar. Indicators: all cups
  are weak at the same time. See MAN-UTL section 3.1.

## 3.4 E-ROB-430 Brake check failed

- **RC-ROB-BRAKE-WEAR** - Brake lining wear. Indicators: holding torque test below 80 %, the axis
  sags at power-off, repeated failures on the same axis.
- **RC-PLC-PSU-AGING** - Brake release voltage below 22 V from an aging 24 V supply. Indicators:
  several axes fail the check together, 24 V rail sags. See MAN-PLC section 3.3.

## 4.1 E-SRV-801 Drive overcurrent

- **RC-SRV-MOTOR-INSULATION** - Winding insulation breakdown. Indicators: trips immediately at
  enable without any motion, insulation resistance below 5 MOhm at 500 V, motor exposed to
  coolant.
- **RC-SRV-MECH-BIND** - Mechanical binding of the axis. Indicators: trips under load or at a
  specific position, motor current climbs before the trip, axis hard to move by hand.
- **RC-SRV-GAIN-TUNING** - Unstable control loop. Indicators: audible buzzing or oscillation,
  oscillating current waveform, trips started after a parameter change or autotune.

Checks:
1. Note whether the trip occurs at enable, during motion, or at a position.
2. Megger the motor windings (drive disconnected).
3. Compare current drive parameters with the last saved backup.

## 4.2 E-SRV-805 DC bus overvoltage

- **RC-SRV-BRAKE-RESISTOR** - Open braking resistor. Indicators: trips during deceleration, the
  resistor stays cold after braking, resistance measured as open circuit.
- **RC-SRV-MAINS-SURGE** - Mains overvoltage. Indicators: trips at standstill, other drives trip
  at the same moment, mains voltage above 440 V in the power quality log.

## 4.3 E-SRV-810 Following error limit exceeded

- **RC-SRV-MECH-BIND** - Error grows with speed and is consistent at one position; guide
  lubrication starved.
- **RC-SRV-GAIN-TUNING** - Oscillating error after a parameter change or autotune.
- **RC-SRV-COUPLING-SLIP** - Slipping motor-to-ballscrew coupling. Indicators: motor encoder
  position is fine but the load position lags, the witness mark on the coupling has shifted,
  error accumulates in one direction.

## 4.4 E-SRV-820 Encoder signal fault

- **RC-SRV-ENCODER-CONNECTOR** - Coolant or dirt in the encoder connector. Indicators: faults
  correlate with coolant on or washdown, green corrosion on the pins.
- **RC-SRV-ENCODER-CABLE** - Cable damage in the drag chain. Indicators: faults correlate with the
  axis travelling to its end positions.
