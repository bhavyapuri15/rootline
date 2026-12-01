---
doc_id: MAN-PLC
title: Control Cabinet and PLC Diagnostics
doc_type: manual
revision: F
published: 2025-05-08
categories: PLC
synthetic: true
---
# Control Cabinet and PLC Diagnostics

> SYNTHETIC DOCUMENT created for the Rootline prototype. It does not describe any real product.

## 1 Scope and safety

Covers the line PLC cabinets (PLC-A1, PLC-A2, PLC-B1), their fieldbus networks and the safety
circuits. Safety circuits must never be bridged, not even temporarily. Only qualified
electricians may work inside an energised cabinet.

## 2 Error code overview

| Code | Meaning | Section |
|------|---------|---------|
| E-PLC-701 | Fieldbus communication timeout | 3.1 |
| E-PLC-705 | Watchdog / cycle time exceeded | 3.2 |
| E-PLC-710 | 24 V supply undervoltage | 3.3 |
| E-PLC-720 | Safety circuit open | 3.4 |

CPU firmware 3.2 and later also reports E-PLC-702 "fieldbus frame errors rising" as a pre-warning
before E-PLC-701 timeouts occur. E-PLC-702 almost always indicates interference coupling into a
poorly bonded cable shield (RC-PLC-CABLE-SHIELD); follow section 3.1.

## 3.1 E-PLC-701 Fieldbus communication timeout

- **RC-PLC-CABLE-SHIELD** - Electromagnetic interference through a poorly bonded cable shield.
  Indicators: timeouts coincide with welding or other high-current loads, CRC error counters
  increase, shield not bonded at both ends.
- **RC-PLC-SWITCH-PSU** - Failing power supply of a network switch. Indicators: every device
  behind one switch drops at the same moment, the switch log shows a reboot.
- **RC-PLC-FIRMWARE-MISMATCH** - Device firmware or device description mismatch after a module
  replacement. Indicators: the device never comes online, the fault is permanent, the PLC
  diagnostic buffer shows "module mismatch".

Checks:
1. Read the CRC and frame error counters of the affected port.
2. Check whether all devices behind one switch dropped together.
3. Compare device firmware against the project configuration.

## 3.2 E-PLC-705 Watchdog / cycle time exceeded

- **RC-PLC-PROGRAM-LOOP** - A program change introduced a long or unbounded loop. Indicators: the
  alarm starts right after a download, the cycle time spikes in one routine.
- **RC-PLC-CPU-OVERLOAD** - CPU overloaded. Indicators: cycle time grows gradually, high
  communication load, many HMI connections.

## 3.3 E-PLC-710 24 V supply undervoltage

- **RC-PLC-PSU-AGING** - Aging 24 V power supply. Indicators: output sags under load, high ripple,
  unit older than 8 years, gradual onset.
- **RC-PLC-SHORT-IO** - Short circuit in field wiring. Indicators: sudden drop when one specific
  output switches, one electronic breaker channel trips.

## 3.4 E-PLC-720 Safety circuit open

- **RC-PLC-DOOR-SWITCH** - Misaligned or worn guard door switch. Indicators: trips when the door
  vibrates or is closed hard, single-channel discrepancy reported.
- **RC-PLC-ESTOP-WIRING** - Loose terminal in the emergency stop chain. Indicators: both channels
  drop together, random timing, discoloured terminal.
