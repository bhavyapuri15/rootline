---
doc_id: MAN-CNV
title: Conveyor and Vision Inspection Line Handbook
doc_type: manual
revision: A
published: 2025-01-20
categories: CNV, VIS
synthetic: true
---
# Conveyor and Vision Inspection Line Handbook

> SYNTHETIC DOCUMENT created for the Rootline prototype. It does not describe any real product.

## 1 Scope and safety

Covers the CNV transport lines and the VIS inline inspection stations. Stop and lock out the line
before reaching into the belt path. Pull cords must never be bridged.

## 2 Error code overview

| Code | Meaning | Section |
|------|---------|---------|
| E-CNV-301 | Belt mistracking | 3.1 |
| E-CNV-305 | Drive motor overload | 3.2 |
| E-CNV-310 | Photoeye blocked or timeout | 3.3 |
| E-CNV-320 | Zone speed mismatch | 3.4 |
| E-VIS-1001 | Image underexposed | 5.1 |
| E-VIS-1005 | Trigger missed | 5.2 |
| E-VIS-1010 | False reject rate high / calibration drift | 5.3 |

Line controllers with firmware 5.0 or later also report E-CNV-312 "photoeye signal margin low".
E-CNV-312 is an early warning of contaminated optics on a photoeye (RC-CNV-SENSOR-DIRTY) and
should be handled as in section 3.3.

## 3.1 E-CNV-301 Belt mistracking

- **RC-CNV-ROLLER-WEAR** - Worn or seized idler roller. Indicators: the belt drifts at the same
  location every time, the roller does not turn freely, flat spots on the roller.
- **RC-CNV-TENSION-UNEVEN** - Uneven take-up tension. Indicators: drift along the whole length,
  belt edge wear on one side, often right after a belt replacement.

## 3.2 E-CNV-305 Drive motor overload

- **RC-CNV-JAM-DEBRIS** - Jammed product or debris. Indicators: sudden current spike, visible jam,
  often after a product changeover.
- **RC-CNV-GEARBOX-LUBE** - Low or degraded gearbox lubricant. Indicators: motor current rising
  gradually over days, gearbox housing above 80 C, grinding noise.

## 3.3 E-CNV-310 Photoeye blocked or timeout

- **RC-CNV-SENSOR-DIRTY** - Dust or film on the photoeye lens or reflector. Indicators: low signal
  margin, intermittent faults, cleaning helps for a while.
- **RC-CNV-SENSOR-MISALIGN** - Photoeye or reflector knocked out of alignment. Indicators: no
  signal at all, a stable permanent fault, started after maintenance or an impact.

## 3.4 E-CNV-320 Zone speed mismatch

- **RC-CNV-VFD-PARAM** - Wrong VFD parameter set after a drive replacement. Indicators: a constant
  speed offset independent of load.
- **RC-CNV-BELT-SLIP** - Worn drive pulley lagging. Indicators: mismatch increases with load.

## 4 Conveyor preventive maintenance

Inspect idler rollers and take-up tension monthly. Clean photoeye lenses and reflectors weekly in
dusty areas such as carton erectors. Check gearbox oil level every 1000 hours.

## 5.1 E-VIS-1001 Image underexposed

- **RC-VIS-LED-DEGRADED** - Ring light output degraded. Indicators: image brightness declined
  gradually over weeks, LED operating hours above 20000.
- **RC-VIS-LENS-DIRTY** - Contamination on the lens or protective window. Indicators: sudden drop
  in brightness or contrast, halo or blur, oil mist from a nearby process.

## 5.2 E-VIS-1005 Trigger missed

- **RC-VIS-TRIGGER-WIRING** - Loose trigger input wire. Indicators: random misses, the trigger
  input LED flickers when the cable is moved.
- **RC-CNV-SENSOR-MISALIGN** - Trigger photoeye misaligned. Indicators: misses are consistent for
  small or dark products.

## 5.3 E-VIS-1010 False reject rate high

- **RC-VIS-CAMERA-MOUNT-LOOSE** - Camera bracket loose. Indicators: features shifted against the
  reference image, often after vibration or a collision with the camera guard.
- **RC-VIS-LENS-DIRTY** - Contrast loss and blur raise false rejects. See section 5.1.
