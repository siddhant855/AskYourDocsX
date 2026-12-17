# Aurora commissioning
Before powering the Aurora outdoor sensor, fit the blue gasket and tighten the lid to 3 Nm. The gasket prevents water ingress.

# Aurora telemetry
The default sampling interval is 15 minutes. A gateway forwards readings over MQTT. Firmware 3.2 adds a two-minute sampling option.

# Fault code E-17
Aurora displays E-17 when the inlet is obstructed. Disconnect power and clean the mesh filter. Replace the filter if the warning persists.

# Fault code E-71
Aurora code E-71 means a clock mismatch. Sync the gateway clock before reconnecting the sensor. Cleaning the inlet will have no effect.

# Aurora calibration schedule
Calibrate every 180 days in sheltered sites or every 90 days at coastal sites. The reference instrument must be an Iris meter.

# Aurora storage limits
Store unpowered sensors between 5 and 40 degrees Celsius. Relative humidity must stay below 75 percent. Operating temperature limits are specified separately.

# Aurora buffer
When the gateway loses connectivity the sensor stores up to 720 readings. Once full, the oldest reading is overwritten first.

# Aurora indicators
A pulsing amber light indicates pairing mode. A steady green light indicates successful enrolment.

# Aurora warranty
The standard hardware warranty lasts 24 months from shipment. Accidental damage is excluded. Route returns through the authorised service desk.
