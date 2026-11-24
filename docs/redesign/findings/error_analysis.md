# Error analysis (default params, seed 0, minilm)

## Summary

| ds | ARI | k_gold | k_pred | noise | dominant error |
|---|---|---|---|---|---|
| aerospace | 0.557 | 8 | 6 | 0% | over-splitting |
| bit_control | 0.209 | 8 | 9 | 3% | over-splitting |
| sample | 0.523 | 12 | 11 | 5% | over-splitting |
| uav_fms_phase2_audit | 0.908 | 12 | 12 | 0% | over-splitting |
| dependency_gold | 0.164 | 5 | 25 | 1% | over-splitting |
| uav_fms_stress_600 | 0.927 | 12 | 12 | 1% | over-splitting |
| adversarial | 0.322 | 25 | 24 | 2% | over-splitting |
| promise | 0.059 | 12 | 24 | 1% | over-merging |
| multidomain | 0.696 | 24 | 23 | 0% | label ambiguity |
| uav_fms_2k | 0.963 | 17 | 18 | 0% | over-splitting |

## aerospace

n=64 ARI=0.557 k_gold=8 k_pred=6 noise=0.0%

Gold groups (size, main cluster:purity share, #clusters >=10%, noise%)

| gold | n | main | share | split | noise |
|---|---|---|---|---|---|
| Avionics | 8 | 2 | 100% | 1 | 0% |
| Control | 8 | 5 | 50% | 3 | 0% |
| Navigation | 8 | 4 | 88% | 2 | 0% |
| Power | 8 | 1 | 100% | 1 | 0% |
| Propulsion | 8 | 3 | 100% | 1 | 0% |
| Safety | 8 | 5 | 75% | 2 | 0% |
| Structural | 8 | 3 | 88% | 2 | 0% |
| Thermal | 8 | 0 | 100% | 1 | 0% |

Predicted clusters: 6; merged (majority <60%): 1
- cluster 3 (n=19): Propulsion 42%, Structural 37%, Control 11%

Separability (own = mean cos to own centroid, other = to nearest other centroid)

| gold | own | other | nearest |
|---|---|---|---|
| Avionics | 0.66 | 0.36 | Control |
| Control | 0.60 | 0.47 | Safety |
| Navigation | 0.67 | 0.40 | Control |
| Power | 0.63 | 0.35 | Control |
| Propulsion | 0.69 | 0.42 | Control |
| Safety | 0.68 | 0.53 | Control |
| Structural | 0.60 | 0.31 | Control |
| Thermal | 0.70 | 0.37 | Control |

Indistinguishable pairs (centroid cos>0.85): none

Confidently wrong rows

| text | gold | cluster majority | p |
|---|---|---|---|
| The software shall enter safe mode after detecting three consecutive watchdog timeouts. | Control | Safety | 0.98 |
| The system shall complete boot and self-test within 12 seconds of power application. | Control | Safety | 0.98 |
| The software shall record the last 256 fault events in non-volatile memory. | Control | Safety | 0.98 |
| The software shall validate uplinked commands against the allowed command table before execution. | Control | Safety | 0.98 |
| The primary structure shall survive a 15 g mechanical shock without permanent deformation. | Structural | Propulsion | 0.92 |

Verdict: over-splitting (noise 0%, over-splitting 50%, over-merging 30%, gold 0%, label 30%)

## bit_control

n=100 ARI=0.209 k_gold=8 k_pred=9 noise=3.0%

Gold groups (size, main cluster:purity share, #clusters >=10%, noise%)

| gold | n | main | share | split | noise |
|---|---|---|---|---|---|
| Built-In Test (BIT) | 25 | 0 | 44% | 3 | 0% |
| Command and Output | 10 | 3 | 50% | 4 | 0% |
| Control Algorithm | 20 | 8 | 40% | 4 | 10% |
| Data Management | 6 | 1 | 83% | 1 | 17% |
| Diagnostic and Reporting | 6 | 0 | 50% | 3 | 0% |
| Fault Detection and Health M | 15 | 7 | 47% | 4 | 0% |
| State Management | 10 | 4 | 70% | 2 | 0% |
| Timing and Performance | 8 | 8 | 88% | 2 | 0% |

Predicted clusters: 9; merged (majority <60%): 4
- cluster 2 (n=6): Built-In Test (BIT) 33%, Fault Detection and He 33%, Control Algorithm 33%
- cluster 6 (n=11): Built-In Test (BIT) 27%, State Management 27%, Fault Detection and He 18%
- cluster 7 (n=13): Fault Detection and He 54%, Built-In Test (BIT) 38%, Diagnostic and Reporti 8%
- cluster 8 (n=19): Control Algorithm 42%, Timing and Performance 37%, Fault Detection and He 11%

Separability (own = mean cos to own centroid, other = to nearest other centroid)

| gold | own | other | nearest |
|---|---|---|---|
| Built-In Test (BIT) | 0.66 | 0.59 | Fault Detection and Heal |
| Command and Output | 0.74 | 0.58 | Control Algorithm |
| Control Algorithm | 0.66 | 0.52 | Command and Output |
| Data Management | 0.74 | 0.51 | Built-In Test (BIT) |
| Diagnostic and Reporting | 0.78 | 0.66 | Built-In Test (BIT) |
| Fault Detection and Health M | 0.65 | 0.58 | Built-In Test (BIT) |
| State Management | 0.78 | 0.61 | Built-In Test (BIT) |
| Timing and Performance | 0.73 | 0.53 | Control Algorithm |

Indistinguishable pairs (centroid cos>0.85): Built-In Test (BIT)~Fault Detection and  0.89

Confidently wrong rows

| text | gold | cluster majority | p |
|---|---|---|---|
| WHEN a sensor sample is received, the software shall qualify its validity before admission to the current-cycl | Fault Detection and  | Built-In Test (BIT) | 1.00 |
| WHEN redundant qualified measurements exceed the mode-dependent disagreement tolerance for the persistence int | Fault Detection and  | Built-In Test (BIT) | 1.00 |
| WHEN sensor qualification completes, the software shall admit only valid, fresh, in-range, and source-consiste | Control Algorithm | Built-In Test (BIT) | 1.00 |
| WHEN an input sample fails qualification, the software shall exclude it from control-state updates and record  | Control Algorithm | Built-In Test (BIT) | 1.00 |
| WHEN the health-reporting interval expires, the software shall generate a coherent snapshot of mode, Built-In  | Fault Detection and  | Built-In Test (BIT) | 0.99 |

Verdict: over-splitting (noise 3%, over-splitting 94%, over-merging 49%, gold 40%, label 45%)

## sample

n=120 ARI=0.523 k_gold=12 k_pred=11 noise=5.0%

Gold groups (size, main cluster:purity share, #clusters >=10%, noise%)

| gold | n | main | share | split | noise |
|---|---|---|---|---|---|
| Communication | 10 | 8 | 60% | 4 | 0% |
| EMC | 10 | 2 | 100% | 1 | 0% |
| Environmental | 10 | 0 | 80% | 3 | 0% |
| HMI | 10 | 7 | 50% | 4 | 10% |
| Mechanical | 10 | 1 | 70% | 2 | 20% |
| Navigation | 10 | 10 | 90% | 2 | 0% |
| Power | 10 | 6 | 90% | 2 | 0% |
| Reliability | 10 | 4 | 60% | 3 | 20% |
| Safety | 10 | 3 | 80% | 2 | 0% |
| Security | 10 | 5 | 90% | 2 | 0% |
| Software | 10 | 3 | 40% | 4 | 10% |
| Thermal | 10 | 0 | 100% | 1 | 0% |

Predicted clusters: 11; merged (majority <60%): 3
- cluster 0 (n=18): Thermal 56%, Environmental 44%
- cluster 3 (n=14): Safety 57%, Software 29%, HMI 7%
- cluster 9 (n=5): HMI 40%, Communication 20%, Environmental 20%

Separability (own = mean cos to own centroid, other = to nearest other centroid)

| gold | own | other | nearest |
|---|---|---|---|
| Communication | 0.62 | 0.33 | Security |
| EMC | 0.63 | 0.30 | Communication |
| Environmental | 0.61 | 0.43 | Thermal |
| HMI | 0.53 | 0.32 | Safety |
| Mechanical | 0.59 | 0.28 | EMC |
| Navigation | 0.63 | 0.28 | HMI |
| Power | 0.64 | 0.32 | Safety |
| Reliability | 0.61 | 0.42 | Safety |
| Safety | 0.68 | 0.50 | Software |
| Security | 0.57 | 0.31 | Safety |
| Software | 0.60 | 0.44 | Safety |
| Thermal | 0.70 | 0.49 | Environmental |

Indistinguishable pairs (centroid cos>0.85): none

Confidently wrong rows

| text | gold | cluster majority | p |
|---|---|---|---|
| The firmware shall support field updates via USB without requiring specialist tools | Software | Security | 0.98 |
| All CAN messages shall include a message authentication code to detect tampering | Communication | Security | 0.98 |
| All network communications shall use TLS 1.3 or later for encryption | Communication | Security | 0.98 |
| All safety-critical software functions shall have 100% modified condition/decision coverage | Software | Safety | 0.97 |
| Software shall be partitioned so that a failure in the application layer cannot corrupt the safety layer | Software | Safety | 0.97 |

Verdict: over-splitting (noise 5%, over-splitting 83%, over-merging 31%, gold 0%, label 28%)

## uav_fms_phase2_audit

n=120 ARI=0.908 k_gold=12 k_pred=12 noise=0.0%

Gold groups (size, main cluster:purity share, #clusters >=10%, noise%)

| gold | n | main | share | split | noise |
|---|---|---|---|---|---|
| Command Authentication | 10 | 0 | 100% | 1 | 0% |
| Communications | 10 | 7 | 100% | 1 | 0% |
| FMS | 10 | 11 | 100% | 1 | 0% |
| Flight Control | 10 | 5 | 100% | 1 | 0% |
| Guidance | 10 | 3 | 80% | 2 | 0% |
| Health Monitoring | 10 | 9 | 100% | 1 | 0% |
| Mission Management | 10 | 1 | 100% | 1 | 0% |
| Navigation | 10 | 2 | 90% | 2 | 0% |
| Payload Control | 10 | 8 | 80% | 2 | 0% |
| Power Management | 10 | 6 | 100% | 1 | 0% |
| Software Update | 10 | 10 | 100% | 1 | 0% |
| Telemetry | 10 | 4 | 100% | 1 | 0% |

Predicted clusters: 12; merged (majority <60%): 0

Separability (own = mean cos to own centroid, other = to nearest other centroid)

| gold | own | other | nearest |
|---|---|---|---|
| Command Authentication | 0.82 | 0.40 | Flight Control |
| Communications | 0.82 | 0.49 | Telemetry |
| FMS | 0.75 | 0.37 | Navigation |
| Flight Control | 0.79 | 0.51 | Payload Control |
| Guidance | 0.83 | 0.55 | Navigation |
| Health Monitoring | 0.76 | 0.49 | Telemetry |
| Mission Management | 0.82 | 0.49 | Payload Control |
| Navigation | 0.81 | 0.53 | Guidance |
| Payload Control | 0.81 | 0.52 | Telemetry |
| Power Management | 0.84 | 0.44 | Health Monitoring |
| Software Update | 0.80 | 0.44 | Mission Management |
| Telemetry | 0.76 | 0.49 | Health Monitoring |

Indistinguishable pairs (centroid cos>0.85): none

Confidently wrong rows

| text | gold | cluster majority | p |
|---|---|---|---|
| The navigation function shall publish the selected navigation source to guidance. | Navigation | Guidance | 1.00 |
| The payload control function shall publish payload pointing status to telemetry. | Payload Control | Telemetry | 0.94 |
| The system shall maintain the payload motion state when required to publish payload pointing status to telemet | Payload Control | Telemetry | 0.94 |
| The guidance function shall output guidance mode status to telemetry. | Guidance | Telemetry | 0.78 |
| The system shall maintain the waypoint guidance state when required to output guidance mode status to telemetr | Guidance | Telemetry | 0.60 |

Verdict: over-splitting (noise 0%, over-splitting 25%, over-merging 0%, gold 0%, label 4%)

## dependency_gold

n=397 ARI=0.164 k_gold=5 k_pred=25 noise=1.3%

Gold groups (size, main cluster:purity share, #clusters >=10%, noise%)

| gold | n | main | share | split | noise |
|---|---|---|---|---|---|
| Data | 140 | 0 | 11% | 3 | 1% |
| Distractor | 119 | 15 | 21% | 5 | 2% |
| Reference | 48 | 6 | 48% | 2 | 0% |
| Refinement | 50 | 13 | 52% | 3 | 2% |
| Sequence | 40 | 9 | 62% | 2 | 0% |

Predicted clusters: 25; merged (majority <60%): 3
- cluster 5 (n=8): Data 50%, Distractor 38%, Reference 12%
- cluster 7 (n=16): Refinement 56%, Data 31%, Reference 6%
- cluster 24 (n=13): Data 46%, Distractor 38%, Refinement 15%

Separability (own = mean cos to own centroid, other = to nearest other centroid)

| gold | own | other | nearest |
|---|---|---|---|
| Data | 0.57 | 0.45 | Distractor |
| Distractor | 0.52 | 0.41 | Data |
| Reference | 0.63 | 0.45 | Data |
| Refinement | 0.55 | 0.37 | Data |
| Sequence | 0.69 | 0.45 | Data |

Indistinguishable pairs (centroid cos>0.85): none

Confidently wrong rows

| text | gold | cluster majority | p |
|---|---|---|---|
| The vehicle dynamics module shall provide the software image hash every 20 ms. | Data | Refinement | 1.00 |
| The arbiter shall maintain the fused obstacle table within the specified range. | Reference | Data | 1.00 |
| The recorder shall maintain the turnout detection value within the specified range. | Reference | Data | 1.00 |
| The diagnostic service shall maintain the point position within the specified range. | Reference | Data | 1.00 |
| The fused obstacle table shall be described in the user manual. | Distractor | Data | 1.00 |

Verdict: over-splitting (noise 1%, over-splitting 100%, over-merging 9%, gold 0%, label 15%)

## uav_fms_stress_600

n=600 ARI=0.927 k_gold=12 k_pred=12 noise=0.8%

Gold groups (size, main cluster:purity share, #clusters >=10%, noise%)

| gold | n | main | share | split | noise |
|---|---|---|---|---|---|
| Command Authentication | 50 | 0 | 100% | 1 | 0% |
| Communications | 50 | 6 | 100% | 1 | 0% |
| FMS | 50 | 11 | 100% | 1 | 0% |
| Flight Control | 50 | 4 | 100% | 1 | 0% |
| Guidance | 50 | 3 | 90% | 1 | 10% |
| Health Monitoring | 50 | 8 | 100% | 1 | 0% |
| Mission Management | 50 | 1 | 100% | 1 | 0% |
| Navigation | 50 | 2 | 80% | 2 | 0% |
| Payload Control | 50 | 7 | 100% | 1 | 0% |
| Power Management | 50 | 5 | 100% | 1 | 0% |
| Software Update | 50 | 9 | 100% | 1 | 0% |
| Telemetry | 50 | 10 | 80% | 2 | 0% |

Predicted clusters: 12; merged (majority <60%): 0

Separability (own = mean cos to own centroid, other = to nearest other centroid)

| gold | own | other | nearest |
|---|---|---|---|
| Command Authentication | 0.82 | 0.40 | Flight Control |
| Communications | 0.82 | 0.49 | Telemetry |
| FMS | 0.75 | 0.37 | Navigation |
| Flight Control | 0.79 | 0.51 | Payload Control |
| Guidance | 0.83 | 0.55 | Navigation |
| Health Monitoring | 0.76 | 0.49 | Telemetry |
| Mission Management | 0.82 | 0.49 | Payload Control |
| Navigation | 0.81 | 0.53 | Guidance |
| Payload Control | 0.81 | 0.52 | Telemetry |
| Power Management | 0.84 | 0.44 | Health Monitoring |
| Software Update | 0.80 | 0.44 | Mission Management |
| Telemetry | 0.76 | 0.49 | Health Monitoring |

Indistinguishable pairs (centroid cos>0.85): none

Confidently wrong rows

| text | gold | cluster majority | p |
|---|---|---|---|
| The navigation function shall publish the selected navigation source to guidance. Stress scenario page 7 shall | Navigation | Guidance | 0.98 |
| The system shall maintain the sensor fusion state when required to publish the selected navigation source to g | Navigation | Guidance | 0.98 |
| The navigation function shall publish the selected navigation source to guidance. Stress scenario page 37 shal | Navigation | Guidance | 0.98 |
| The system shall maintain the sensor fusion state when required to publish the selected navigation source to g | Navigation | Guidance | 0.98 |
| The navigation function shall publish the selected navigation source to guidance. Stress scenario page 67 shal | Navigation | Guidance | 0.98 |

Verdict: over-splitting (noise 1%, over-splitting 17%, over-merging 0%, gold 0%, label 3%)

## adversarial

n=600 ARI=0.322 k_gold=25 k_pred=24 noise=2.0%

Gold groups (size, main cluster:purity share, #clusters >=10%, noise%)

| gold | n | main | share | split | noise |
|---|---|---|---|---|---|
| ADAS Perception | 18 | 8 | 72% | 2 | 6% |
| Alarms | 21 | 16 | 90% | 1 | 5% |
| Audit Logging | 20 | 15 | 90% | 2 | 0% |
| Battery Management | 19 | 23 | 74% | 2 | 0% |
| Body Control | 18 | 1 | 72% | 2 | 0% |
| Braking | 30 | 0 | 90% | 1 | 0% |
| Connectivity | 20 | 13 | 100% | 1 | 0% |
| Diagnostics OBD | 25 | 19 | 80% | 1 | 0% |
| Door Control | 11 | 1 | 91% | 1 | 0% |
| Infotainment | 18 | 20 | 56% | 2 | 0% |
| Infusion Dosing | 29 | 9 | 83% | 1 | 3% |
| Interlocking | 29 | 7 | 83% | 1 | 3% |
| Medical UI | 30 | 10 | 70% | 2 | 0% |
| Movement Authority | 24 | 7 | 50% | 2 | 0% |
| OTA Update | 13 | 12 | 85% | 2 | 0% |
| Patient Data Privacy | 14 | 4 | 93% | 1 | 0% |
| Power Management | 18 | 18 | 78% | 1 | 0% |
| Rail Communications | 21 | 22 | 67% | 2 | 0% |
| Rail Maintenance | 17 | 17 | 100% | 1 | 0% |
| Sensor Acquisition | 21 | 6 | 67% | 1 | 0% |
| Speed Supervision | 14 | 5 | 71% | 3 | 0% |
| Steering | 18 | 11 | 94% | 1 | 0% |
| Timetable | 15 | 2 | 60% | 3 | 0% |
| Train Detection | 17 | 14 | 47% | 4 | 0% |
| __noise__ | 120 | 3 | 20% | 3 | 7% |

Predicted clusters: 24; merged (majority <60%): 7
- cluster 1 (n=44): __noise__ 32%, Body Control 30%, Door Control 23%
- cluster 2 (n=21): Timetable 43%, __noise__ 29%, Speed Supervision 10%
- cluster 5 (n=17): Speed Supervision 59%, __noise__ 29%, Movement Authority 6%
- cluster 7 (n=62): Interlocking 39%, __noise__ 24%, Movement Authority 19%
- cluster 8 (n=24): ADAS Perception 54%, __noise__ 38%, Infotainment 4%
- cluster 12 (n=23): OTA Update 48%, __noise__ 35%, Medical UI 9%
- cluster 17 (n=40): Rail Maintenance 42%, Rail Communications 15%, __noise__ 15%

Separability (own = mean cos to own centroid, other = to nearest other centroid)

| gold | own | other | nearest |
|---|---|---|---|
| ADAS Perception | 0.65 | 0.39 | Train Detection |
| Alarms | 0.71 | 0.38 | Power Management |
| Audit Logging | 0.71 | 0.43 | Rail Maintenance |
| Battery Management | 0.64 | 0.43 | Power Management |
| Body Control | 0.62 | 0.38 | Train Detection |
| Braking | 0.70 | 0.51 | Speed Supervision |
| Connectivity | 0.66 | 0.48 | Rail Communications |
| Diagnostics OBD | 0.64 | 0.36 | Rail Maintenance |
| Door Control | 0.73 | 0.44 | Body Control |
| Infotainment | 0.57 | 0.39 | Rail Communications |
| Infusion Dosing | 0.62 | 0.34 | Medical UI |
| Interlocking | 0.68 | 0.49 | Rail Communications |
| Medical UI | 0.59 | 0.32 | Infusion Dosing |
| Movement Authority | 0.62 | 0.42 | Interlocking |
| OTA Update | 0.61 | 0.31 | Infotainment |
| Patient Data Privacy | 0.68 | 0.32 | Medical UI |
| Power Management | 0.67 | 0.46 | Battery Management |
| Rail Communications | 0.66 | 0.48 | Connectivity |
| Rail Maintenance | 0.70 | 0.44 | Rail Communications |
| Sensor Acquisition | 0.61 | 0.39 | Train Detection |
| Speed Supervision | 0.69 | 0.50 | Braking |
| Steering | 0.74 | 0.46 | Braking |
| Timetable | 0.64 | 0.44 | Interlocking |
| Train Detection | 0.64 | 0.44 | Speed Supervision |
| __noise__ | 0.39 | 0.21 | Timetable |

Indistinguishable pairs (centroid cos>0.85): none

Confidently wrong rows

| text | gold | cluster majority | p |
|---|---|---|---|
| The brake shall be supervised by the secure bootloader fluid level with 3.8 retries, as required by AUTOSAR R2 | OTA Update | Braking | 1.00 |
| The evaluator unit will identify track occupancy, evaluate the wheel sensor pulses, and, where applicable, als | Train Detection | Braking | 1.00 |
| The battery charger must accept numeric input and display the current infusion status with a worst-case latenc | Medical UI | Power Management | 1.00 |
| Lea-off shall be detected withi 1 s. | Sensor Acquisition | Braking | 1.00 |
| As per previous section. Object tracks shall be maintained for at least 500 ms after the target leaves the fie | __noise__ | Train Detection | 1.00 |

Verdict: over-splitting (noise 2%, over-splitting 58%, over-merging 38%, gold 0%, label 34%)

## promise

n=969 ARI=0.059 k_gold=12 k_pred=24 noise=0.9%

Gold groups (size, main cluster:purity share, #clusters >=10%, noise%)

| gold | n | main | share | split | noise |
|---|---|---|---|---|---|
| Availability | 31 | 3 | 61% | 1 | 0% |
| Fault-Tolerance | 18 | 0 | 56% | 4 | 6% |
| Functional | 444 | 5 | 14% | 1 | 1% |
| Legal | 15 | 13 | 40% | 3 | 0% |
| Look-and-Feel | 49 | 1 | 31% | 4 | 2% |
| Maintainability | 24 | 3 | 42% | 3 | 0% |
| Operational | 77 | 8 | 23% | 2 | 0% |
| Performance | 67 | 6 | 42% | 2 | 0% |
| Portability | 12 | 8 | 100% | 1 | 0% |
| Scalability | 22 | 6 | 45% | 2 | 0% |
| Security | 125 | 9 | 21% | 4 | 2% |
| Usability | 85 | 3 | 11% | 1 | 1% |

Predicted clusters: 24; merged (majority <60%): 12
- cluster 0 (n=62): Security 32%, Operational 21%, Fault-Tolerance 16%
- cluster 1 (n=32): Look-and-Feel 47%, Functional 25%, Usability 25%
- cluster 3 (n=58): Availability 33%, Maintainability 17%, Usability 16%
- cluster 4 (n=45): Security 53%, Functional 38%, Usability 4%
- cluster 8 (n=47): Operational 38%, Portability 26%, Look-and-Feel 13%
- cluster 9 (n=46): Security 57%, Functional 37%, Usability 4%
- cluster 10 (n=28): Functional 57%, Security 11%, Usability 7%
- cluster 13 (n=52): Functional 50%, Security 13%, Operational 12%

Separability (own = mean cos to own centroid, other = to nearest other centroid)

| gold | own | other | nearest |
|---|---|---|---|
| Availability | 0.60 | 0.44 | Performance |
| Fault-Tolerance | 0.60 | 0.43 | Operational |
| Functional | 0.44 | 0.36 | Usability |
| Legal | 0.59 | 0.37 | Functional |
| Look-and-Feel | 0.47 | 0.37 | Usability |
| Maintainability | 0.51 | 0.38 | Operational |
| Operational | 0.50 | 0.39 | Portability |
| Performance | 0.56 | 0.41 | Availability |
| Portability | 0.69 | 0.54 | Operational |
| Scalability | 0.62 | 0.45 | Availability |
| Security | 0.55 | 0.38 | Functional |
| Usability | 0.48 | 0.40 | Functional |

Indistinguishable pairs (centroid cos>0.85): none

Confidently wrong rows

| text | gold | cluster majority | p |
|---|---|---|---|
| The system shall be easy to use by the Program Administrators/Nursing Staff Members. | Usability | Functional | 1.00 |
| The system shall help the user avoid making mistakes while scheduling classes and clinicals for the nursing st | Usability | Functional | 1.00 |
| The number of mistakes noted by the students shall be decreased by 50% in the first year. | Usability | Functional | 1.00 |
| The system shall be intuitive to the Program Administrators/Nursing Staff Members. | Usability | Functional | 1.00 |
| 2 out of 3 Program Administrators/Nursing Staff Members shall successfully be able to use the system to manage | Usability | Functional | 1.00 |

Verdict: over-merging (noise 1%, over-splitting 41%, over-merging 52%, gold 0%, label 41%)

## multidomain

n=1204 ARI=0.696 k_gold=24 k_pred=23 noise=0.3%

Gold groups (size, main cluster:purity share, #clusters >=10%, noise%)

| gold | n | main | share | split | noise |
|---|---|---|---|---|---|
| ADAS Perception | 62 | 18 | 87% | 1 | 0% |
| Alarms | 58 | 2 | 91% | 1 | 0% |
| Audit Logging | 42 | 9 | 90% | 1 | 0% |
| Battery Management | 58 | 7 | 71% | 2 | 0% |
| Body Control | 38 | 0 | 74% | 2 | 0% |
| Braking | 69 | 1 | 96% | 1 | 0% |
| Connectivity | 46 | 11 | 89% | 1 | 0% |
| Diagnostics OBD | 54 | 8 | 87% | 1 | 0% |
| Door Control | 35 | 0 | 100% | 1 | 0% |
| Infotainment | 50 | 21 | 82% | 1 | 0% |
| Infusion Dosing | 65 | 5 | 86% | 1 | 0% |
| Interlocking | 69 | 4 | 86% | 1 | 0% |
| Medical UI | 46 | 12 | 74% | 1 | 0% |
| Movement Authority | 58 | 10 | 81% | 1 | 0% |
| OTA Update | 35 | 22 | 89% | 1 | 0% |
| Patient Data Privacy | 46 | 15 | 91% | 1 | 0% |
| Power Management | 38 | 13 | 79% | 1 | 0% |
| Rail Communications | 54 | 3 | 85% | 1 | 0% |
| Rail Maintenance | 42 | 17 | 81% | 1 | 0% |
| Sensor Acquisition | 54 | 6 | 81% | 1 | 0% |
| Speed Supervision | 54 | 19 | 59% | 2 | 7% |
| Steering | 42 | 14 | 93% | 1 | 0% |
| Timetable | 35 | 20 | 91% | 1 | 0% |
| Train Detection | 54 | 16 | 89% | 1 | 0% |

Predicted clusters: 23; merged (majority <60%): 1
- cluster 0 (n=77): Door Control 45%, Body Control 36%, Movement Authority 3%

Separability (own = mean cos to own centroid, other = to nearest other centroid)

| gold | own | other | nearest |
|---|---|---|---|
| ADAS Perception | 0.63 | 0.40 | Train Detection |
| Alarms | 0.72 | 0.42 | Power Management |
| Audit Logging | 0.66 | 0.42 | Rail Maintenance |
| Battery Management | 0.64 | 0.48 | Power Management |
| Body Control | 0.60 | 0.42 | Door Control |
| Braking | 0.70 | 0.51 | Speed Supervision |
| Connectivity | 0.61 | 0.49 | Rail Communications |
| Diagnostics OBD | 0.62 | 0.43 | Rail Maintenance |
| Door Control | 0.73 | 0.50 | Body Control |
| Infotainment | 0.57 | 0.37 | Rail Communications |
| Infusion Dosing | 0.62 | 0.35 | Sensor Acquisition |
| Interlocking | 0.66 | 0.46 | Movement Authority |
| Medical UI | 0.56 | 0.30 | Body Control |
| Movement Authority | 0.63 | 0.44 | Train Detection |
| OTA Update | 0.60 | 0.31 | Rail Communications |
| Patient Data Privacy | 0.62 | 0.35 | Audit Logging |
| Power Management | 0.62 | 0.47 | Battery Management |
| Rail Communications | 0.65 | 0.52 | Connectivity |
| Rail Maintenance | 0.67 | 0.47 | Diagnostics OBD |
| Sensor Acquisition | 0.60 | 0.37 | Train Detection |
| Speed Supervision | 0.66 | 0.48 | Braking |
| Steering | 0.70 | 0.46 | Braking |
| Timetable | 0.65 | 0.44 | Interlocking |
| Train Detection | 0.64 | 0.46 | Speed Supervision |

Indistinguishable pairs (centroid cos>0.85): none

Confidently wrong rows

| text | gold | cluster majority | p |
|---|---|---|---|
| Mains interference shall be attenuated by at least 40 dB. | Sensor Acquisition | Connectivity | 1.00 |
| The wiper shall adapt its interval to rain sensor output. | Body Control | Door Control | 1.00 |
| The wheel sensor pulses evaluated with a latency below 232 ms. | Rail Communications | Braking | 1.00 |
| Critical settings shall require a two step confirmation. | Medical UI | Alarms | 1.00 |
| The OBD-II interface will hold the road wheel angle in accordance with ISO 26262-5. | Diagnostics OBD | Steering | 1.00 |

Verdict: label ambiguity (noise 0%, over-splitting 12%, over-merging 6%, gold 0%, label 17%)

## uav_fms_2k

n=1998 ARI=0.963 k_gold=17 k_pred=18 noise=0.0%

Gold groups (size, main cluster:purity share, #clusters >=10%, noise%)

| gold | n | main | share | split | noise |
|---|---|---|---|---|---|
| Autoland | 124 | 2 | 100% | 1 | 0% |
| Datalink | 124 | 3 | 61% | 2 | 0% |
| Failsafe | 124 | 4 | 100% | 1 | 0% |
| FlightControl | 124 | 10 | 100% | 1 | 0% |
| Fuel | 124 | 1 | 100% | 1 | 0% |
| General | 14 | 17 | 86% | 2 | 0% |
| Geofence | 124 | 13 | 100% | 1 | 0% |
| GroundStation | 124 | 6 | 100% | 1 | 0% |
| Health | 124 | 16 | 100% | 1 | 0% |
| Mission | 124 | 12 | 58% | 2 | 0% |
| Navigation | 124 | 0 | 100% | 1 | 0% |
| Payload | 124 | 7 | 100% | 1 | 0% |
| Power | 124 | 11 | 100% | 1 | 0% |
| Propulsion | 124 | 8 | 100% | 1 | 0% |
| Security | 124 | 14 | 100% | 1 | 0% |
| Telemetry | 124 | 15 | 100% | 1 | 0% |
| Thermal | 124 | 5 | 100% | 1 | 0% |

Predicted clusters: 18; merged (majority <60%): 0

Separability (own = mean cos to own centroid, other = to nearest other centroid)

| gold | own | other | nearest |
|---|---|---|---|
| Autoland | 0.69 | 0.44 | Payload |
| Datalink | 0.73 | 0.44 | Telemetry |
| Failsafe | 0.72 | 0.46 | Health |
| FlightControl | 0.66 | 0.45 | Propulsion |
| Fuel | 0.71 | 0.37 | Propulsion |
| General | 0.61 | 0.31 | Mission |
| Geofence | 0.70 | 0.42 | Autoland |
| GroundStation | 0.67 | 0.40 | Security |
| Health | 0.70 | 0.44 | Failsafe |
| Mission | 0.67 | 0.41 | Telemetry |
| Navigation | 0.72 | 0.43 | Autoland |
| Payload | 0.70 | 0.45 | Autoland |
| Power | 0.66 | 0.36 | Health |
| Propulsion | 0.76 | 0.52 | FlightControl |
| Security | 0.69 | 0.42 | GroundStation |
| Telemetry | 0.67 | 0.41 | Mission |
| Thermal | 0.73 | 0.46 | Propulsion |

Indistinguishable pairs (centroid cos>0.85): none

Confidently wrong rows

| text | gold | cluster majority | p |
|---|---|---|---|
| All units shall be painted in the standard livery before delivery. | General | Mission | 1.00 |
| Training materials shall be made available to the operating squadron. | General | Mission | 1.00 |
| The contractor shall hold a monthly progress review with the customer. | General | Mission | 1.00 |
| Packaging shall protect the units during transport and storage. | General | Mission | 1.00 |
| The system shall comply with applicable regulations where practicable. | General | Mission | 1.00 |

Verdict: over-splitting (noise 0%, over-splitting 13%, over-merging 0%, gold 0%, label 1%)
