# Public Datasets Guide

Use only publicly available, legally usable datasets and follow each dataset's license terms.

## 1. Drowsiness & Sleep Deprivation

| Dataset | Purpose | Notes |
| --- | --- | --- |
| **MRL Eye Dataset** | Eye open / closed binary CNN classification | ~84k infrared/RGB eye images with glasses, lighting, and reflection variation. |
| **YawDD (Yawning Detection Dataset)** | Yawning detection & MAR threshold calibration | In-car driver videos (mirror & dash mounts) covering normal, talking, yawning. |
| **UTA-RLDD (Real-Life Drowsiness Dataset)** | Long-window temporal drowsiness & PERCLOS | Real-life alertness, low-vigilance, and drowsy videos for subject-independent splits. |
| **NTHU-DDD** | Multi-condition drowsiness (day/night, glasses) | Benchmark driver drowsiness videos under infrared and daylight illumination. |

## 2. Alcohol Container Detection (YOLO)

| Dataset | Purpose | Notes |
| --- | --- | --- |
| **Open Images Dataset v7** | `Bottle`, `Beer`, `Wine`, `Wine glass`, `Drink` classes | Filter bounding boxes and convert to YOLO TXT format. |
| **COCO 2017** | Baseline pretrained container classes (`bottle`, `wine glass`, `cup`) | Used directly by fallback COCO weights (`yolo11n.pt`). |
| **Roboflow Universe (Alcohol / Bottle / Can)** | Custom in-cabin drinking & container classes | Verify CC-BY / MIT license per workspace before export in YOLOv8/11 format. |

## 3. Posture, Head Droop & Unresponsiveness

| Dataset | Purpose | Notes |
| --- | --- | --- |
| **State Farm Distracted Driver / AUC Distracted Driver** | Cabin posture baseline classes | Useful for distinguishing normal/distracted driving vs abnormal slumping. |
| **Synthetic / Controlled Lab Roleplay Clips** | Sudden head-droop & stillness validation | Record consented lab volunteers *acting* safely (no real medical emergencies). |

## Dataset Split Hygiene

- Always split by **subject / driver ID** (not random frames!) to prevent data leakage.
- Keep lighting-stratified validation subsets (bright daylight, overcast, dim cabin, IR night).
- Never commit raw datasets or personal driver videos to Git.
