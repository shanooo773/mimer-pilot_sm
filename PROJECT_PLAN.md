# IPA Course Project Plan: Selfie-Retake Replay Detection for MIMER

**Project Title:** *Does one selfie retake improve phone-screen replay detection?*  
**Authors:** Shayan Humayun (`23-CP-69`), M Farhat Mehdi (`23-CP-43`) — Department of Computer Engineering, UET Taxila  
**Research Alignment:** Designed as a complementary pilot study for **MIMER** (*Mitigating Presentation Attacks in Remote Identity Proofing — Pakistan in Focus*, UKRI/EPSRC-funded UK–Pakistan research initiative with Prof. Dr. Muhammad Haroon Yousaf, Chairman of Computer Engineering, UET Taxila, and Dr. Ahmed Zoha, University of Glasgow).

---

## 1. Why This Aligns with MIMER

Remote identity proofing (eKYC) in Pakistan faces a real-world tension between **fraud resistance** and **financial inclusion**:
- Low-cost smartphone cameras, dim indoor lighting, and hand shake frequently degrade selfie texture.
- When a single-frame passive anti-spoofing classifier (LBP + Linear SVM) evaluates a dark or blurry capture, both **APCER** (missed phone-screen replays) and **BPCER** (legitimate users wrongly rejected) spike.
- Rather than deploying a heavy deep network or rejecting users outright, this project tests a **lightweight, edge-compatible quality gate** (mean brightness + Laplacian sharpness) that asks for **at most one retake** when capture quality is insufficient.

---

## 2. What Changed & Why (Upgrade Summary)

| Component | Previous Version (Class Prototype) | Updated MIMER-Ready Version | Why This Change Matters |
|---|---|---|---|
| **Dataset Source** | Synthetic 20-subject PNG generator only ([`src/generate_sample_data.py`](src/generate_sample_data.py)) | **Hybrid:** Real UET Taxila pilot dataset (collected via Vercel eKYC web app) + open benchmark validation (LCC-FASD / Idiap Replay-Attack) | Proves findings on real Pakistani users, lighting, and local smartphone displays rather than synthetic noise alone. |
| **Remote Collection Protocol** | Proposed 3 photos per remote user (`1 photo + 1 retake + 1 replay`) | **Two-Mode Protocol:** **Participant Mode** (5 live photos on 1 phone) + **Lab Replay Mode** (password-protected `Sa123456` on the same site for paired phone-screen replays) | Remote users only have 1 phone and cannot record paired `replay + replay_retake` cleanly; separating Live vs. Lab Replay yields balanced paired trials for **both** APCER and BPCER. |
| **Face Detection** | Central ROI crop fallback under OpenCV 5.1 ([`src/features.py`](src/features.py)) | Upgrade [`detect_and_normalize_face`](src/features.py) to use real face tracking (`opencv-python<5` Haar Cascade or OpenCV 5 `FaceDetectorYN` YuNet) | Real participant selfies vary in head position and distance; true face localization prevents background texture from leaking into LBP histograms. |
| **Evaluation Metrics** | APCER, BPCER, Live Retry Rate, Avg Time | Add **ISO/IEC 30107-3 ACER** `= (APCER + BPCER) / 2`, **Option 1 (59-dim) vs. Option 2 (531-dim) LBP ablation**, and **threshold trade-off curve (ACER vs. Retry Rate)** | Matches biometric PAD reporting standards and quantifies the WP2 security-vs-usability operating point for eKYC deployment. |
| **Ethics & Metadata** | Minimal folder labels | Informed consent screen, anonymized IDs (`UET_001`), zero PII, automatic logging of device/camera/brightness/sharpness/replay phone model | Meets UKRI/MIMER research ethics expectations and enables per-device and cross-sensor error analysis. |

---

## 3. Two-Mode Data Collection Strategy (`web/`)

### Mode 1 — Participant Mode *(Public Vercel Link, ~45 seconds, 1 smartphone)*
Simulates a real mobile banking eKYC selfie flow and collects **5 live photos** per consenting participant:
1. **Informed Consent & Anonymous ID (`UET_001`):** Explicit checkbox consent + optional environment note; no names or CNICs stored.
2. **Step 1 (`normal_light_01_initial`):** Normal well-lit sharp selfie. Live quality ring turns green (`OK`).
3. **Step 2 (`dim_light_01_initial` → `dim_light_01_retake`):** User captures a dim/shaded selfie → app detects low brightness → displays realistic eKYC alert (*"Low lighting detected — move to brighter light for 1 retake"*) → captures `retake`.
4. **Step 3 (`mild_blur_01_initial` → `mild_blur_01_retake`):** User captures a slightly shaky/unfocused selfie → app detects low sharpness → displays realistic eKYC alert (*"Image blurry — hold steady for 1 retake"*) → captures `retake`.

### Mode 2 — Lab Replay Mode *(Same Website, Password `Sa123456`, No OAuth)*
Unlocked via the **Lab Mode** button in the header:
- Select any participant (`UET_001`, `UET_002`, ...) from a live list synced from Google Drive (`live` vs. `replay` counts per subject).
- Record the replay display hardware (e.g., `Samsung AMOLED`, `Android LCD`, `iPhone OLED`) and switch front/rear cameras easily.
- Display the participant's normal selfie on a target smartphone and capture **6 paired `replay` photos** (`normal_light_01_initial`, optional `normal_light_01_retake`, `dim_light_01_initial`, `dim_light_01_retake`, `mild_blur_01_initial`, `mild_blur_01_retake`) straight into the same subject's Google Drive folder.

---

## 4. Google Drive ↔ Python Pipeline Compatibility

The Google Apps Script (`web/google_apps_script/Code.gs`) saves images directly in the exact folder and filename structure expected by [`load_dataset_manifest`](src/evaluate.py):

```text
IPA_Dataset/                      <-- Download from Google Drive and place as data/
├── UET_001/
│   ├── live/
│   │   ├── normal_light_01_initial.jpg
│   │   ├── dim_light_01_initial.jpg
│   │   ├── dim_light_01_retake.jpg
│   │   ├── mild_blur_01_initial.jpg
│   │   └── mild_blur_01_retake.jpg
│   └── replay/
│       ├── normal_light_01_initial.jpg
│       ├── normal_light_01_retake.jpg      (optional)
│       ├── dim_light_01_initial.jpg
│       ├── dim_light_01_retake.jpg
│       ├── mild_blur_01_initial.jpg
│       └── mild_blur_01_retake.jpg
└── UET_002/
    └── ...
```

Notice that `load_dataset_manifest("data")` automatically scans `data/<subject_id>/{live,replay}/*_initial.(png|jpg|jpeg)` and pairs each with its matching `*_retake.*` file—no manual CSV creation needed.

---

## 5. Step-by-Step Setup & Deployment Guide

### Part A — 3-Minute Google Drive + Google Sheet Setup
1. Go to [script.google.com](https://script.google.com) and click **New Project**.
2. Replace the default code with the contents of [`web/google_apps_script/Code.gs`](web/google_apps_script/Code.gs) and save.
3. Click **Deploy → New deployment**:
   - **Type:** `Web app`
   - **Execute as:** `Me`
   - **Who has access:** `Anyone`
4. Authorize Google Drive & Google Sheets permissions when prompted, then copy the **Web app URL** (`https://script.google.com/macros/s/.../exec`).
   - All uploaded images will appear in your Google Drive under **`IPA_Dataset/`**, and all trial metadata will be logged in a Google Sheet named **`IPA_Dataset_Log`**.

### Part B — Deploy `web/` to Vercel
1. Push this repository to GitHub (or deploy directly via Vercel CLI from `web/`).
2. In the **Vercel Dashboard → Add New Project**:
   - Set **Root Directory** to `web`.
   - Framework Preset: **Other** (static + Node.js serverless `/api/*`).
3. Add Environment Variables in Vercel **Settings → Environment Variables**:
   - `GAS_WEBHOOK_URL` = your Google Apps Script Web App URL from Part A.
   - `LAB_PASSWORD` = `Sa123456` *(optional; defaults to `Sa123456` in `web/api/auth.js` and `web/api/upload.js`)*.
4. Deploy! Share the public URL with consenting UET Taxila participants for **Participant Mode**, and click **Lab Mode (`Sa123456`)** yourself to capture paired **Replay Mode** frames.

### Part C — Run the Python Evaluation on Collected Data
1. Download the `IPA_Dataset` folder from Google Drive (`.zip` → extract) so its subject folders sit inside `data/` (removing the synthetic `data/manifest.csv` and `data/subject_*` folders first).
2. Run the full paired pipeline:
   ```powershell
   .\.venv\Scripts\python.exe main.py
   ```
3. Inspect the updated outputs in `outputs/`:
   - `outputs/metrics_summary.csv`
   - `outputs/trial_decisions.csv`
   - `outputs/comparison_plot.png`
   - `outputs/replay_svm.joblib`

---

## 6. Recommended Next Code Enhancements (After Data Collection Starts)
1. **Real Face Detector:** Update `requirements.txt` (`opencv-python<5` for Haar Cascade or add YuNet ONNX weights for OpenCV 5 `FaceDetectorYN`) so off-center real webcam/phone selfies are tightly cropped before LBP extraction.
2. **ISO/IEC 30107-3 Evaluation Upgrades:** Add **ACER** `= (APCER + BPCER) / 2`, an automated Option 1 (whole-face) vs. Option 2 (3×3 block) comparison table, and a brightness/sharpness threshold sweep plot to [`src/evaluate.py`](src/evaluate.py).
3. **Open Benchmark Cross-Check:** Download **LCC-FASD** from Kaggle and evaluate cross-dataset generalization between real UET Taxila recordings and public benchmarks.
