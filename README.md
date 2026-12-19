# ShelfSense

**Retail AI and computer vision**

ShelfSense is the AI system for a six-branch supermarket chain. It reads every sale, looks at every shelf and watches the store cameras, then tells the manager what to order, which shelf is empty, which customers are about to stop shopping and what to put on promotion.

![ShelfSense home page with a 3D model of the store](./assets/shelfsense-story.png)

## Results

| Model | Result |
| --- | --- |
| Shelf product detector (YOLO11s, 2,936 unseen shelf photos) | mAP@50 **0.941** (0.384 before fine-tuning) |
| Demand forecast (LightGBM, months it never saw) | weekly error 17.3% → 14.8% |
| Customer churn model | AUC 0.90, finds 70% of leavers in the riskiest 10% |

## Shelf product detector

YOLO11s (COCO-pretrained) fine-tuned on [SKU-110K](https://github.com/eg4000/SKU110K_CVPR19), 11,743 real shelf photos with very dense products.

| Model (same test split, 2,936 images, 431,546 boxes) | mAP@0.5 | mAP@0.5:0.95 | Precision | Recall |
| --- | --- | --- | --- | --- |
| YOLO11s COCO-pretrained, no fine-tuning | 0.384 | 0.164 | 0.284 | 0.600 |
| **YOLO11s fine-tuned on SKU-110K** | **0.941** | **0.595** | **0.914** | **0.879** |

40 epochs at 832 px on one RTX 2080 Ti (3.8 GPU-hours). The validation split was used for model selection. The test split was scored only once, at the end.

| Predictions on validation photos | Precision-recall curve |
| --- | --- |
| ![Predictions](./assets/val_batch0_pred.jpg) | ![PR curve](./assets/BoxPR_curve.png) |

![Training curves](./assets/results.png)

## What it does

- **Demand and orders:** a LightGBM forecast for every product and branch with a 14-day reorder plan, built on two years of sales with Ramadan, Eid, paydays and summer heat.
- **Shelf scanner:** the detector above plus a gap finder for empty shelf space.
- **Store camera:** people detection and tracking (YOLO + ByteTrack) on 52 shopping-centre videos (CAVIAR) for footfall, heatmaps and checkout queues.
- **Customers at risk:** churn prediction with the reasons for each customer.
- **Ask ShelfSense:** a copilot that answers from fixed SQL functions and store documents (RAG). A reply is dropped if it contains a number the data does not.
- **Promo studio:** measures past discounts per category, writes product copy and makes posters with Stable Diffusion.

| Control room | 3D store |
| --- | --- |
| ![Control room](./assets/shelfsense-1.png) | ![3D store](./assets/shelfsense-2.png) |

| Demand | Shelf gaps |
| --- | --- |
| ![Demand](./assets/shelfsense-3.png) | ![Shelf gaps](./assets/shelfsense-4.png) |

## Architecture

```mermaid
flowchart LR
  POS[(PostgreSQL<br/>sales · stock · customers)] --> FC[LightGBM<br/>demand forecast + reorder]
  POS --> CH[Churn model]
  CAM[Shelf photos] --> YOLO[YOLO11 shelf detector<br/>gaps per facing]
  CCTV[Store video] --> TRK[YOLO + ByteTrack<br/>footfall · queues]
  FC --> API[FastAPI]
  CH --> API
  YOLO --> API
  TRK --> API
  KB[Store documents] --> RAG[Copilot<br/>RAG + SQL tools + LLM]
  RAG --> API
  SD[Stable Diffusion<br/>promo studio] --> API
  API --> UI[React · Three.js · ECharts]
```

## Tech stack

Python · PyTorch · YOLO11 (Ultralytics) · ByteTrack · LightGBM · Stable Diffusion · RAG · FastAPI · PostgreSQL · React · Three.js

NoorMart is fictional: its sales, stock and customers are simulated. The shelf photos (SKU-110K) and store videos (CAVIAR) are public research datasets.

## What's in this repository

The core of the system: the store simulator, the forecasting, churn and promo models, the shelf detector, the gap finder, the camera analytics and the copilot.

| File | What it does |
| --- | --- |
| `backend/catalog.py` | NoorMart's fictional catalogue: branches, suppliers and about 600 grocery SKUs |
| `backend/sim.py` | Simulates 2 years of daily sales, stock, orders, footfall and loyalty customers, keeping true demand next to observed sales |
| `backend/db.py`, `backend/summaries.sql` | Loads the simulated data into PostgreSQL and builds the pre-aggregated tables |
| `backend/forecast.py` | 14-day demand forecast for every SKU and branch with one global LightGBM model; stock-out days are left out of training |
| `backend/churn.py` | Loyalty churn model on monthly snapshots with a time-based split |
| `backend/whatif.py` | Promo what-if: discount elasticity measured from two years of past promotions |
| `shelf_detector/` | YOLO11s fine-tuned on SKU-110K: data preparation, training, independent re-scoring, and the run's results and plots |
| `backend/gaps.py` | Finds empty facings on a shelf photo from the detected products |
| `backend/store_vision.py` | YOLO person detection and ByteTrack tracking on the CAVIAR videos, scored with MOTA and IDF1 |
| `backend/rag.py` | Retrieval over the store's SOPs with bge-small embeddings |
| `backend/copilot.py` | Ask the Store: a router and read-only SQL tools compute every figure, the LLM only writes the words |
| `knowledge/` | The 16 SOP documents the copilot answers from (fictional) |
| `models/*.json` | Metrics written by the training scripts |

Not in this repo: the web API, the React app, the promo image studio, trained weights and data. If you're hiring and want to see the rest, email me (the address is on my profile) and I'll walk you through the whole system on a call.

The code is here to read and review, not to reuse. See [LICENSE](LICENSE).

© 2026 Wasil Nadeem. All rights reserved.
