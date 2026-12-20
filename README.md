# Lightweight-Multimodal-Representation-Learning-with-PHA-EER

Title: Lightweight Multimodal Representation Learning with Post-Hoc Attribution for Explainable Emotion Recognition
Datasets Used in This Paper (download links)
RAVDESS	Audio-visual emotional speech & song (Zenodo)  https://zenodo.org/records/1188976

Research Gap	Heavy transformers give no insight into which modality drives the prediction → latency + black-box transparency gap → user distrust in HCI.
Novelty	Parameter-Efficient Tri-Modal Pooling (PETP) with Modality-Contribution Attribution.

Stage-by-Stage Workflow
Phase	What Happens (Models / Techniques)
Phase 1
Preprocessing	Video: MTCNN face detection + frame normalization (224×224)
Audio: Log-Mel Spectrogram + noise-floor trimming
Text: Subword tokenization + sequence padding
Phase 2
Feature Extraction	Visual: FastViT → spatial facial embeddings
Audio: Conformer-Tiny → acoustic prosody embeddings
Text: ModernBERT-Base → contextual word embeddings
Phase 3
Selection & Fusion	Selection: Variance Thresholding + Mutual Information (MI) remove redundant dimensions
Fusion: PETP layer aligns and concatenates selected representations
Phase 4
Classification + XAI	Classifier: MLP + Softmax
XAI: Grad-CAM++ (facial regions) + Integrated Gradients (key words / audio frames)
Phase 5
Fine-Tuning	Optimizer: AdamW + Cosine Annealing learning-rate schedule

Flow: Video/Audio/Text → MTCNN / Log-Mel / Tokenizer → FastViT + Conformer-Tiny + ModernBERT → Variance + MI → PETP Fusion → MLP + Softmax → Grad-CAM++ & Integrated Gradients → AdamW Fine-Tuning
